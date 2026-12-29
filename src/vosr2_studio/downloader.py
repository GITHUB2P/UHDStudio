"""Resilient multi-connection model downloader with mirror racing.

High-speed strategy
-------------------
* Race all mirrors with a small ranged probe and use the fastest healthy one.
* Split each file into 8 MiB pieces and fetch pieces with a pool of parallel
  HTTP Range connections. Each connection resumes from the bytes already on
  disk, so a dropped connection loses nothing.
* Automatically rotate to a backup mirror on errors, with exponential backoff.
* Merge, verify the SHA-256 published by the model author, then atomically
  publish the finished file. Partial downloads are fully resumable.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter

from .registry import (
    DOWNLOAD_MIRRORS,
    MODELSCOPE_MIRROR,
    MIRROR_BY_KEY,
    MODELS,
    REPO_ID,
    REPO_REVISION,
    Mirror,
    ModelFile,
    ModelSpec,
    human_bytes,
    human_speed,
    repo_download_path,
    resolve_url,
)


DEFAULT_SEGMENT_SIZE = 8 * 1024 * 1024
DEFAULT_CONNECTIONS = 16
STATE_VERSION = 1


class DownloadError(RuntimeError):
    pass


class DownloadCancelled(RuntimeError):
    pass


class ChecksumError(DownloadError):
    pass


@dataclass
class DownloadProgress:
    stage: str
    precision: str
    done_bytes: int
    total_bytes: int
    speed_bps: float = 0.0
    eta_seconds: Optional[float] = None
    current_component: str = ""
    current_label: str = ""
    file_index: int = 0
    file_count: int = 4
    message: str = ""
    mirror_label: str = ""

    @property
    def fraction(self) -> float:
        if not self.total_bytes:
            return 0.0
        return max(0.0, min(1.0, self.done_bytes / self.total_bytes))


def sha256_file(path: Path, cancel_event: Optional[threading.Event] = None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelled("校验已取消")
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class _SpeedMeter:
    """Thread-safe rolling transfer speed, computed from bytes on disk."""

    def __init__(self, total_bytes: int) -> None:
        self.total_bytes = total_bytes
        self._lock = threading.Lock()
        self._done = 0
        self._samples: Deque[Tuple[float, int]] = deque(maxlen=160)
        self._samples.append((time.monotonic(), 0))

    def set_done(self, value: int) -> None:
        with self._lock:
            self._done = max(0, min(int(value), self.total_bytes))
            self._record_locked()

    def reset(self, value: int) -> None:
        """Move the baseline without treating old/resumed bytes as new speed."""
        with self._lock:
            self._done = max(0, min(int(value), self.total_bytes))
            self._samples.clear()
            self._samples.append((time.monotonic(), self._done))

    def add(self, count: int) -> None:
        if count == 0:
            return
        with self._lock:
            self._done = max(0, min(self.total_bytes, self._done + int(count)))
            self._record_locked()

    def _record_locked(self) -> None:
        now = time.monotonic()
        if self._samples and now - self._samples[-1][0] < 0.08:
            return
        self._samples.append((now, self._done))

    def snapshot(self) -> Tuple[int, float, Optional[float]]:
        with self._lock:
            now = time.monotonic()
            self._samples.append((now, self._done))
            while len(self._samples) > 2 and now - self._samples[0][0] > 4.5:
                self._samples.popleft()
            first_t, first_b = self._samples[0]
            elapsed = now - first_t
            speed = (self._done - first_b) / elapsed if elapsed >= 0.3 else 0.0
            remaining = max(0, self.total_bytes - self._done)
            eta = remaining / speed if speed > 1.0 else None
            return self._done, max(0.0, speed), eta


def _merge_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "VOSR2Studio/1.0 (+local image super-resolution)",
            "Accept-Encoding": "identity",
        }
    )
    return session


class ModelDownloader:
    """Download a single VOSR2 precision with resume and checksum verification."""

    def __init__(
        self,
        model_dir: Path | str,
        precision: str,
        *,
        mirror_key: str = "auto",
        connections: int = DEFAULT_CONNECTIONS,
        segment_size: int = DEFAULT_SEGMENT_SIZE,
        progress_cb: Optional[Callable[[DownloadProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        probe_timeout: float = 22.0,
    ) -> None:
        if precision not in MODELS:
            raise ValueError(f"未知模型版本: {precision}")
        self.model_dir = Path(model_dir)
        self.spec: ModelSpec = MODELS[precision]
        self.precision = precision
        self.mirror_key = mirror_key if mirror_key in MIRROR_BY_KEY else "auto"
        self.connections = max(1, min(32, int(connections)))
        self.segment_size = max(1024 * 1024, int(segment_size))
        self.progress_cb = progress_cb
        self.cancel_event = cancel_event or threading.Event()
        self.probe_timeout = probe_timeout
        self._files_by_component = {f.component: f for f in self.spec.files}

        self._meter = _SpeedMeter(self.spec.total_bytes)
        self._emit_lock = threading.Lock()
        self._last_emit = 0.0
        self._current_component = ""
        self._current_label = ""
        self._file_index = 0
        self._mirror_label = ""
        self._stage = "idle"
        self._message = ""
        self._mirror_order: List[Mirror] = list(DOWNLOAD_MIRRORS)
        if self.spec.family == "kandinsky":
            self._mirror_order.insert(0, MODELSCOPE_MIRROR)
        self.mirror_benchmarks: Dict[str, Dict[str, float]] = {}
        self._thread_local = threading.local()
        self._active_sessions: List[requests.Session] = []
        self._sessions_lock = threading.Lock()

    # ------------------------------------------------------------------ paths
    @property
    def root(self) -> Path:
        return self.model_dir / self.precision

    def _source_url(self, mirror: Mirror, model_file: ModelFile) -> str:
        return resolve_url(
            mirror,
            repo_download_path(self.spec, model_file),
            model_file.repo_id or self.spec.repo_id,
            model_file.repo_revision or self.spec.repo_revision,
        )

    def component_dir(self, component: str) -> Path:
        return self.root / component

    def file_path(self, component: str) -> Path:
        model_file = self._files_by_component.get(component)
        if model_file is not None and model_file.dest_path:
            return self.root / model_file.dest_path
        return self.component_dir(component) / "model.onnx"

    def _marker_path(self, component: str) -> Path:
        model_file = self._files_by_component.get(component)
        if model_file is not None and model_file.dest_path:
            return (self.root / model_file.dest_path).with_name(
                Path(model_file.dest_path).name + ".verified.json"
            )
        return self.component_dir(component) / ".verified.json"

    def _download_dir(self, component: str) -> Path:
        return self.component_dir(component) / ".download"

    def _state_path(self, component: str) -> Path:
        return self._download_dir(component) / "state.json"

    def _part_path(self, component: str, index: int) -> Path:
        return self._download_dir(component) / f"part_{index:05d}.bin"

    # ----------------------------------------------------------- verification
    def _marker_matches(self, model_file: ModelFile) -> bool:
        marker = self._marker_path(model_file.component)
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        final = self.file_path(model_file.component)
        try:
            return (
                data.get("sha256") == model_file.sha256
                and data.get("size") == model_file.size
                and final.stat().st_size == model_file.size
            )
        except OSError:
            return False

    def _write_marker(self, model_file: ModelFile) -> None:
        final = self.file_path(model_file.component)
        marker = {
            "sha256": model_file.sha256,
            "size": model_file.size,
            "source": model_file.repo_id or self.spec.repo_id,
            "revision": model_file.repo_revision or self.spec.repo_revision,
            "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mtime_ns": final.stat().st_mtime_ns,
        }
        marker_path = self._marker_path(model_file.component)
        tmp = marker_path.with_name(marker_path.name + ".tmp")
        tmp.write_text(json.dumps(marker, indent=2), encoding="utf-8")
        os.replace(tmp, self._marker_path(model_file.component))

    def missing_bytes(self) -> int:
        missing = 0
        for model_file in self.spec.files:
            final = self.file_path(model_file.component)
            if self._marker_matches(model_file):
                continue
            try:
                existing = final.stat().st_size if final.exists() else 0
            except OSError:
                existing = 0
            if existing == model_file.size:
                # A same-sized file is verified below and reused if valid.
                continue
            missing += max(0, model_file.size - existing)
        return missing

    # --------------------------------------------------------------- progress
    def _emit(self, stage: str, message: str, *, force: bool = False) -> None:
        if self.progress_cb is None:
            return
        now = time.monotonic()
        with self._emit_lock:
            if not force and now - self._last_emit < 0.12:
                return
            self._last_emit = now
            done, speed, eta = self._meter.snapshot()
            if stage in ("done", "probing", "idle"):
                speed = 0.0 if stage != "done" else speed
            event = DownloadProgress(
                stage=stage,
                precision=self.precision,
                done_bytes=done,
                total_bytes=self.spec.total_bytes,
                speed_bps=speed,
                eta_seconds=eta,
                current_component=self._current_component,
                current_label=self._current_label,
                file_index=self._file_index,
                file_count=len(self.spec.files),
                message=message,
                mirror_label=self._mirror_label,
            )
        try:
            self.progress_cb(event)
        except Exception:
            # UI errors must never abort a multi-gigabyte download.
            pass

    def _set_stage(self, stage: str, message: str, *, force: bool = True) -> None:
        self._stage = stage
        self._message = message
        self._emit(stage, message, force=force)

    # --------------------------------------------------------------- sessions
    def _session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = _merge_session()
            self._thread_local.session = session
            with self._sessions_lock:
                self._active_sessions.append(session)
        return session

    def _close_sessions(self) -> None:
        with self._sessions_lock:
            sessions = list(self._active_sessions)
            self._active_sessions.clear()
        for session in sessions:
            try:
                session.close()
            except Exception:
                pass
        self._thread_local = threading.local()

    # ------------------------------------------------------------------ probe
    def _probe_one(self, mirror: Mirror, probe_file: ModelFile) -> Optional[Dict[str, float]]:
        url = self._source_url(mirror, probe_file)
        session = _merge_session()
        try:
            started = time.monotonic()
            with session.get(
                url,
                headers={"Range": "bytes=0-262143"},
                stream=True,
                timeout=(5.0, 15.0),
            ) as response:
                if response.status_code != 206:
                    return None
                total = 0
                for chunk in response.iter_content(65536):
                    total += len(chunk)
                    if total >= 262144 or time.monotonic() - started > 18.0:
                        break
            elapsed = max(0.05, time.monotonic() - started)
            if total < 65536:
                return None
            return {
                "speed_bps": total / elapsed,
                "first_byte_s": elapsed,
                "probe_bytes": float(total),
            }
        except Exception:
            return None
        finally:
            try:
                session.close()
            except Exception:
                pass

    def _choose_mirrors(self) -> List[Mirror]:
        # Probe with the largest weight file: small config files cannot fill
        # the 256 KB Range sample and would leave every mirror "unhealthy".
        probe_file = max(self.spec.files, key=lambda model_file: model_file.size)
        self._set_stage("probing", "正在测试下载线路，自动选择最快的镜像…")
        results: Dict[str, Dict[str, float]] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self._mirror_order), thread_name_prefix="vosr-probe"
        ) as executor:
            futures = {
                executor.submit(self._probe_one, mirror, probe_file): mirror
                for mirror in self._mirror_order
            }
            try:
                done, _ = concurrent.futures.wait(
                    futures, timeout=self.probe_timeout, return_when=concurrent.futures.ALL_COMPLETED
                )
            except Exception:
                done = set()
            for future in done:
                mirror = futures[future]
                try:
                    result = future.result()
                except Exception:
                    result = None
                if result:
                    results[mirror.key] = result
        self.mirror_benchmarks = results
        healthy = sorted(
            (m for m in self._mirror_order if m.key in results),
            key=lambda m: results[m.key]["speed_bps"],
            reverse=True,
        )
        if self.mirror_key != "auto":
            preferred = MIRROR_BY_KEY[self.mirror_key]
            if preferred not in healthy:
                healthy.insert(0, preferred)
            else:
                healthy.remove(preferred)
                healthy.insert(0, preferred)
        if not healthy:
            # Probes can fail transiently. Still try every mirror with real
            # requests before giving up.
            healthy = list(self._mirror_order)
            if self.mirror_key in MIRROR_BY_KEY:
                preferred = MIRROR_BY_KEY[self.mirror_key]
                if preferred.key != "auto":
                    healthy.remove(preferred)
                    healthy.insert(0, preferred)
        best = healthy[0]
        self._mirror_label = best.label
        if best.key in results:
            best_speed = human_speed(results[best.key]["speed_bps"]).replace("/s", "/s")
            self._message = f"已选择 {best.label}（测速 {best_speed}）"
        else:
            self._message = f"线路测速未完成，先尝试 {best.label}"
        self._emit("probing", self._message, force=True)
        return healthy

    # ------------------------------------------------------------- downloads
    def _state_matches(self, state: dict, model_file: ModelFile) -> bool:
        try:
            return (
                int(state.get("version", 0)) == STATE_VERSION
                and str(state.get("sha256", "")).lower() == model_file.sha256
                and int(state.get("size", -1)) == model_file.size
                and int(state.get("segment_size", 0)) >= 1024 * 1024
            )
        except (TypeError, ValueError):
            return False

    def _load_or_init_state(self, model_file: ModelFile) -> dict:
        download_dir = self._download_dir(model_file.component)
        state_path = self._state_path(model_file.component)
        state: dict = {}
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        if not self._state_matches(state, model_file):
            if download_dir.exists():
                shutil.rmtree(download_dir, ignore_errors=True)
            download_dir.mkdir(parents=True, exist_ok=True)
            state = {
                "version": STATE_VERSION,
                "sha256": model_file.sha256,
                "size": model_file.size,
                "segment_size": self.segment_size,
                "created_at": time.time(),
            }
            self._write_json_atomic(state_path, state)
        return state

    @staticmethod
    def _write_json_atomic(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _segments(self, model_file: ModelFile, segment_size: int) -> List[Tuple[int, int]]:
        ranges: List[Tuple[int, int]] = []
        for start in range(0, model_file.size, segment_size):
            end = min(start + segment_size - 1, model_file.size - 1)
            ranges.append((start, end))
        return ranges

    def _download_piece(
        self,
        model_file: ModelFile,
        index: int,
        start: int,
        end: int,
        mirror_order: Sequence[Mirror],
        abort: threading.Event,
        failures: List[str],
    ) -> None:
        expected_len = end - start + 1
        part_path = self._part_path(model_file.component, index)
        session = self._session()
        max_attempts = 8
        last_error = "未知错误"
        for attempt in range(max_attempts):
            if abort.is_set() or self.cancel_event.is_set():
                return
            mirror = mirror_order[attempt % len(mirror_order)]
            url = self._source_url(mirror, model_file)
            existing = 0
            try:
                if part_path.exists():
                    existing = part_path.stat().st_size
                if existing > expected_len:
                    part_path.unlink(missing_ok=True)
                    self._meter.add(-existing)
                    existing = 0
                if existing == expected_len:
                    return
                headers = {
                    "Range": f"bytes={start + existing}-{end}",
                    "Accept-Encoding": "identity",
                }
                with session.get(
                    url,
                    headers=headers,
                    stream=True,
                    timeout=(6.0, 25.0),
                ) as response:
                    if response.status_code == 416 and existing == expected_len:
                        return
                    if response.status_code != 206:
                        if response.status_code in (401, 403, 404, 410):
                            raise DownloadError(
                                f"{mirror.label} 返回 HTTP {response.status_code}"
                            )
                        raise DownloadError(
                            f"{mirror.label} 未返回分片响应（HTTP {response.status_code}）"
                        )
                    content_range = response.headers.get("Content-Range", "")
                    try:
                        expected_prefix = f"bytes {start + existing}-{end}/"
                        if not content_range.startswith(expected_prefix):
                            raise DownloadError(
                                f"Content-Range 不匹配: {content_range[:60]}"
                            )
                    except AttributeError:
                        raise DownloadError("Content-Range 响应头异常")
                    mode = "ab" if existing else "wb"
                    with open(part_path, mode) as handle:
                        window_started = time.monotonic()
                        window_bytes = 0
                        for chunk in response.iter_content(chunk_size=256 * 1024):
                            if abort.is_set() or self.cancel_event.is_set():
                                return
                            if not chunk:
                                continue
                            current = handle.tell()
                            if current + len(chunk) > expected_len:
                                chunk = chunk[: expected_len - current]
                            if not chunk:
                                break
                            handle.write(chunk)
                            self._meter.add(len(chunk))
                            window_bytes += len(chunk)
                            self._emit("downloading", self._message)
                            now_window = time.monotonic()
                            if now_window - window_started >= 30.0:
                                # A trickling CDN connection can otherwise stay
                                # alive for many minutes. Drop it and rotate to
                                # the next mirror when throughput is below
                                # ~20 KB/s over a 30 second window.
                                if window_bytes < 600 * 1024:
                                    raise DownloadError(
                                        f"{mirror.label} 速度过低，自动切换线路"
                                    )
                                window_started = now_window
                                window_bytes = 0
                            if handle.tell() >= expected_len:
                                break
                size_now = part_path.stat().st_size if part_path.exists() else 0
                if size_now == expected_len:
                    return
                last_error = f"连接提前结束（{size_now}/{expected_len} 字节）"
            except DownloadCancelled:
                return
            except Exception as exc:  # noqa: BLE001 - network errors are expected
                last_error = f"{mirror.label}: {exc}"
                if part_path.exists():
                    try:
                        # Bytes already counted are exactly what is on disk, so
                        # keep them and resume the range on the next attempt.
                        pass
                    except OSError:
                        pass
            if attempt + 1 < max_attempts:
                wait = min(8.0, 0.45 * (2**attempt))
                if abort.wait(wait) or self.cancel_event.wait(0):
                    return
        failures.append(f"分片 {index + 1}: {last_error}")

    def _merge_parts(
        self, model_file: ModelFile, ranges: Sequence[Tuple[int, int]]
    ) -> Path:
        final = self.file_path(model_file.component)
        tmp_final = final.with_name(final.name + ".tmp")
        tmp_final.parent.mkdir(parents=True, exist_ok=True)
        if tmp_final.exists():
            tmp_final.unlink()
        self._set_stage("merging", f"正在合并 {model_file.label} 分片…")
        with open(tmp_final, "wb") as out:
            for index, (start, end) in enumerate(ranges):
                if self.cancel_event.is_set():
                    out.close()
                    tmp_final.unlink(missing_ok=True)
                    raise DownloadCancelled("下载已取消")
                part = self._part_path(model_file.component, index)
                expected_len = end - start + 1
                if not part.exists() or part.stat().st_size != expected_len:
                    raise DownloadError(f"分片 {index + 1} 不完整，无法合并")
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
                # The transfer meter already sits at 100% of this file. Keep it
                # there while local disk I/O merges the pieces.
                self._emit("merging", f"正在合并 {model_file.label} 分片…", force=True)
        os.replace(tmp_final, final)
        return final

    def _download_file(
        self,
        model_file: ModelFile,
        file_index: int,
        base_done: int,
        mirror_order: Sequence[Mirror],
    ) -> None:
        self._base_done = base_done
        self._current_component = model_file.component
        self._current_label = model_file.label
        self._file_index = file_index + 1
        final = self.file_path(model_file.component)
        marker = self._marker_path(model_file.component)
        final.parent.mkdir(parents=True, exist_ok=True)

        # 1) Already downloaded and verified. Reuse without network traffic.
        if self._marker_matches(model_file):
            self._meter.add(model_file.size)
            self._emit(
                "downloading",
                f"{model_file.label} 已就绪",
                force=True,
            )
            return

        # 2) A file with the right size may have been copied in manually.
        if final.exists() and final.stat().st_size == model_file.size:
            self._set_stage("verifying", f"正在校验已有文件 · {model_file.label}")
            self._meter.set_done(base_done + model_file.size)
            try:
                if sha256_file(final, self.cancel_event) == model_file.sha256:
                    self._write_marker(model_file)
                    self._emit("downloading", f"{model_file.label} 校验通过", force=True)
                    return
            except DownloadCancelled:
                raise
            except OSError:
                pass
            final.unlink(missing_ok=True)
            marker.unlink(missing_ok=True)
            # Rewind the progress that was advanced for the failed file.
            self._meter.set_done(base_done)
            self._meter.reset(base_done)
        elif final.exists():
            final.unlink(missing_ok=True)
            marker.unlink(missing_ok=True)

        # 3) Resume or start a segmented download.
        state = self._load_or_init_state(model_file)
        segment_size = int(state["segment_size"])
        ranges = self._segments(model_file, segment_size)
        done_on_disk = 0
        for index, (start, end) in enumerate(ranges):
            part = self._part_path(model_file.component, index)
            if part.exists() and part.stat().st_size == end - start + 1:
                done_on_disk += end - start + 1
        self._meter.reset(base_done + done_on_disk)
        self._message = (
            f"正在下载 {model_file.label} · {file_index + 1}/{len(self.spec.files)}"
        )
        self._emit("downloading", self._message, force=True)

        abort = threading.Event()
        failures: List[str] = []
        pending = []
        for index, (start, end) in enumerate(ranges):
            part = self._part_path(model_file.component, index)
            if part.exists() and part.stat().st_size == end - start + 1:
                continue
            pending.append((index, start, end))

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(self.connections, max(1, len(pending))),
                thread_name_prefix="vosr-dl",
            ) as executor:
                futures = [
                    executor.submit(
                        self._download_piece,
                        model_file,
                        index,
                        start,
                        end,
                        mirror_order,
                        abort,
                        failures,
                    )
                    for index, start, end in pending
                ]
                for future in concurrent.futures.as_completed(futures):
                    if self.cancel_event.is_set():
                        abort.set()
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        failures.append(str(exc))
                        abort.set()
        except BaseException:
            abort.set()
            raise

        if self.cancel_event.is_set():
            raise DownloadCancelled("下载已取消，进度已保留")
        missing_parts = [
            index
            for index, (start, end) in enumerate(ranges)
            if not self._part_path(model_file.component, index).exists()
            or self._part_path(model_file.component, index).stat().st_size
            != end - start + 1
        ]
        if failures or missing_parts:
            detail = failures[0] if failures else f"缺少分片 {missing_parts[:3]}"
            raise DownloadError(
                f"{model_file.label} 下载失败：{detail}。进度已保留，重试将断点续传。"
            )

        # 4) Merge, verify, publish, clean up.
        self._merge_parts(model_file, ranges)
        self._set_stage("verifying", f"正在校验 SHA-256 · {model_file.label}")
        digest = sha256_file(final, self.cancel_event)
        if digest.lower() != model_file.sha256:
            final.unlink(missing_ok=True)
            shutil.rmtree(self._download_dir(model_file.component), ignore_errors=True)
            raise ChecksumError(
                f"{model_file.label} 校验失败（SHA-256 不匹配），已丢弃损坏文件，请重新下载。"
            )
        self._write_marker(model_file)
        shutil.rmtree(self._download_dir(model_file.component), ignore_errors=True)
        self._set_stage("downloading", f"{model_file.label} 下载并校验完成")

    # ------------------------------------------------------------------- main
    def download(self) -> Path:
        """Download the selected precision, returning its model directory.

        Raises DownloadCancelled when cancelled (progress kept on disk) and
        DownloadError for unrecoverable network or checksum failures.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        self._set_stage("probing", f"准备下载 {self.spec.name}…")
        mirror_order = self._choose_mirrors()
        base_done = 0
        for file_index, model_file in enumerate(self.spec.files):
            if self.cancel_event.is_set():
                raise DownloadCancelled("下载已取消，进度已保留")
            self._download_file(model_file, file_index, base_done, mirror_order)
            base_done += model_file.size
        self._meter.set_done(self.spec.total_bytes)
        self._set_stage("done", f"{self.spec.name} 已就绪，可以开始超清放大")
        return self.root

    def close(self) -> None:
        self._close_sessions()

    def __enter__(self) -> "ModelDownloader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def model_file_marker(root: Path, spec: ModelSpec, model_file: ModelFile) -> Path:
    """Marker next to the installed file (legacy layout keeps its old spot)."""
    if model_file.dest_path:
        target = spec.path_of(root.parent, model_file)
        return target.with_name(target.name + ".verified.json")
    return root / model_file.component / ".verified.json"


def model_installed(model_dir: Path | str, precision: str) -> bool:
    """Cheap installed check: file sizes plus verified markers."""
    root = Path(model_dir) / precision
    spec = MODELS[precision]
    for model_file in spec.files:
        final = spec.path_of(model_dir, model_file)
        marker = model_file_marker(root, spec, model_file)
        try:
            if final.stat().st_size != model_file.size:
                return False
            data = json.loads(marker.read_text(encoding="utf-8"))
            if data.get("sha256") != model_file.sha256 or data.get("size") != model_file.size:
                return False
        except (OSError, ValueError):
            return False
    return True


def existing_bytes(model_dir: Path | str, precision: str) -> int:
    """Bytes already present (verified files or resumable part files)."""
    root = Path(model_dir) / precision
    spec = MODELS[precision]
    total = 0
    for model_file in spec.files:
        comp = root / model_file.component
        final = spec.path_of(model_dir, model_file)
        marker = model_file_marker(root, spec, model_file)
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
            if (
                data.get("sha256") == model_file.sha256
                and final.stat().st_size == model_file.size
            ):
                total += model_file.size
                continue
        except (OSError, ValueError):
            pass
        if final.exists():
            total += min(final.stat().st_size, model_file.size)
            continue
        part_dir = comp / ".download"
        try:
            state = json.loads((part_dir / "state.json").read_text(encoding="utf-8"))
            if state.get("sha256") != model_file.sha256 or state.get("size") != model_file.size:
                continue
            seg = int(state.get("segment_size", DEFAULT_SEGMENT_SIZE))
        except (OSError, ValueError):
            continue
        try:
            for part in part_dir.glob("part_*.bin"):
                total += min(part.stat().st_size, seg)
        except OSError:
            pass
    return min(total, MODELS[precision].total_bytes)
