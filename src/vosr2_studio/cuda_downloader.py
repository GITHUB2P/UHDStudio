"""Download, verify and install the optional CUDA runtime component in-app.

The component is assembled from eight pinned binary wheels published on PyPI
(``onnxruntime-gpu`` 1.24.4 and the CUDA 12 / cuDNN 9 runtime wheels it needs).
Wheels are fetched from a selectable PyPI mirror with parallel ranged
connections and resume support, verified against fixed SHA-256 digests, then
only the runtime ``onnxruntime`` package and NVIDIA ``bin/*.dll`` files are
extracted into ``<install dir>/cuda_runtime``.

This module is deliberately independent of the model downloader UI: the model
center shows it as a compact accelerator module and all long work happens on a
background thread with progress events posted through a callback.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter

from .cuda_runtime import (
    MANIFEST_NAME,
    default_runtime_dir,
    is_cuda_runtime_installed,
)
from .downloader import (
    DownloadCancelled,
    DownloadError,
    ChecksumError,
    _SpeedMeter,
    _merge_session,
    sha256_file,
)
from .registry import human_bytes, human_speed


CUDA_RUNTIME_ID = "1.24.4-cu12.9"
# Exact extracted size of the pinned wheels (measured when building 1.4.0);
# used for the up-front disk-space check before downloading ~1.7 GiB.
EXTRACT_ESTIMATE_BYTES = 2_900_000_000
DEFAULT_SEGMENT_SIZE = 8 * 1024 * 1024
DEFAULT_CONNECTIONS = 16
STATE_VERSION = 1

# Stage weights of the overall progress bar.
_DOWNLOAD_WEIGHT = 0.84
_VERIFY_WEIGHT = 0.04
_EXTRACT_WEIGHT = 0.12


@dataclass(frozen=True)
class CudaWheel:
    package: str
    label: str
    filename: str
    size: int
    sha256: str
    kind: str  # "onnxruntime" or "nvidia"

    @property
    def normalized_name(self) -> str:
        return re.sub(r"[-_.]+", "-", self.package).lower()


# Pinned to the exact wheels resolved for onnxruntime-gpu 1.24.4 on Windows
# x64 / CPython 3.12 (the interpreter frozen into the application). The
# onnxruntime package is pure Python + native DLLs, so it loads from the
# component without depending on the host Python version.
CUDA_WHEELS: Tuple[CudaWheel, ...] = (
    CudaWheel(
        package="onnxruntime-gpu",
        label="ONNX Runtime GPU 1.24.4",
        filename="onnxruntime_gpu-1.24.4-cp312-cp312-win_amd64.whl",
        size=207_197_978,
        sha256="da5c1e327d8e119a831be2790e69f93cf6daab9145ed0aca7577f412a620f709",
        kind="onnxruntime",
    ),
    CudaWheel(
        package="nvidia-cudnn-cu12",
        label="NVIDIA cuDNN 9",
        filename="nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
        size=698_319_054,
        sha256="69e3b98a4307d9981cdb9503e252a9c7d1d760ded838b5728db98b714ba97088",
        kind="nvidia",
    ),
    CudaWheel(
        package="nvidia-cublas-cu12",
        label="NVIDIA cuBLAS 12",
        filename="nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
        size=553_162_896,
        sha256="623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
        kind="nvidia",
    ),
    CudaWheel(
        package="nvidia-cufft-cu12",
        label="NVIDIA cuFFT 11",
        filename="nvidia_cufft_cu12-11.4.1.4-py3-none-win_amd64.whl",
        size=200_067_309,
        sha256="8e5bfaac795e93f80611f807d42844e8e27e340e0cde270dcb6c65386d795b80",
        kind="nvidia",
    ),
    CudaWheel(
        package="nvidia-cuda-nvrtc-cu12",
        label="NVIDIA NVRTC 12",
        filename="nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
        size=76_408_187,
        sha256="72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349",
        kind="nvidia",
    ),
    CudaWheel(
        package="nvidia-curand-cu12",
        label="NVIDIA cuRAND 10",
        filename="nvidia_curand_cu12-10.3.10.19-py3-none-win_amd64.whl",
        size=68_774_847,
        sha256="e8129e6ac40dc123bd948e33d3e11b4aa617d87a583fa2f21b3210e90c743cde",
        kind="nvidia",
    ),
    CudaWheel(
        package="nvidia-nvjitlink-cu12",
        label="NVIDIA nvJitLink 12",
        filename="nvidia_nvjitlink_cu12-12.9.86-py3-none-win_amd64.whl",
        size=35_584_936,
        sha256="cc6fcec260ca843c10e34c936921a1c426b351753587fdd638e8cff7b16bb9db",
        kind="nvidia",
    ),
    CudaWheel(
        package="nvidia-cuda-runtime-cu12",
        label="NVIDIA CUDA Runtime 12",
        filename="nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl",
        size=3_591_604,
        sha256="8e018af8fa02363876860388bd10ccb89eb9ab8fb0aa749aaf58430a9f7c4891",
        kind="nvidia",
    ),
)


@dataclass(frozen=True)
class CudaMirror:
    key: str
    label: str
    simple_url: str


CUDA_MIRRORS: Tuple[CudaMirror, ...] = (
    CudaMirror(
        "huawei",
        "华为云镜像",
        "https://mirrors.huaweicloud.com/repository/pypi/simple/",
    ),
    CudaMirror(
        "tuna",
        "清华大学镜像",
        "https://pypi.tuna.tsinghua.edu.cn/simple/",
    ),
    CudaMirror(
        "pypi",
        "PyPI 官方源",
        "https://pypi.org/simple/",
    ),
)


@dataclass
class CudaProgress:
    stage: str
    fraction: float
    done_bytes: int
    total_bytes: int
    speed_bps: float = 0.0
    eta_seconds: Optional[float] = None
    current_label: str = ""
    file_index: int = 0
    file_count: int = 0
    message: str = ""
    mirror_label: str = ""


def total_download_bytes(wheels: Sequence[CudaWheel] = CUDA_WHEELS) -> int:
    return sum(w.size for w in wheels)


def _parse_simple_links(html: str, page_url: str) -> Dict[str, str]:
    """Map wheel filenames to absolute download URLs in a PEP 503 page."""
    links: Dict[str, str] = {}
    pattern = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
    for match in pattern.finditer(html):
        href = match.group(1).strip()
        if "#" in href:
            href = href.split("#", 1)[0]
        if not href:
            continue
        absolute = urljoin(page_url, href)
        filename = absolute.rsplit("/", 1)[-1]
        if filename.lower().endswith(".whl"):
            links[filename] = absolute
    return links


def _selected_zip_members(
    wheel: CudaWheel, path: Path
) -> Tuple[List[Tuple[zipfile.ZipInfo, str]], int]:
    """Return (ZipInfo, relative target name) pairs and their total bytes."""
    selected: List[Tuple[zipfile.ZipInfo, str]] = []
    total = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if name.startswith("__MACOSX/") or "/__pycache__/" in f"/{name}":
                continue
            take = False
            if wheel.kind == "onnxruntime":
                take = name.startswith("onnxruntime/")
            elif wheel.kind == "nvidia":
                take = bool(re.match(r"^nvidia/[^/]+/bin/.+\.dll$", name, re.IGNORECASE))
            if take:
                selected.append((info, name))
                total += max(0, int(info.file_size))
    return selected, total


class CudaRuntimeDownloader:
    """Download wheels, build the CUDA component and atomically install it."""

    def __init__(
        self,
        install_dir: Optional[Path | str] = None,
        *,
        progress_cb: Optional[Callable[[CudaProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        connections: int = DEFAULT_CONNECTIONS,
        segment_size: int = DEFAULT_SEGMENT_SIZE,
        mirror_key: str = "auto",
        wheels: Optional[Sequence[CudaWheel]] = None,
        mirrors: Optional[Sequence[CudaMirror]] = None,
        probe_timeout: float = 12.0,
    ) -> None:
        if install_dir is None:
            install_dir = default_runtime_dir().parent
        self.install_dir = Path(install_dir)
        self.install_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir = self.install_dir / "cuda_runtime"
        self.work_dir = self.install_dir / ".cuda_download"
        self.wheels_dir = self.work_dir / "wheels"
        self.parts_root = self.work_dir / "parts"
        self.staging_dir = self.work_dir / "staging"
        self.wheels: Tuple[CudaWheel, ...] = tuple(wheels or CUDA_WHEELS)
        self.mirrors: Tuple[CudaMirror, ...] = tuple(mirrors or CUDA_MIRRORS)
        self.mirror_key = mirror_key
        self.connections = max(1, min(32, int(connections or DEFAULT_CONNECTIONS)))
        self.segment_size = max(1024 * 1024, int(segment_size))
        self.progress_cb = progress_cb
        self.cancel_event = cancel_event or threading.Event()
        self.probe_timeout = probe_timeout

        self.total_download = total_download_bytes(self.wheels)
        self._meter = _SpeedMeter(self.total_download)
        self._last_emit = 0.0
        self._emit_lock = threading.Lock()
        self._message = ""
        self._stage = "idle"
        self._current_label = ""
        self._file_index = 0
        self._mirror_label = ""
        self._overall_fraction = 0.0
        self._thread_local = threading.local()
        self._active_sessions: List[requests.Session] = []
        self._sessions_lock = threading.Lock()
        self._index_cache: Dict[Tuple[str, str], Dict[str, str]] = {}
        self._index_lock = threading.Lock()
        self._wheel_paths: Dict[str, Path] = {
            wheel.filename: self.wheels_dir / wheel.filename for wheel in self.wheels
        }

    # ------------------------------------------------------------------ events
    def _emit(
        self,
        stage: str,
        message: str,
        fraction: Optional[float] = None,
        *,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if fraction is not None:
            self._overall_fraction = max(self._overall_fraction, max(0.0, min(1.0, fraction)))
        with self._emit_lock:
            if not force and now - self._last_emit < 0.12:
                return
            self._last_emit = now
            done, speed, eta = self._meter.snapshot()
            if stage in ("probing", "verifying", "extracting"):
                speed = 0.0
                eta = None
            event = CudaProgress(
                stage=stage,
                fraction=self._overall_fraction,
                done_bytes=done,
                total_bytes=self.total_download,
                speed_bps=speed,
                eta_seconds=eta,
                current_label=self._current_label,
                file_index=self._file_index,
                file_count=len(self.wheels),
                message=message,
                mirror_label=self._mirror_label,
            )
        self._message = message
        self._stage = stage
        if self.progress_cb is not None:
            try:
                self.progress_cb(event)
            except Exception:
                pass

    def _set_stage(
        self, stage: str, message: str, fraction: Optional[float] = None, *, force: bool = True
    ) -> None:
        self._emit(stage, message, fraction, force=force)

    def _check_cancelled(self, message: str = "下载已取消，已下载内容已保留") -> None:
        if self.cancel_event.is_set():
            raise DownloadCancelled(message)

    # --------------------------------------------------------------- sessions
    def _session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = _merge_session()
            try:
                session.headers["User-Agent"] = "VOSR2Studio/1.4 (+cuda-runtime-installer)"
            except Exception:
                pass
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

    # ------------------------------------------------------------- resolution
    def _mirror_index(self, mirror: CudaMirror, package: str) -> Optional[Dict[str, str]]:
        key = (mirror.key, package)
        with self._index_lock:
            cached = self._index_cache.get(key)
        if cached is not None:
            return cached
        page_url = f"{mirror.simple_url}{package}/"
        session = _merge_session()
        try:
            response = session.get(page_url, timeout=(5.0, 12.0))
            if response.status_code != 200:
                return None
            links = _parse_simple_links(response.text, page_url)
        except Exception:
            return None
        finally:
            try:
                session.close()
            except Exception:
                pass
        with self._index_lock:
            self._index_cache[key] = links
        return links

    def _probe_mirror(self, mirror: CudaMirror) -> Optional[Tuple[CudaMirror, float]]:
        wheel = self.wheels[0]
        links = self._mirror_index(mirror, wheel.normalized_name)
        if not links or wheel.filename not in links:
            return None
        url = links[wheel.filename]
        session = _merge_session()
        try:
            started = time.monotonic()
            with session.get(
                url,
                headers={"Range": "bytes=0-131071", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(5.0, 12.0),
            ) as response:
                if response.status_code != 206:
                    # Some mirrors do not serve ranges for HEAD-like probes;
                    # a reachable page/URL is still a healthy candidate.
                    if response.status_code == 200:
                        return mirror, 8 * 1024 * 1024.0
                    return None
                got = 0
                for chunk in response.iter_content(32768):
                    got += len(chunk)
                    if got >= 131072 or time.monotonic() - started > 8.0:
                        break
            elapsed = max(0.05, time.monotonic() - started)
            if got < 16384:
                return None
            return mirror, got / elapsed
        except Exception:
            return None
        finally:
            try:
                session.close()
            except Exception:
                pass

    def _choose_mirrors(self) -> List[CudaMirror]:
        self._set_stage("probing", "正在测试 CUDA 组件下载线路…", 0.0)
        results: Dict[str, float] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(self.mirrors)), thread_name_prefix="vosr-cuda-probe"
        ) as executor:
            futures = [executor.submit(self._probe_mirror, m) for m in self.mirrors]
            try:
                for future in concurrent.futures.as_completed(futures, timeout=self.probe_timeout):
                    try:
                        result = future.result()
                    except Exception:
                        result = None
                    if result:
                        results[result[0].key] = result[1]
            except Exception:
                pass
        healthy = sorted(
            (m for m in self.mirrors if m.key in results),
            key=lambda m: results[m.key],
            reverse=True,
        )
        if self.mirror_key and self.mirror_key != "auto":
            preferred = next((m for m in self.mirrors if m.key == self.mirror_key), None)
            if preferred is not None:
                if preferred in healthy:
                    healthy.remove(preferred)
                healthy.insert(0, preferred)
        if not healthy:
            healthy = list(self.mirrors)
        best = healthy[0]
        self._mirror_label = best.label
        if best.key in results:
            speed = human_speed(results[best.key])
            self._emit(
                "probing",
                f"已选择 {best.label}（测速 {speed}）",
                0.0,
                force=True,
            )
        else:
            self._emit(
                "probing",
                f"线路测速未完成，先尝试 {best.label}",
                0.0,
                force=True,
            )
        return healthy

    def _resolve_sources(
        self, mirror_order: Sequence[CudaMirror]
    ) -> Dict[int, List[Tuple[CudaMirror, str]]]:
        """Resolve every wheel on every healthy mirror, best mirror first."""

        def resolve_one(index: int, wheel: CudaWheel) -> Tuple[int, List[Tuple[CudaMirror, str]]]:
            sources: List[Tuple[CudaMirror, str]] = []
            for mirror in mirror_order:
                links = self._mirror_index(mirror, wheel.normalized_name)
                if links and wheel.filename in links:
                    sources.append((mirror, links[wheel.filename]))
            return index, sources

        resolved: Dict[int, List[Tuple[CudaMirror, str]]] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(6, max(1, len(self.wheels))), thread_name_prefix="vosr-cuda-index"
        ) as executor:
            futures = [
                executor.submit(resolve_one, index, wheel)
                for index, wheel in enumerate(self.wheels)
            ]
            for future in concurrent.futures.as_completed(futures):
                try:
                    index, sources = future.result()
                except Exception:
                    continue
                resolved[index] = sources
        # If some wheel could not be resolved anywhere, report a clear error.
        missing = [self.wheels[i].label for i in range(len(self.wheels)) if not resolved.get(i)]
        if missing:
            raise DownloadError(
                "无法从 PyPI 镜像获取 CUDA 组件文件信息："
                + "、".join(missing[:3])
                + "。请检查网络后重试。"
            )
        return resolved

    # ------------------------------------------------------------- downloading
    def _wheel_marker(self, wheel: CudaWheel) -> Path:
        return self.wheels_dir / f"{wheel.filename}.verified.json"

    def _wheel_verified(self, wheel: CudaWheel) -> bool:
        path = self._wheel_paths[wheel.filename]
        marker = self._wheel_marker(wheel)
        try:
            if path.stat().st_size != wheel.size:
                return False
            data = json.loads(marker.read_text(encoding="utf-8"))
            return data.get("sha256") == wheel.sha256 and data.get("size") == wheel.size
        except (OSError, ValueError):
            return False

    def _mark_wheel(self, wheel: CudaWheel) -> None:
        marker = self._wheel_marker(wheel)
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"sha256": wheel.sha256, "size": wheel.size, "verified_at": time.time()},
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, marker)

    def _load_or_init_state(self, wheel: CudaWheel) -> dict:
        parts_dir = self.parts_root / wheel.normalized_name
        state_path = parts_dir / "state.json"
        state: dict = {}
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        valid = (
            int(state.get("version", 0)) == STATE_VERSION
            and str(state.get("sha256", "")).lower() == wheel.sha256
            and int(state.get("size", -1)) == wheel.size
            and int(state.get("segment_size", 0)) >= 1024 * 1024
        )
        if not valid:
            if parts_dir.exists():
                shutil.rmtree(parts_dir, ignore_errors=True)
            parts_dir.mkdir(parents=True, exist_ok=True)
            state = {
                "version": STATE_VERSION,
                "sha256": wheel.sha256,
                "size": wheel.size,
                "segment_size": self.segment_size,
                "created_at": time.time(),
            }
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(tmp, state_path)
        return state

    def _part_path(self, wheel: CudaWheel, index: int) -> Path:
        return self.parts_root / wheel.normalized_name / f"part_{index:05d}.bin"

    @staticmethod
    def _segments(size: int, segment_size: int) -> List[Tuple[int, int]]:
        return [
            (start, min(start + segment_size - 1, size - 1))
            for start in range(0, size, segment_size)
        ]

    def _download_piece(
        self,
        wheel: CudaWheel,
        index: int,
        start: int,
        end: int,
        sources: Sequence[Tuple[CudaMirror, str]],
        abort: threading.Event,
        failures: List[str],
    ) -> None:
        expected_len = end - start + 1
        part_path = self._part_path(wheel, index)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        session = self._session()
        max_attempts = 10
        last_error = "未知错误"
        for attempt in range(max_attempts):
            if abort.is_set() or self.cancel_event.is_set():
                return
            mirror, url = sources[attempt % len(sources)]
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
                with session.get(url, headers=headers, stream=True, timeout=(6.0, 25.0)) as response:
                    if response.status_code == 416 and existing == expected_len:
                        return
                    if response.status_code != 206:
                        raise DownloadError(
                            f"{mirror.label} 未返回分片响应（HTTP {response.status_code}）"
                        )
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {start + existing}-{end}/"):
                        raise DownloadError(f"Content-Range 不匹配: {content_range[:60]}")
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
                            done, _speed, _eta = self._meter.snapshot()
                            fraction = _DOWNLOAD_WEIGHT * min(1.0, done / max(1, self.total_download))
                            self._emit(
                                "downloading",
                                self._message,
                                fraction,
                            )
                            now_window = time.monotonic()
                            if now_window - window_started >= 25.0:
                                if window_bytes < 500 * 1024:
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
            except Exception as exc:  # noqa: BLE001 - network errors expected
                last_error = f"{mirror.label}: {exc}"
            if attempt + 1 < max_attempts:
                wait = min(6.0, 0.4 * (2**attempt))
                if abort.wait(wait) or self.cancel_event.wait(0):
                    return
        failures.append(f"分片 {index + 1}: {last_error}")

    def _merge_and_verify(self, wheel: CudaWheel, ranges: Sequence[Tuple[int, int]]) -> Path:
        final = self._wheel_paths[wheel.filename]
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(final.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        _done, _speed, _eta = self._meter.snapshot()
        self._set_stage(
            "downloading",
            f"正在合并 {wheel.label}…",
            _DOWNLOAD_WEIGHT * min(1.0, _done / max(1, self.total_download)),
        )
        try:
            with open(tmp, "wb") as out:
                for index, (start, end) in enumerate(ranges):
                    self._check_cancelled()
                    part = self._part_path(wheel, index)
                    expected_len = end - start + 1
                    if not part.exists() or part.stat().st_size != expected_len:
                        raise DownloadError(f"{wheel.label} 分片 {index + 1} 不完整")
                    with open(part, "rb") as src:
                        shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
            os.replace(tmp, final)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
        return final

    def _download_wheel(
        self,
        wheel: CudaWheel,
        wheel_index: int,
        sources: Sequence[Tuple[CudaMirror, str]],
        wheels_done_bytes: int,
    ) -> None:
        self._current_label = wheel.label
        self._file_index = wheel_index + 1
        self._message = f"正在下载 {wheel.label} · {wheel_index + 1}/{len(self.wheels)}"
        self._mirror_label = sources[0][0].label if sources else self._mirror_label
        final = self._wheel_paths[wheel.filename]
        final.parent.mkdir(parents=True, exist_ok=True)

        # Fast path: verified in a previous session (e.g. interrupted at extract).
        if self._wheel_verified(wheel):
            self._meter.set_done(wheels_done_bytes + wheel.size)
            self._emit(
                "downloading",
                f"{wheel.label} 已下载",
                _DOWNLOAD_WEIGHT * min(1.0, (wheels_done_bytes + wheel.size) / max(1, self.total_download)),
                force=True,
            )
            return

        # If a complete wheel exists without a marker, verify and reuse it.
        if final.exists() and final.stat().st_size == wheel.size:
            self._set_stage(
                "verifying",
                f"正在校验 {wheel.label}…",
                _DOWNLOAD_WEIGHT + 0.01,
            )
            self._meter.set_done(wheels_done_bytes + wheel.size)
            try:
                if sha256_file(final, self.cancel_event).lower() == wheel.sha256:
                    self._mark_wheel(wheel)
                    self._emit("downloading", f"{wheel.label} 校验通过", force=True)
                    return
            except DownloadCancelled:
                raise
            final.unlink(missing_ok=True)
            self._meter.set_done(wheels_done_bytes)
            self._meter.reset(wheels_done_bytes)
        elif final.exists():
            final.unlink(missing_ok=True)
            self._wheel_marker(wheel).unlink(missing_ok=True)

        state = self._load_or_init_state(wheel)
        segment_size = int(state["segment_size"])
        ranges = self._segments(wheel.size, segment_size)
        done_on_disk = 0
        for index, (start, end) in enumerate(ranges):
            part = self._part_path(wheel, index)
            if part.exists() and part.stat().st_size == end - start + 1:
                done_on_disk += end - start + 1
        self._meter.reset(wheels_done_bytes + done_on_disk)
        self._emit(
            "downloading",
            self._message,
            _DOWNLOAD_WEIGHT * min(1.0, (wheels_done_bytes + done_on_disk) / max(1, self.total_download)),
            force=True,
        )

        abort = threading.Event()
        failures: List[str] = []
        pending = [
            (index, start, end)
            for index, (start, end) in enumerate(ranges)
            if not (
                self._part_path(wheel, index).exists()
                and self._part_path(wheel, index).stat().st_size == end - start + 1
            )
        ]
        self._check_cancelled()
        if pending:
            try:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(self.connections, max(1, len(pending))),
                    thread_name_prefix="vosr-cuda-dl",
                ) as executor:
                    futures = [
                        executor.submit(
                            self._download_piece,
                            wheel,
                            index,
                            start,
                            end,
                            sources,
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
            raise DownloadCancelled("下载已取消，已下载的分片会保留，可稍后继续")
        missing_parts = [
            index
            for index, (start, end) in enumerate(ranges)
            if not self._part_path(wheel, index).exists()
            or self._part_path(wheel, index).stat().st_size != end - start + 1
        ]
        if failures or missing_parts:
            detail = failures[0] if failures else f"缺少分片 {missing_parts[:3]}"
            raise DownloadError(
                f"{wheel.label} 下载失败：{detail}。已下载的分片会保留，重试将断点续传。"
            )

        self._merge_and_verify(wheel, ranges)
        self._set_stage(
            "verifying",
            f"正在校验 SHA-256 · {wheel.label}",
            _DOWNLOAD_WEIGHT * min(1.0, (wheels_done_bytes + wheel.size) / max(1, self.total_download)),
        )
        digest = sha256_file(final, self.cancel_event).lower()
        if digest != wheel.sha256:
            final.unlink(missing_ok=True)
            shutil.rmtree(self.parts_root / wheel.normalized_name, ignore_errors=True)
            raise ChecksumError(
                f"{wheel.label} 校验失败（SHA-256 不匹配），已丢弃损坏文件，请重新下载。"
            )
        self._mark_wheel(wheel)
        shutil.rmtree(self.parts_root / wheel.normalized_name, ignore_errors=True)

    # --------------------------------------------------------------- extraction
    def _extract_all(self) -> Tuple[int, int]:
        self._check_cancelled()
        self._set_stage(
            "verifying",
            "正在校验全部 CUDA 组件文件…",
            _DOWNLOAD_WEIGHT + _VERIFY_WEIGHT * 0.25,
        )
        # Verify any wheel not yet marked (defensive; normal path marks each one).
        for wheel in self.wheels:
            self._check_cancelled()
            if not self._wheel_verified(wheel):
                path = self._wheel_paths[wheel.filename]
                if not path.is_file() or path.stat().st_size != wheel.size:
                    raise DownloadError(f"{wheel.label} 文件缺失，请重新下载。")
                if sha256_file(path, self.cancel_event).lower() != wheel.sha256:
                    path.unlink(missing_ok=True)
                    self._wheel_marker(wheel).unlink(missing_ok=True)
                    raise ChecksumError(f"{wheel.label} 校验失败，请重新下载。")
                self._mark_wheel(wheel)
        self._set_stage(
            "verifying",
            "CUDA 组件文件校验通过，准备解压安装…",
            _DOWNLOAD_WEIGHT + _VERIFY_WEIGHT,
        )

        selected_by_wheel: List[Tuple[CudaWheel, List[Tuple[zipfile.ZipInfo, str]]]] = []
        total_extract = 0
        for wheel in self.wheels:
            members, subtotal = _selected_zip_members(wheel, self._wheel_paths[wheel.filename])
            if not members:
                raise DownloadError(f"{wheel.label} 中未找到可安装的运行时文件。")
            selected_by_wheel.append((wheel, members, subtotal))
            total_extract += subtotal
        # Extract the largest wheels first and delete each wheel right after it
        # is unpacked. Peak temporary disk usage stays around 3 GB instead of
        # the ~4.6 GB needed when all wheels and the staging tree coexist.
        selected_by_wheel.sort(key=lambda item: item[2], reverse=True)

        try:
            free = shutil.disk_usage(self.install_dir).free
        except OSError:
            free = None
        wheels_on_disk = sum(
            self._wheel_paths[w.filename].stat().st_size
            for w in self.wheels
            if self._wheel_paths[w.filename].is_file()
        )
        needed_now = max(0, total_extract - wheels_on_disk) + 400 * 1024 * 1024
        if free is not None and free < needed_now:
            raise DownloadError(
                f"磁盘剩余空间不足：解压安装 CUDA 组件还需要约 {human_bytes(needed_now)}，"
                f"当前仅剩 {human_bytes(free)}。请清理磁盘后重试（已下载文件会保留）。"
            )

        if self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        staging_root = self.staging_dir.resolve()
        done_bytes = 0
        file_count = 0
        self._set_stage("extracting", "正在解压安装 CUDA 加速组件…", _DOWNLOAD_WEIGHT + _VERIFY_WEIGHT)
        try:
            for wheel, members, _subtotal in selected_by_wheel:
                self._current_label = wheel.label
                with zipfile.ZipFile(self._wheel_paths[wheel.filename]) as archive:
                    for info, name in members:
                        self._check_cancelled("安装已取消，已解压的文件已清理，可重新点击安装")
                        target = (self.staging_dir / name).resolve()
                        if staging_root != target and staging_root not in target.parents:
                            raise DownloadError("压缩包包含非法路径，已中止安装。")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(info) as src, open(target, "wb") as dst:
                            while True:
                                if self.cancel_event.is_set():
                                    raise DownloadCancelled("安装已取消，已解压的文件已清理，可重新点击安装")
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                                done_bytes += len(chunk)
                                fraction = (
                                    _DOWNLOAD_WEIGHT
                                    + _VERIFY_WEIGHT
                                    + _EXTRACT_WEIGHT
                                    * min(1.0, done_bytes / max(1, total_extract))
                                )
                                self._emit(
                                    "extracting",
                                    f"正在安装 {wheel.label}",
                                    fraction,
                                )
                        file_count += 1
                        # Preserve zip timestamps for normal files.
                        try:
                            ts = time.mktime(info.date_time + (0, 0, -1))
                            os.utime(target, (ts, ts))
                        except Exception:
                            pass
                # The verified wheel is no longer needed once unpacked.
                try:
                    self._wheel_paths[wheel.filename].unlink(missing_ok=True)
                    self._wheel_marker(wheel).unlink(missing_ok=True)
                except OSError:
                    pass

            self._check_cancelled("安装已取消，已解压的文件已清理，可重新点击安装")
            manifest = {
                "id": CUDA_RUNTIME_ID,
                "onnxruntime": "1.24.4",
                "cuda": "12.9",
                "cudnn": "9.29.0.40",
                "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "files": file_count,
                "extracted_bytes": done_bytes,
                "wheels": [
                    {
                        "package": w.package,
                        "filename": w.filename,
                        "size": w.size,
                        "sha256": w.sha256,
                    }
                    for w in self.wheels
                ],
            }
            (self.staging_dir / MANIFEST_NAME).write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self._install_staging()
        except DownloadCancelled:
            shutil.rmtree(self.staging_dir, ignore_errors=True)
            raise
        except Exception:
            shutil.rmtree(self.staging_dir, ignore_errors=True)
            raise
        return file_count, done_bytes

    def _merge_staging(self) -> None:
        """Copy the staged component over the existing directory in place.

        A directory that has ever been handed to ``os.add_dll_directory`` (or
        that an antivirus is scanning) can refuse a rename even when every
        file inside it is writable. Copying file by file avoids that wall and
        still ends with a complete, validated component.
        """
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                self.staging_dir,
                self.runtime_dir,
                dirs_exist_ok=True,
                copy_function=shutil.copy2,
            )
        except OSError as exc:
            raise DownloadError(
                "写入 CUDA 组件目录失败（目录被其它程序占用）："
                f"{exc}。请关闭正在运行的推理任务后重试；若仍失败，请重启电脑再安装。"
            ) from exc

    def _restore_backup(self, backup: Path) -> None:
        if not backup.exists() or self.runtime_dir.exists():
            return
        try:
            os.replace(backup, self.runtime_dir)
        except OSError:
            pass

    def _install_staging(self) -> None:
        backup = self.work_dir / "runtime_old"
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        had_existing = self.runtime_dir.exists()
        try:
            if had_existing:
                try:
                    os.replace(self.runtime_dir, backup)
                except OSError:
                    # The directory itself is held open (Windows keeps a
                    # handle for add_dll_directory / AV scans). Keep the old
                    # files in place and merge the new component into them.
                    self._merge_staging()
                else:
                    os.replace(self.staging_dir, self.runtime_dir)
            else:
                os.replace(self.staging_dir, self.runtime_dir)
        except DownloadError:
            # Leave runtime_old in place so a previously working component can
            # be recovered; if the old directory was already moved aside, put
            # it back so the app keeps a usable component after a failed merge.
            self._restore_backup(backup)
            raise
        except OSError as exc:
            # Renaming the staging tree can fail for the same directory-handle
            # reason; fall back to a file-by-file merge before giving up.
            try:
                self._merge_staging()
            except DownloadError:
                self._restore_backup(backup)
                raise
            if not self.runtime_dir.exists():
                self._restore_backup(backup)
                raise DownloadError(
                    "写入 CUDA 组件目录失败（可能是推理进程或其它程序正在占用文件）："
                    f"{exc}。请先关闭正在运行的推理任务和占用该目录的程序，再重新点击安装。"
                ) from exc
        finally:
            shutil.rmtree(self.staging_dir, ignore_errors=True)

        if not is_cuda_runtime_installed(self.runtime_dir):
            # Validation should never fail with the pinned extraction rules;
            # if it does, remove the broken directory and report clearly.
            shutil.rmtree(self.runtime_dir, ignore_errors=True)
            raise DownloadError("CUDA 组件安装后校验失败，请重试或检查磁盘空间。")
        shutil.rmtree(backup, ignore_errors=True)

    # -------------------------------------------------------------------- main
    def _precheck_disk_space(self) -> None:
        try:
            free = shutil.disk_usage(self.install_dir).free
        except OSError:
            return
        existing = 0
        if self.runtime_dir.exists():
            try:
                existing = sum(
                    p.stat().st_size for p in self.runtime_dir.rglob("*") if p.is_file()
                )
            except OSError:
                existing = 0
        # Fresh install peak is the download/extract working set (~3.2 GB);
        # replacing an existing component keeps it in place until the atomic
        # swap, so both have to fit at the same time.
        needed = max(self.total_download, EXTRACT_ESTIMATE_BYTES) + 350 * 1024 * 1024 + existing
        if free < needed:
            message = (
                f"安装 CUDA 加速组件至少需要约 {human_bytes(needed)} 可用磁盘空间，"
                f"当前所在磁盘仅剩 {human_bytes(free)}。"
            )
            if existing:
                message += (
                    "检测到已安装旧版组件；可先在模型中心移除旧组件以释放约 "
                    f"{human_bytes(existing)}，或清理磁盘后重试。"
                )
            else:
                message += "请清理磁盘空间后重试。"
            raise DownloadError(message)

    def download_and_install(self) -> Path:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.wheels_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._precheck_disk_space()
            mirror_order = self._choose_mirrors()
            self._check_cancelled()
            sources = self._resolve_sources(mirror_order)
            wheels_done = 0
            baseline = 0
            # Baseline bytes from already verified wheels keep progress smooth
            # when resuming after a pause or an extraction failure.
            for wheel in self.wheels:
                if self._wheel_verified(wheel):
                    baseline += wheel.size
            self._meter.reset(baseline)
            for index, wheel in enumerate(self.wheels):
                self._check_cancelled()
                if self._wheel_verified(wheel):
                    wheels_done += wheel.size
                    continue
                wheel_sources = sources.get(index) or []
                if not wheel_sources:
                    raise DownloadError(f"没有可用线路提供 {wheel.label}。")
                self._download_wheel(wheel, index, wheel_sources, wheels_done)
                wheels_done += wheel.size
                # _download_wheel reset baseline to wheels_done; advance meter.
                self._meter.set_done(wheels_done)
            self._meter.set_done(self.total_download)
            self._emit(
                "verifying",
                "全部组件已下载，正在准备安装…",
                _DOWNLOAD_WEIGHT + _VERIFY_WEIGHT * 0.5,
                force=True,
            )
            self._extract_all()
            # Success: clean the multi-gigabyte wheel cache.
            self._meter.set_done(self.total_download)
            self._overall_fraction = 1.0
            self._current_label = "CUDA 加速组件"
            self._emit(
                "done",
                "CUDA 加速组件安装完成，后续任务将在自动模式下优先使用 CUDA GPU",
                1.0,
                force=True,
            )
            shutil.rmtree(self.work_dir, ignore_errors=True)
            return self.runtime_dir
        except DownloadCancelled:
            shutil.rmtree(self.staging_dir, ignore_errors=True)
            raise

    def close(self) -> None:
        self._close_sessions()

    def __enter__(self) -> "CudaRuntimeDownloader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def cuda_work_bytes(install_dir: Optional[Path | str] = None) -> Tuple[int, int]:
    """Return (cached_bytes, total_wheel_bytes) under the install directory."""
    if install_dir is None:
        install_dir = default_runtime_dir().parent
    work = Path(install_dir) / ".cuda_download"
    cached = 0
    wheels_dir = work / "wheels"
    parts_root = work / "parts"
    try:
        for marker in wheels_dir.glob("*.verified.json"):
            name = marker.name[: -len(".verified.json")]
            target = wheels_dir / name
            if target.is_file():
                cached += target.stat().st_size
        if parts_root.is_dir():
            for wheel in CUDA_WHEELS:
                parts_dir = parts_root / wheel.normalized_name
                state_path = parts_dir / "state.json"
                try:
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if state.get("sha256") != wheel.sha256 or state.get("size") != wheel.size:
                    continue
                seg = int(state.get("segment_size", DEFAULT_SEGMENT_SIZE))
                for part in parts_dir.glob("part_*.bin"):
                    cached += min(part.stat().st_size, seg)
    except OSError:
        pass
    return min(cached, total_download_bytes()), total_download_bytes()