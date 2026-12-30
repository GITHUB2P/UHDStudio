"""On-demand PyTorch runtime for the optional diffusion upscale models.

The main installer stays small (ONNX Runtime only).  Models that are built on
PyTorch (currently Kandinsky ImageSR 2.0) need a private CPython plus a CUDA
build of PyTorch; this module downloads and assembles that interpreter inside
the user's model directory the first time such a model is installed.

Layout::

    <model_dir>/../ai_runtime/
        python/            embedded CPython 3.12 + site-packages
        payload/           bundled kandinsky_image_sr package and runner
        marker.json        installed component versions
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import requests

PYTHON_VERSION = "3.12.10"
PYTHON_TAG = "python312"
PYTHON_ZIP_URLS = (
    f"https://mirrors.huaweicloud.com/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip",
    f"https://mirrors.tuna.tsinghua.edu.cn/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip",
    f"https://registry.npmmirror.com/-/binary/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip",
    f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip",
)
PYTHON_ZIP_URL = PYTHON_ZIP_URLS[0]
GET_PIP_URLS = (
    "https://mirrors.aliyun.com/pypi/get-pip.py",
    "https://bootstrap.pypa.io/get-pip.py",
)
GET_PIP_URL = GET_PIP_URLS[0]
TORCH_VERSION = "2.9.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
TORCH_WHL_FILE = f"torch-{TORCH_VERSION}+cu128-cp312-cp312-win_amd64.whl"
TORCH_WHL_URL = f"{TORCH_INDEX}/torch-{TORCH_VERSION}%2Bcu128-cp312-cp312-win_amd64.whl"
TORCH_WHL_BYTES = 2_862_033_275
TORCH_SEGMENT = 24 * 1024 * 1024
PYPI_MIRRORS = (
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple",
    "https://pypi.org/simple",
)
CONVROT_PACKAGE = "comfy-kitchen>=0.2.42,<1"
PACKAGES = (
    "diffusers>=0.41",
    "accelerate>=0.31",
    "safetensors>=0.8",
    "numpy>=1.26,<3",
    "Pillow>=10",
    "tqdm",
    CONVROT_PACKAGE,
)
RUNTIME_VERSION = 1
ESTIMATED_BYTES = 4_700_000_000


class RuntimeError_(RuntimeError):
    """Raised when the AI runtime cannot be prepared."""


class RuntimeCancelled(RuntimeError_):
    pass


@dataclass
class RuntimeProgress:
    stage: str
    message: str
    fraction: float = 0.0
    done_bytes: int = 0
    total_bytes: int = ESTIMATED_BYTES
    detail: str = ""


def runtime_root(model_dir: Path | str) -> Path:
    """Runtime lives next to the model folder so it shares the same disk."""
    return Path(model_dir).resolve().parent / "ai_runtime"


def payload_dir() -> Path:
    """Directory holding the bundled python payload (frozen and source runs)."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        return base / "kandinsky_payload"
    return Path(__file__).resolve().parent / "ai_payload"


class AIRuntime:
    """Install and query the private PyTorch interpreter."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    # ------------------------------------------------------------- properties
    @property
    def python(self) -> Path:
        return self.root / "python" / "python.exe"

    @property
    def marker(self) -> Path:
        return self.root / "marker.json"

    @property
    def site_packages(self) -> Path:
        return self.root / "python" / "Lib" / "site-packages"

    def info(self) -> Dict[str, object]:
        data: Dict[str, object] = {}
        try:
            data = json.loads(self.marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        return data

    def installed(self) -> bool:
        if not self.python.is_file():
            return False
        info = self.info()
        if int(info.get("runtime_version", 0) or 0) < RUNTIME_VERSION:
            return False
        return (self.site_packages / "kandinsky_image_sr" / "__init__.py").is_file()

    def disk_bytes(self) -> int:
        total = 0
        if not self.root.exists():
            return 0
        for item in self.root.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
        return total

    def sync_payload(self) -> bool:
        """Refresh the bundled runner when the app ships a newer payload.

        An installed runtime owns a 4 GB PyTorch stack that must survive app
        upgrades, so the small Python payload is compared by content and
        copied over instead of reinstalling the whole runtime.
        """
        if not self.python.is_file():
            return False
        changed = False
        source = payload_dir()
        runner_src = source / "ai_runner.py"
        runner_dst = self.root / "ai_runner.py"
        if runner_src.is_file():
            try:
                fresh = runner_src.read_bytes()
                current = runner_dst.read_bytes() if runner_dst.is_file() else b""
                if fresh != current:
                    shutil.copy2(runner_src, runner_dst)
                    changed = True
            except OSError:
                pass
        package = self.site_packages / "kandinsky_image_sr" / "__init__.py"
        if not package.is_file():
            try:
                self._install_payload()
                changed = True
            except Exception:
                pass
            return changed
        # The runtime can outlive several app upgrades, so refresh small
        # changed Python modules (such as fast.py) in place as well.
        source_pkg = source / "kandinsky_image_sr"
        target_pkg = self.site_packages / "kandinsky_image_sr"
        if source_pkg.is_dir() and target_pkg.is_dir():
            for source_file in source_pkg.rglob("*.py"):
                if "__pycache__" in source_file.parts:
                    continue
                target_file = target_pkg / source_file.relative_to(source_pkg)
                try:
                    fresh = source_file.read_bytes()
                    current = target_file.read_bytes() if target_file.is_file() else b""
                    if fresh != current:
                        target_file.parent.mkdir(parents=True, exist_ok=True)
                        target_file.write_bytes(fresh)
                        changed = True
                except OSError:
                    continue
            if changed:
                shutil.rmtree(target_pkg / "__pycache__", ignore_errors=True)
        return changed

    def version_label(self) -> str:
        info = self.info()
        torch_version = str(info.get("torch") or TORCH_VERSION)
        return f"PyTorch {torch_version} · CUDA 12.8" if self.installed() else "未安装"

    def convrot_ready(self) -> bool:
        """Whether the INT8 ConvRot quantized matmul backend can be imported."""
        if not self.python.is_file():
            return False
        return self._run_python(["-c", "import comfy_kitchen"], timeout=90) == 0

    def ensure_convrot(
        self,
        progress: Optional[Callable[[RuntimeProgress], None]] = None,
    ) -> bool:
        """Install comfy-kitchen into an already-installed older runtime.

        Fresh runtimes include it in PACKAGES; users upgrading from 1.7.15/1.7.16
        keep their PyTorch stack and only pull this small component on demand.
        """
        if not self.installed():
            raise RuntimeError_("AI 运行时尚未安装，请先到模型中心下载 Kandinsky 模型")
        if self.convrot_ready():
            return False
        last_error = ""
        cancel = threading.Event()
        for mirror in PYPI_MIRRORS:
            self._emit(progress, "runtime", "正在补装 INT8 ConvRot 量化组件（comfy-kitchen 约 90 MB）…", 0.0)
            code, output = self._pip(
                [CONVROT_PACKAGE],
                index_url=mirror,
                progress=progress,
                cancel=cancel,
                start=0.0,
                end=1.0,
                label="comfy-kitchen",
            )
            if code == 0 and self.convrot_ready():
                shutil.rmtree(self.root / "pip-cache", ignore_errors=True)
                self._emit(progress, "runtime", "INT8 ConvRot 量化组件已就绪", 1.0)
                return True
            last_error = output[-600:] or "comfy-kitchen 安装失败"
        raise RuntimeError_("INT8 ConvRot 量化组件安装失败：\n" + last_error)

    # ---------------------------------------------------------------- install
    def install(
        self,
        progress: Optional[Callable[[RuntimeProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        with self._lock:
            self._install(progress, cancel_event or threading.Event())

    def _emit(
        self,
        progress: Optional[Callable[[RuntimeProgress], None]],
        stage: str,
        message: str,
        fraction: float,
        detail: str = "",
    ) -> None:
        if progress is None:
            return
        progress(
            RuntimeProgress(
                stage=stage,
                message=message,
                fraction=max(0.0, min(1.0, fraction)),
                done_bytes=int(ESTIMATED_BYTES * max(0.0, min(1.0, fraction))),
                detail=detail,
            )
        )

    def _install(
        self,
        progress: Optional[Callable[[RuntimeProgress], None]],
        cancel: threading.Event,
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._emit(progress, "runtime", "正在准备 AI 运行时目录…", 0.01)
        py_dir = self.root / "python"
        if not self.python.is_file():
            archive = self.root / "python-embed.zip"
            self._emit(progress, "runtime", "正在测速并选择最快的 Python 下载线路…", 0.012)
            url = self._fastest(PYTHON_ZIP_URLS, cancel)
            self._download(url, archive, progress, 0.01, 0.05, "正在下载 Python 运行时…", cancel)
            self._emit(progress, "runtime", "正在解压 Python 运行时…", 0.055)
            shutil.rmtree(py_dir, ignore_errors=True)
            py_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(py_dir)
            archive.unlink(missing_ok=True)
            self._patch_pth(py_dir)
        self.site_packages.mkdir(parents=True, exist_ok=True)

        pip_ok = self._run_python(["-m", "pip", "--version"], timeout=120) == 0
        if not pip_ok:
            get_pip = self.root / "get-pip.py"
            url = self._fastest(GET_PIP_URLS, cancel, probe_bytes=512 * 1024)
            self._download(url, get_pip, progress, 0.06, 0.08, "正在安装 pip…", cancel)
            code, output = self._run_python_capture([str(get_pip), "--no-warn-script-location"], timeout=600)
            if code != 0:
                raise RuntimeError_(f"pip 安装失败：{output[-400:]}")

        self._check_cancel(cancel)
        wheel = self.root / "downloads" / TORCH_WHL_FILE
        if not (wheel.is_file() and wheel.stat().st_size == TORCH_WHL_BYTES):
            self._emit(
                progress,
                "runtime",
                f"正在下载 PyTorch {TORCH_VERSION}（CUDA 12.8 · 2.7 GB，支持断点续传）…",
                0.10,
            )
            self._download_segmented(TORCH_WHL_URL, wheel, progress, 0.10, 0.70, "PyTorch", cancel)
        self._check_cancel(cancel)
        self._emit(progress, "runtime", "正在安装 PyTorch（解压约需 1–2 分钟）…", 0.71)
        torch_ok, torch_out, torch_mirror = self._pip_with_fallback(
            [str(wheel)],
            progress=progress,
            cancel=cancel,
            start=0.71,
            end=0.76,
            label=f"PyTorch {TORCH_VERSION}",
        )
        if not torch_ok:
            raise RuntimeError_(
                "PyTorch 安装失败（需要 NVIDIA 驱动与 CUDA 12.8 版 torch）。\n" + torch_out[-1200:]
            )

        self._check_cancel(cancel)
        ordered_mirrors = tuple(dict.fromkeys((torch_mirror, *PYPI_MIRRORS)))
        self._emit(progress, "runtime", "正在安装扩散模型依赖（diffusers / accelerate）…", 0.76)
        deps_ok, deps_out, _ = self._pip_with_fallback(
            list(PACKAGES),
            mirrors=ordered_mirrors,
            progress=progress,
            cancel=cancel,
            start=0.76,
            end=0.94,
            label="diffusers",
        )
        if not deps_ok:
            raise RuntimeError_("依赖安装失败：\n" + deps_out[-1200:])

        self._check_cancel(cancel)
        self._emit(progress, "runtime", "正在安装 Kandinsky 推理包…", 0.96)
        self._install_payload()
        self._verify_imports()

        # The 2.7 GB wheel and the pip cache are only needed while installing.
        self._emit(progress, "runtime", "正在清理安装缓存…", 0.98)
        shutil.rmtree(self.root / "downloads", ignore_errors=True)
        shutil.rmtree(self.root / "pip-cache", ignore_errors=True)
        (self.root / "get-pip.py").unlink(missing_ok=True)

        info = {
            "runtime_version": RUNTIME_VERSION,
            "python": PYTHON_VERSION,
            "torch": TORCH_VERSION,
            "cuda": "cu128",
            "installed_at": time.time(),
        }
        self.marker.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        self._emit(progress, "runtime", "AI 运行时已就绪", 1.0)

    def _fastest(self, urls: tuple[str, ...], cancel: threading.Event, probe_bytes: int = 2 * 1024 * 1024) -> str:
        """Pick the quickest mirror by timing a small ranged probe."""
        best_url, best_speed = urls[0], -1.0
        for url in urls:
            self._check_cancel(cancel)
            try:
                started = time.monotonic()
                with requests.get(
                    url,
                    headers={"Range": f"bytes=0-{probe_bytes - 1}"},
                    stream=True,
                    timeout=(6, 12),
                ) as response:
                    if response.status_code not in (200, 206):
                        continue
                    received = 0
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        received += len(chunk)
                        if received >= probe_bytes or time.monotonic() - started > 6:
                            break
                elapsed = max(0.15, time.monotonic() - started)
                speed = received / elapsed
                if speed > best_speed:
                    best_url, best_speed = url, speed
            except Exception:
                continue
        return best_url

    def _patch_pth(self, py_dir: Path) -> None:
        pth = py_dir / f"{PYTHON_TAG}._pth"
        lines = [f"{PYTHON_TAG}.zip", ".", "Lib\\site-packages", "", "import site", ""]
        pth.write_text("\n".join(lines), encoding="utf-8")

    def _download(
        self,
        url: str,
        target: Path,
        progress: Optional[Callable[[RuntimeProgress], None]],
        start: float,
        end: float,
        label: str,
        cancel: threading.Event,
    ) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            started = time.monotonic()
            with open(tmp, "wb") as handle:
                for chunk in response.iter_content(chunk_size=512 * 1024):
                    self._check_cancel(cancel)
                    if not chunk:
                        continue
                    handle.write(chunk)
                    done += len(chunk)
                    span = max(1, total)
                    fraction = start + (end - start) * min(1.0, done / span)
                    speed = done / max(0.1, time.monotonic() - started)
                    self._emit(
                        progress,
                        "runtime",
                        f"{label} {done/1048576:.0f}/{span/1048576:.0f} MB · {speed/1048576:.1f} MB/s",
                        fraction,
                    )
        os.replace(tmp, target)

    def _download_segmented(
        self,
        url: str,
        target: Path,
        progress: Optional[Callable[[RuntimeProgress], None]],
        start: float,
        end: float,
        label: str,
        cancel: threading.Event,
        workers: int = 8,
    ) -> None:
        """Resumable parallel download for the multi-gigabyte torch wheel.

        Each segment is written to its own ``.part`` file and resumes from the
        bytes already on disk, so a stalled CDN connection only costs a retry.
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        parts_dir = target.with_name(target.name + ".parts")
        parts_dir.mkdir(parents=True, exist_ok=True)
        total = TORCH_WHL_BYTES
        try:
            with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=(10, 20)) as probe:
                if probe.status_code == 206:
                    total = int(probe.headers.get("Content-Range", "bytes 0-0/0").split("/")[-1] or total)
        except Exception:
            pass
        segments: list[tuple[int, int]] = []
        offset = 0
        while offset < total:
            stop = min(total - 1, offset + TORCH_SEGMENT - 1)
            segments.append((offset, stop))
            offset = stop + 1
        counters = [0] * len(segments)
        for index, (seg_start, seg_stop) in enumerate(segments):
            part = parts_dir / f"{index:04d}.part"
            if part.is_file():
                counters[index] = min(part.stat().st_size, seg_stop - seg_start + 1)
        lock = threading.Lock()
        failures: list[str] = []

        def fetch(index: int, seg_start: int, seg_stop: int) -> None:
            part = parts_dir / f"{index:04d}.part"
            expected = seg_stop - seg_start + 1
            attempts = 0
            while True:
                if cancel.is_set():
                    return
                have = part.stat().st_size if part.is_file() else 0
                if have >= expected:
                    with lock:
                        counters[index] = expected
                    return
                attempts += 1
                if attempts > 40:
                    with lock:
                        failures.append(f"分片 {index} 多次重试仍失败")
                    return
                try:
                    headers = {"Range": f"bytes={seg_start + have}-{seg_stop}"}
                    with requests.get(url, headers=headers, stream=True, timeout=(10, 20)) as response:
                        if response.status_code == 206:
                            pass
                        elif response.status_code == 200 and seg_start + have == 0:
                            pass
                        else:
                            raise OSError(f"HTTP {response.status_code}")
                        with open(part, "ab") as handle:
                            for chunk in response.iter_content(chunk_size=512 * 1024):
                                if cancel.is_set():
                                    return
                                if not chunk:
                                    continue
                                handle.write(chunk)
                                have += len(chunk)
                                with lock:
                                    counters[index] = min(have, expected)
                    if have >= expected:
                        return
                except Exception as exc:  # retry with a fresh connection
                    if cancel.is_set():
                        return
                    time.sleep(min(6.0, 1.0 + attempts * 0.6))
                    if isinstance(exc, OSError) and "HTTP 404" in str(exc):
                        with lock:
                            failures.append(f"分片 {index}: {exc}")
                        return

        reporter_done = threading.Event()

        def report() -> None:
            started = time.monotonic()
            while not reporter_done.wait(0.8):
                with lock:
                    done = sum(counters)
                fraction = start + (end - start) * min(1.0, done / max(1, total))
                speed = done / max(0.2, time.monotonic() - started)
                self._emit(
                    progress,
                    "runtime",
                    f"{label} {done / 1048576:.0f}/{total / 1048576:.0f} MB · {speed / 1048576:.1f} MB/s",
                    fraction,
                )

        reporter = threading.Thread(target=report, daemon=True, name="runtime-progress")
        reporter.start()
        threads = []
        for index, (seg_start, seg_stop) in enumerate(segments):
            if counters[index] >= seg_stop - seg_start + 1:
                continue
            worker = threading.Thread(
                target=fetch, args=(index, seg_start, seg_stop), daemon=True, name=f"runtime-seg-{index}"
            )
            threads.append(worker)
        active = list(threads)
        while active:
            batch, active = active[:workers], active[workers:]
            for worker in batch:
                worker.start()
            for worker in batch:
                worker.join()
            self._check_cancel(cancel)
        reporter_done.set()
        reporter.join(timeout=2)
        self._check_cancel(cancel)
        if failures:
            raise RuntimeError_(failures[0])

        tmp = target.with_suffix(target.suffix + ".part")
        with open(tmp, "wb") as out:
            for index in range(len(segments)):
                part = parts_dir / f"{index:04d}.part"
                with open(part, "rb") as handle:
                    shutil.copyfileobj(handle, out, 8 * 1024 * 1024)
        os.replace(tmp, target)
        shutil.rmtree(parts_dir, ignore_errors=True)

    def _pip_with_fallback(
        self,
        packages: list[str],
        *,
        progress: Optional[Callable[[RuntimeProgress], None]],
        cancel: threading.Event,
        start: float,
        end: float,
        label: str,
        mirrors: Optional[tuple[str, ...]] = None,
    ) -> tuple[bool, str, str]:
        """Install packages with automatic mirror failover.

        pip treats an HTTP 403/404 from a package mirror as a fatal client
        error and never retries it.  A single mirror rejecting one dependency
        wheel must not abort the whole AI runtime installation, so try every
        configured mirror and keep the first working one for later steps.
        """
        order = tuple(mirrors or PYPI_MIRRORS)
        errors: list[str] = []
        last_mirror = order[0] if order else ""
        for index, mirror in enumerate(order):
            self._check_cancel(cancel)
            if index:
                self._emit(
                    progress,
                    "runtime",
                    f"{label} · 镜像访问失败，正在切换线路重试（{index + 1}/{len(order)}）…",
                    start,
                )
                time.sleep(0.8)
            code, output = self._pip(
                packages,
                index_url=mirror,
                progress=progress,
                cancel=cancel,
                start=start,
                end=end,
                label=label,
            )
            if code == 0:
                return True, "", mirror
            errors.append(f"{mirror}\n{output[-360:]}")
            last_mirror = mirror
        return False, "\n".join(errors), last_mirror

    def _pip(
        self,
        packages: list[str],
        *,
        index_url: str,
        progress: Optional[Callable[[RuntimeProgress], None]],
        cancel: threading.Event,
        start: float,
        end: float,
        label: str,
    ) -> tuple[int, str]:
        env = dict(os.environ)
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["PIP_NO_INPUT"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        cache = self.root / "pip-cache"
        env["PIP_CACHE_DIR"] = str(cache)
        command = [
            str(self.python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--timeout",
            "30",
            "--no-warn-script-location",
            "--progress-bar",
            "off",
            "--index-url",
            index_url,
            *packages,
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert process.stdout is not None
        tail: list[str] = []
        fraction = start
        for line in process.stdout:
            self._check_cancel(cancel)
            text = line.strip()
            if not text:
                continue
            tail.append(text)
            tail = tail[-40:]
            if text.startswith("Downloading") or text.startswith("Collecting") or "MB" in text:
                fraction = min(end, fraction + (end - start) * 0.02)
                self._emit(progress, "runtime", f"{label} · {text[:90]}", fraction)
        process.wait()
        return process.returncode, "\n".join(tail)

    def _install_payload(self) -> None:
        source = payload_dir()
        if not source.is_dir():
            raise RuntimeError_("内置的 Kandinsky 推理包缺失，请重新安装软件")
        target = self.site_packages / "kandinsky_image_sr"
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(source / "kandinsky_image_sr", target)
        runner_src = source / "ai_runner.py"
        if runner_src.is_file():
            shutil.copy2(runner_src, self.root / "ai_runner.py")

    def _verify_imports(self) -> None:
        code, output = self._run_python_capture(
            ["-c", "import torch, diffusers, kandinsky_image_sr, comfy_kitchen; print(torch.__version__, diffusers.__version__)"],
            timeout=600,
        )
        if code != 0:
            raise RuntimeError_("运行时自检失败：\n" + output[-600:])

    def _run_python(self, args: list[str], timeout: float = 120) -> int:
        try:
            return subprocess.run(
                [str(self.python), *args],
                timeout=timeout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).returncode
        except Exception:
            return 1

    def _run_python_capture(self, args: list[str], timeout: float = 120) -> tuple[int, str]:
        try:
            result = subprocess.run(
                [str(self.python), *args],
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return result.returncode, result.stdout or ""
        except subprocess.TimeoutExpired:
            return 1, "命令超时"
        except Exception as exc:  # noqa: BLE001
            return 1, str(exc)

    @staticmethod
    def _check_cancel(cancel: threading.Event) -> None:
        if cancel.is_set():
            raise RuntimeCancelled("AI 运行时安装已取消")
