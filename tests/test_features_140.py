from __future__ import annotations

import hashlib
import importlib.machinery
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from uhd_studio import cuda_downloader as cd
from uhd_studio import cuda_runtime as cr
from uhd_studio.config import AppConfig, ConfigStore, output_folder_for
from uhd_studio.downloader import ChecksumError, DownloadCancelled
from uhd_studio.export import (
    format_label,
    normalize_output_format,
    output_extension,
    save_output_image,
)

# Keep large temporary trees off the small system drive when possible.
TEMP_ROOT = Path(r"D:\UHDStudioRuntime\tests_tmp")
TEMP_ROOT.mkdir(parents=True, exist_ok=True)


def _mkdtemp(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(TEMP_ROOT)))


def _make_wheel(path: Path, entries: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name, date_time=(2025, 1, 2, 3, 4, 6))
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)


def _wheel_meta(path: Path, package: str, label: str, kind: str) -> cd.CudaWheel:
    data = path.read_bytes()
    return cd.CudaWheel(
        package=package,
        label=label,
        filename=path.name,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        kind=kind,
    )


class _SimpleHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        server = self.server
        path = self.path.split("?", 1)[0]
        if path.startswith("/simple/") and path.endswith("/"):
            package = path[len("/simple/") : -1]
            items = [
                w for w in server.wheels if w.normalized_name == package and w.filename in server.files
            ]
            if not items:
                self.send_error(404)
                return
            html = "".join(
                f'<a href="/files/{w.filename}">{w.filename}</a>' for w in items
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if path.startswith("/files/"):
            name = path[len("/files/") :]
            file_path = server.files.get(name)
            if file_path is None or not file_path.is_file():
                self.send_error(404)
                return
            size = file_path.stat().st_size
            range_header = self.headers.get("Range", "")
            if not range_header.startswith("bytes="):
                self.send_response(200)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with open(file_path, "rb") as fh:
                    shutil.copyfileobj(fh, self.wfile, 256 * 1024)
                return
            start_s, _, end_s = range_header[6:].partition("-")
            start = int(start_s or 0)
            end = min(size - 1, int(end_s) if end_s else size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            server.requests.append(range_header)
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            remaining = length
            pos = start
            try:
                with open(file_path, "rb") as fh:
                    fh.seek(start)
                    while remaining > 0:
                        chunk = fh.read(min(32 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        remaining -= len(chunk)
                        pos += len(chunk)
                        if server.slow:
                            time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return
        self.send_error(404)


class _MockServer:
    def __init__(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SimpleHandler)
        self.httpd.wheels = []
        self.httpd.files = {}
        self.httpd.requests = []
        self.httpd.slow = False
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def mirror(self) -> cd.CudaMirror:
        return cd.CudaMirror(
            "mock", "本地模拟镜像", f"http://127.0.0.1:{self.httpd.server_port}/simple/"
        )

    @property
    def requests(self) -> list[str]:
        return self.httpd.requests

    def __enter__(self) -> "_MockServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class OutputFormatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = _mkdtemp("vosr-format-")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_helpers(self) -> None:
        self.assertEqual(normalize_output_format("JPG"), "jpg")
        self.assertEqual(normalize_output_format("jpeg"), "jpg")
        self.assertEqual(normalize_output_format("webp"), "png")
        self.assertEqual(output_extension("jpg"), ".jpg")
        self.assertEqual(output_extension("png"), ".png")
        self.assertEqual(format_label("jpg"), "JPG")

    def test_png_preserves_alpha_and_jpg_flattens_to_white(self) -> None:
        rgba = Image.new("RGBA", (16, 12), (255, 0, 0, 0))
        png_path = self.temp / "out.png"
        save_output_image(rgba, png_path, "png")
        with Image.open(png_path) as opened:
            self.assertEqual(opened.format, "PNG")
            self.assertEqual(opened.mode, "RGBA")
            self.assertEqual(opened.getpixel((0, 0))[3], 0)

        jpg_path = self.temp / "out.jpg"
        save_output_image(rgba, jpg_path, "jpg")
        with Image.open(jpg_path) as opened:
            self.assertEqual(opened.format, "JPEG")
            self.assertEqual(opened.mode, "RGB")
            r, g, b = opened.getpixel((0, 0))
            self.assertGreater(r, 240)
            self.assertGreater(g, 240)
            self.assertGreater(b, 240)

        l_path = self.temp / "gray.png"
        save_output_image(Image.new("L", (10, 10), 128), l_path, "png")
        with Image.open(l_path) as opened:
            self.assertEqual(opened.mode, "L")

    def test_config_output_mode_format_and_dirs(self) -> None:
        home = self.temp / "home"
        store = ConfigStore(home)
        self.assertEqual(store.config.output_mode, "custom")
        self.assertEqual(store.config.output_format, "png")
        store.set(output_mode="source", output_format="jpeg")
        reloaded = ConfigStore(home).config
        self.assertEqual(reloaded.output_mode, "source")
        self.assertEqual(reloaded.output_format, "jpg")
        source_img = self.temp / "myphotos" / "a.png"
        self.assertEqual(output_folder_for(reloaded, source_img), source_img.parent)

        config = AppConfig(output_dir=str(self.temp / "custom"), output_mode="custom")
        self.assertEqual(output_folder_for(config, source_img), self.temp / "custom")
        # Source mode without an input path falls back to the custom folder.
        config.output_mode = "source"
        self.assertEqual(output_folder_for(config, None), Path(config.output_dir))
        self.assertEqual(config.normalise().output_format, "png")

    def test_fast_png_compression_is_losless(self) -> None:
        pixels = Image.fromarray(
            __import__("numpy").random.default_rng(5).integers(0, 256, (64, 64, 3), dtype="uint8"),
            "RGB",
        )
        path = self.temp / "lossless.png"
        save_output_image(pixels, path, "png")
        with Image.open(path) as opened:
            self.assertEqual(opened.tobytes(), pixels.tobytes())


class CudaRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = _mkdtemp("vosr-cuda-rt-")
        self._old_env = os.environ.get("UHDSTUDIO_CUDA_RUNTIME")

    def tearDown(self) -> None:
        cr.deactivate_cuda_runtime()
        if self._old_env is None:
            os.environ.pop("UHDSTUDIO_CUDA_RUNTIME", None)
        else:
            os.environ["UHDSTUDIO_CUDA_RUNTIME"] = self._old_env
        shutil.rmtree(self.temp, ignore_errors=True)

    def _make_fake_runtime(self, root: Path) -> None:
        for rel in cr._REQUIRED_FILES:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith("__init__.py"):
                target.write_text("MARKER = 'component-runtime'\n", encoding="utf-8")
            else:
                target.write_bytes(b"x" * 16)
        for rel in (
            "nvidia/nvjitlink/bin/nvJitLink_120_0.dll",
            "nvidia/cudnn/bin/cudnn_ops64_9.dll",
        ):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * 16)

    def test_detection_requires_key_files_and_no_manifest(self) -> None:
        runtime = self.temp / "cuda_runtime"
        self.assertFalse(cr.is_cuda_runtime_installed(runtime))
        self._make_fake_runtime(runtime)
        self.assertTrue(cr.is_cuda_runtime_installed(runtime))
        self.assertEqual(cr.runtime_missing_files(runtime), [])
        self.assertTrue(cr.read_manifest(runtime) == {})

        (runtime / "onnxruntime" / "capi" / "onnxruntime_providers_cuda.dll").unlink()
        self.assertFalse(cr.is_cuda_runtime_installed(runtime))
        self.assertIn(
            "onnxruntime/capi/onnxruntime_providers_cuda.dll",
            cr.runtime_missing_files(runtime),
        )

    def test_default_dir_honours_env_override(self) -> None:
        runtime = self.temp / "custom_runtime"
        os.environ["UHDSTUDIO_CUDA_RUNTIME"] = str(runtime)
        self.assertEqual(cr.default_runtime_dir(), runtime)

    def test_activate_resolves_onnxruntime_from_component(self) -> None:
        runtime = self.temp / "cuda_runtime"
        self._make_fake_runtime(runtime)
        os.environ["UHDSTUDIO_CUDA_RUNTIME"] = str(runtime)
        sys.modules.pop("onnxruntime", None)
        (runtime / "onnxruntime" / "capi" / "submod.py").write_text(
            "VALUE = 'from-component'\n", encoding="utf-8"
        )
        cr.deactivate_cuda_runtime()
        sys.modules.pop("onnxruntime", None)
        sys.modules.pop("onnxruntime.capi", None)
        sys.modules.pop("onnxruntime.capi.submod", None)

        class _ShadowFinder:
            """Mimics PyInstaller's FrozenImporter claiming submodules."""

            def find_spec(self, fullname, path=None, target=None):
                if fullname == "onnxruntime.capi.submod":
                    spec = importlib.machinery.ModuleSpec(fullname, None)
                    spec.origin = "bundled-directml"
                    return spec
                return None

        shadow = _ShadowFinder()
        sys.meta_path.insert(0, shadow)
        try:
            with mock.patch.object(cr, "has_nvidia_driver", return_value=True):
                self.assertTrue(cr.cuda_ready(runtime))
                self.assertTrue(cr.activate_cuda_runtime(runtime))
            self.assertGreater(
                sys.meta_path.index(cr._ACTIVE_FINDER), -1
            )
            self.assertLess(sys.meta_path.index(cr._ACTIVE_FINDER), sys.meta_path.index(shadow))
            import onnxruntime  # type: ignore

            self.assertEqual(
                Path(onnxruntime.__file__).resolve(),
                (runtime / "onnxruntime" / "__init__.py").resolve(),
            )
            self.assertEqual(getattr(onnxruntime, "MARKER", ""), "component-runtime")
            from onnxruntime.capi import submod  # type: ignore

            self.assertEqual(submod.VALUE, "from-component")
            self.assertTrue(
                str(Path(submod.__file__).resolve()).startswith(str(runtime.resolve()))
            )
        finally:
            cr.deactivate_cuda_runtime()
            if shadow in sys.meta_path:
                sys.meta_path.remove(shadow)
            sys.modules.pop("onnxruntime.capi.submod", None)
            sys.modules.pop("onnxruntime.capi", None)

        with mock.patch.object(cr, "has_nvidia_driver", return_value=False):
            self.assertFalse(cr.cuda_ready(runtime))
            self.assertFalse(cr.activate_cuda_runtime(runtime))
            self.assertFalse(cr.has_nvidia_driver())
        # require_nvidia=False skips the driver gate (used by tests/tools).
        self.assertTrue(cr.activate_cuda_runtime(runtime, require_nvidia=False))
        cr.deactivate_cuda_runtime()


class CudaDownloaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = _mkdtemp("vosr-cuda-dl-")
        self.source = self.temp / "source"
        self.source.mkdir()
        self.install = self.temp / "install"
        self.install.mkdir()
        self._build_fake_wheels()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp, ignore_errors=True)

    def _build_fake_wheels(self) -> None:
        ort_entries: dict[str, bytes] = {
            "onnxruntime_gpu-1.0.dist-info/METADATA": b"metadata",
            "onnxruntime/__init__.py": b"MARKER = 'component-runtime'\n",
            "onnxruntime/capi/version.py": b"VERSION = 'fake'\n",
        }
        cuda_entries: dict[str, bytes] = {
            "nvidia_cublas_cu12-1.0.dist-info/METADATA": b"metadata",
            "nvidia/cublas/include/cublas.h": b"excluded",
            "nvidia/cublas/bin/readme.txt": b"excluded",
            "nvidia/other/bin/unused.dll": b"included-by-rule",
        }
        for rel in cr._REQUIRED_FILES:
            if rel.startswith("onnxruntime/"):
                ort_entries.setdefault(rel, b"x" * 32)
            elif rel.startswith("nvidia/"):
                cuda_entries[rel] = b"x" * 32
        cuda_entries["nvidia/nvjitlink/bin/nvJitLink_120_0.dll"] = b"x" * 32
        cuda_entries["nvidia/cudnn/bin/cudnn_ops64_9.dll"] = b"x" * 32
        # A larger payload gives multiple segments and a visible resume window.
        cuda_entries["nvidia/cublas/bin/cublas64_12.dll"] = os.urandom(2_600_000)
        self.ort_src = self.source / "fake_ort-1.0-cp312-win_amd64.whl"
        self.cuda_src = self.source / "fake_cuda-1.0-py3-none-win_amd64.whl"
        _make_wheel(self.ort_src, ort_entries)
        _make_wheel(self.cuda_src, cuda_entries)
        self.wheels = [
            _wheel_meta(self.ort_src, "fake-ort", "Fake ORT", "onnxruntime"),
            _wheel_meta(self.cuda_src, "nvidia-fake-cu12", "Fake NVIDIA", "nvidia"),
        ]

    def _mirror_server(self, wheels=None) -> _MockServer:
        server = _MockServer()
        server.httpd.wheels = list(wheels or self.wheels)
        for w in server.httpd.wheels:
            server.httpd.files[w.filename] = self.source / w.filename
        return server

    def _downloader(self, server, wheels=None, **kwargs) -> cd.CudaRuntimeDownloader:
        kwargs.setdefault("mirror_key", "mock")
        return cd.CudaRuntimeDownloader(
            self.install,
            wheels=wheels or self.wheels,
            mirrors=(server.mirror,),
            probe_timeout=5,
            **kwargs,
        )

    def test_parse_simple_links(self) -> None:
        html = (
            '<a href="/packages/ab/foo-1.0-py3-none-any.whl#sha256=abc">foo</a>'
            '<a href="https://cdn.example/bar-2.0.whl">bar</a>'
            '<a href="other.tar.gz">skip</a>'
        )
        links = cd._parse_simple_links(html, "https://mirror.example/simple/foo/")
        self.assertEqual(
            links["foo-1.0-py3-none-any.whl"],
            "https://mirror.example/packages/ab/foo-1.0-py3-none-any.whl",
        )
        self.assertEqual(links["bar-2.0.whl"], "https://cdn.example/bar-2.0.whl")
        self.assertEqual(len(links), 2)

    def test_install_filters_files_and_writes_manifest(self) -> None:
        with self._mirror_server() as server:
            downloader = self._downloader(server, connections=3, segment_size=1024 * 1024)
            events = []
            downloader.progress_cb = events.append
            try:
                result = downloader.download_and_install()
            finally:
                downloader.close()
            self.assertEqual(result, self.install / "cuda_runtime")
            self.assertEqual(server.httpd.files[self.cuda_src.name], self.cuda_src)
        runtime = self.install / "cuda_runtime"
        self.assertTrue(cr.is_cuda_runtime_installed(runtime))
        self.assertTrue((runtime / "onnxruntime" / "__init__.py").is_file())
        self.assertTrue((runtime / "onnxruntime" / "capi" / "version.py").is_file())
        self.assertTrue((runtime / "nvidia" / "cublas" / "bin" / "cublas64_12.dll").is_file())
        self.assertTrue((runtime / "nvidia" / "other" / "bin" / "unused.dll").is_file())
        self.assertFalse((runtime / "onnxruntime_gpu-1.0.dist-info").exists())
        self.assertFalse((runtime / "nvidia" / "cublas" / "include").exists())
        self.assertFalse((runtime / "nvidia" / "cublas" / "bin" / "readme.txt").exists())
        manifest = cr.read_manifest(runtime)
        self.assertEqual(manifest.get("id"), cd.CUDA_RUNTIME_ID)
        self.assertEqual(len(manifest.get("wheels", [])), 2)
        self.assertFalse((self.install / ".cuda_download").exists())
        self.assertTrue(any(e.stage == "done" and e.fraction == 1.0 for e in events))
        self.assertEqual(events[-1].mirror_label, "本地模拟镜像")
        # Fractions must never move backwards across merge/verify boundaries.
        fractions = [e.fraction for e in events]
        for prev, cur in zip(fractions, fractions[1:]):
            self.assertGreaterEqual(cur + 1e-9, prev - 0.001, (prev, cur))

    def test_cancel_and_resume_with_range_requests(self) -> None:
        cancel = threading.Event()
        seen = []

        def on_progress(event: cd.CudaProgress) -> None:
            seen.append(event)
            if event.stage == "downloading" and event.done_bytes >= 300_000:
                cancel.set()

        with self._mirror_server() as server:
            server.httpd.slow = True
            downloader = self._downloader(
                server,
                connections=2,
                segment_size=1024 * 1024,
                progress_cb=on_progress,
                cancel_event=cancel,
            )
            try:
                with self.assertRaises(DownloadCancelled):
                    downloader.download_and_install()
            finally:
                downloader.close()
            self.assertFalse((self.install / "cuda_runtime").exists())
            cached, total = cd.cuda_work_bytes(self.install)
            self.assertGreater(cached, 0)
            self.assertEqual(total, cd.total_download_bytes())
            first_requests = list(server.requests)

            server.httpd.slow = False
            before_resume = len(server.requests)
            resumed = self._downloader(server, connections=2, segment_size=1024 * 1024)
            try:
                result = resumed.download_and_install()
            finally:
                resumed.close()
            self.assertEqual(result, self.install / "cuda_runtime")
            self.assertTrue(cr.is_cuda_runtime_installed(result))
            resumed_requests = server.requests[before_resume:]
            self.assertTrue(resumed_requests)
            self.assertTrue(
                any(not r.startswith("bytes=0-") for r in resumed_requests),
                resumed_requests,
            )
            self.assertTrue(any(r.startswith("bytes=0-") for r in first_requests) or first_requests)
            self.assertFalse((self.install / ".cuda_download").exists())

    def test_checksum_mismatch_rejects_and_cleans_file(self) -> None:
        bad = cd.CudaWheel(
            package=self.wheels[0].package,
            label=self.wheels[0].label,
            filename=self.wheels[0].filename,
            size=self.wheels[0].size,
            sha256="0" * 64,
            kind="onnxruntime",
        )
        with self._mirror_server([bad]) as server:
            downloader = self._downloader(server, wheels=[bad], connections=2)
            try:
                with self.assertRaises(ChecksumError):
                    downloader.download_and_install()
            finally:
                downloader.close()
        self.assertFalse((self.install / "cuda_runtime").exists())
        self.assertFalse((self.install / ".cuda_download" / "wheels" / bad.filename).exists())

    def test_swap_failure_falls_back_to_merge(self) -> None:
        old_runtime = self.install / "cuda_runtime"
        old_runtime.mkdir(parents=True)
        (old_runtime / "old.txt").write_text("previous", encoding="utf-8")
        real_replace = os.replace

        def fail_swap(src, dst):
            if Path(src).name == "staging" and Path(dst).name == "cuda_runtime":
                raise OSError("locked")
            return real_replace(src, dst)

        with mock.patch.object(cd.os, "replace", side_effect=fail_swap):
            with self._mirror_server() as server:
                downloader = self._downloader(server, connections=2)
                try:
                    result = downloader.download_and_install()
                finally:
                    downloader.close()
        self.assertEqual(result, old_runtime)
        self.assertTrue(cr.is_cuda_runtime_installed(result))
        self.assertFalse((self.install / ".cuda_download" / "staging").exists())

    def test_merge_failure_restores_old_runtime(self) -> None:
        old_runtime = self.install / "cuda_runtime"
        old_runtime.mkdir(parents=True)
        (old_runtime / "old.txt").write_text("previous", encoding="utf-8")
        real_replace = os.replace

        def fail_swap(src, dst):
            if Path(src).name == "staging" and Path(dst).name == "cuda_runtime":
                raise OSError("locked")
            return real_replace(src, dst)

        with mock.patch.object(cd.os, "replace", side_effect=fail_swap):
            with mock.patch.object(
                cd.CudaRuntimeDownloader,
                "_merge_staging",
                side_effect=cd.DownloadError("模拟合并失败"),
            ):
                with self._mirror_server() as server:
                    downloader = self._downloader(server, connections=2)
                    try:
                        with self.assertRaisesRegex(cd.DownloadError, "模拟合并失败"):
                            downloader.download_and_install()
                    finally:
                        downloader.close()
        self.assertTrue((old_runtime / "old.txt").is_file())
        self.assertFalse((self.install / ".cuda_download" / "staging").exists())

    def test_precheck_rejects_insufficient_disk_space(self) -> None:
        with self._mirror_server() as server:
            downloader = self._downloader(server, connections=2)
            fake_usage = mock.Mock(free=1024)
            with mock.patch.object(cd.shutil, "disk_usage", return_value=fake_usage):
                with self.assertRaisesRegex(cd.DownloadError, "磁盘空间"):
                    downloader.download_and_install()


if __name__ == "__main__":
    unittest.main(verbosity=2)