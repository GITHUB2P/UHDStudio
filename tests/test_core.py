from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image

from vosr2_studio import downloader as dl
from vosr2_studio.inference import (
    SUPPORTED_SCALES,
    VOSR2Engine,
    feather_weight,
    output_dimensions,
    reflect_pad_to_min,
    tile_positions,
)
from vosr2_studio.registry import MODELS, Mirror, ModelFile, ModelSpec, human_bytes, human_eta, human_speed
from vosr2_studio.task_store import TaskStore, new_task_dict


class TileMathTests(unittest.TestCase):
    def test_tile_positions_cover_every_pixel(self) -> None:
        self.assertEqual(tile_positions(512), [0])
        self.assertEqual(tile_positions(513), [0, 1])
        self.assertEqual(tile_positions(512 + 448), [0, 448])
        self.assertEqual(tile_positions(1024), [0, 448, 512])
        for length in (513, 700, 1024, 2048, 2049, 5000):
            positions = tile_positions(length)
            self.assertEqual(positions[0], 0)
            self.assertEqual(positions[-1], length - 512)
            covered = np.zeros(length, dtype=np.int16)
            for start in positions:
                covered[start : start + 512] += 1
            self.assertTrue((covered > 0).all(), length)

    def test_feather_is_symmetric_and_bounded(self) -> None:
        w = feather_weight()
        self.assertEqual(w.shape, (512, 512))
        self.assertAlmostEqual(float(w[0, 0]), 1 / 4096, places=8)
        self.assertEqual(float(w[63, 63]), 1.0)
        self.assertEqual(float(w[448, 448]), 1.0)
        self.assertEqual(float(w[511, 511]), 1 / 4096)
        np.testing.assert_allclose(w, w[::-1, ::-1], atol=1e-7)
        # Each overlap side tapers to the same small edge weight. Normalising
        # by wsum therefore hands over smoothly from the old tile to the new.
        self.assertAlmostEqual(float(w[448:, 448:][0, 0]), 1.0, places=7)
        self.assertAlmostEqual(float(w[:64, :64][0, 0]), 1 / 4096, places=7)
        self.assertGreater(float(w.min()), 0)

    def test_tiny_images_are_reflected_to_a_full_tile(self) -> None:
        tiny = np.arange(3 * 9 * 17, dtype=np.float32).reshape(3, 9, 17)
        padded = reflect_pad_to_min(tiny, 512)
        self.assertEqual(padded.shape, (3, 512, 512))
        np.testing.assert_array_equal(padded[:, :9, :17], tiny)

    def test_output_dimensions(self) -> None:
        self.assertEqual(output_dimensions(123, 77, 4), (492, 308))
        for unsupported in (2, 3, 6, 8):
            with self.assertRaises(ValueError):
                output_dimensions(10, 10, unsupported)
        self.assertEqual(SUPPORTED_SCALES, (4,))


class _FakeSession:
    def __init__(self, name: str) -> None:
        self.name = name

    def run(self, _outputs, feeds):
        if self.name == "image_encoder":
            return [np.zeros((1, 16), dtype=np.float32)]
        if self.name == "vae_encoder":
            return [np.zeros((1, 4, 8, 8), dtype=np.float32)]
        if self.name == "transformer":
            self.assert_inputs = set(feeds)
            return [np.zeros((1, 4, 8, 8), dtype=np.float32)]
        if self.name == "vae_decoder":
            # A neutral mid-grey restoration lets the colour fix fall back to
            # the bicubic source. This exercises the full tensor plumbing and
            # blending logic without needing the multi-gigabyte weights.
            return [np.zeros((1, 3, 512, 512), dtype=np.float32)]
        raise AssertionError(self.name)


class PipelinePlumbingTests(unittest.TestCase):
    def _engine(self) -> VOSR2Engine:
        def fake_load(engine: VOSR2Engine) -> None:
            engine.sessions = {
                name: _FakeSession(name)
                for name in ("vae_encoder", "vae_decoder", "image_encoder", "transformer")
            }
            engine._ort = None
            engine._loaded = True
            engine.actual_providers = ["CPUExecutionProvider"]

        with mock.patch.object(VOSR2Engine, "_load", fake_load):
            return VOSR2Engine("/unused/model", "int4", provider="cpu")

    def test_native_4x_output_dimensions(self) -> None:
        rng = np.random.default_rng(11)
        array = rng.integers(0, 256, size=(36, 48, 3), dtype=np.uint8)
        image = Image.fromarray(array, "RGB")
        engine = self._engine()
        for scale in (4,):
            events = []
            engine.on_event = events.append
            result, metadata = engine.upscale(image, scale, seed=42)
            self.assertEqual(result.size, (48 * scale, 36 * scale))
            self.assertEqual(result.mode, "RGB")
            self.assertEqual(metadata["scale"], scale)
            self.assertEqual(metadata["tiles"], 1)
            self.assertFalse(metadata["uses_lanczos_for_scale"])
            self.assertEqual(metadata["width"], 48 * scale)
            self.assertEqual(metadata["height"], 36 * scale)
            self.assertTrue(any(e.get("type") == "progress" for e in events))
        with self.assertRaises(ValueError):
            engine.upscale(image, 2, seed=42)
        with self.assertRaises(ValueError):
            engine.upscale(image, 8, seed=42)
        engine.close()

    def test_seed_makes_output_reproducible(self) -> None:
        rng = np.random.default_rng(3)
        image = Image.fromarray(rng.integers(0, 256, (33, 27, 3), dtype=np.uint8), "RGB")
        engine = self._engine()
        first, _ = engine.upscale(image, 4, seed=123)
        second, _ = engine.upscale(image, 4, seed=123)
        self.assertEqual(first.tobytes(), second.tobytes())
        engine.close()

    def test_pipelined_scheduler_is_bit_exact_with_sequential(self) -> None:
        """The concurrent GPU/CPU tile path must not change the result."""
        rng = np.random.default_rng(7)
        # 132 px wide -> 4x is 528 px -> two 512px tiles after reflection pad.
        image = Image.fromarray(rng.integers(0, 256, (32, 132, 3), dtype=np.uint8), "RGB")
        outputs = {}
        for pipeline in (False, True):
            engine = self._engine()
            engine.pipeline_enabled = pipeline
            engine.session_providers = {
                "image_encoder": ["DmlExecutionProvider", "CPUExecutionProvider"],
                "vae_decoder": ["DmlExecutionProvider", "CPUExecutionProvider"],
                "vae_encoder": ["CPUExecutionProvider"],
                "transformer": ["CPUExecutionProvider"],
            }
            result, metadata = engine.upscale(image, 4, seed=99)
            self.assertEqual(metadata["tiles"], 2)
            self.assertEqual(metadata["pipeline_used"], pipeline)
            outputs[pipeline] = result.tobytes()
            engine.close()
        self.assertEqual(outputs[False], outputs[True])


class _RangeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        data: bytes = self.server.payload
        range_header = self.headers.get("Range", "")
        if not range_header.startswith("bytes="):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        start_s, _, end_s = range_header[6:].partition("-")
        start = int(start_s)
        end = min(len(data) - 1, int(end_s) if end_s else len(data) - 1)
        body = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            # Trickle a little so the cancellation test can reliably interrupt
            # a transfer after some real ranged pieces are on disk.
            for offset in range(0, len(body), 65536):
                self.wfile.write(body[offset : offset + 65536])
                self.wfile.flush()
                if self.server.slow:
                    time.sleep(0.012)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class DownloaderTests(unittest.TestCase):
    def test_cancel_resume_and_verify(self) -> None:
        payload = os.urandom(2_600_000)
        digest = hashlib.sha256(payload).hexdigest()
        server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        server.payload = payload
        server.slow = True
        server.requests = []
        original_get = _RangeHandler.do_GET

        def recording_get(handler) -> None:
            server.requests.append((handler.headers.get("Range", ""), time.monotonic()))
            original_get(handler)

        _RangeHandler.do_GET = recording_get
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        temp = Path(tempfile.mkdtemp(prefix="vosr2-dl-test-"))
        old_models = dl.MODELS
        old_mirrors = dl.DOWNLOAD_MIRRORS
        try:
            toy = ModelSpec(
                key="toy",
                name="Toy",
                badge="TEST",
                tagline="",
                description="",
                files=(
                    ModelFile(
                        component="vae_encoder",
                        label="测试分片",
                        size=len(payload),
                        sha256=digest,
                    ),
                ),
                vram_hint="",
                speed_hint="",
                quality_hint="",
                accent="#3BE3C0",
            )
            dl.MODELS = {**MODELS, "toy": toy}
            mirror = Mirror("local-test", "Local Test", f"http://127.0.0.1:{server.server_port}", "")
            dl.DOWNLOAD_MIRRORS = (mirror,)
            cancel = threading.Event()
            outcome = {}

            def first_progress(event: dl.DownloadProgress) -> None:
                if event.stage == "downloading" and event.done_bytes >= 100_000:
                    cancel.set()

            downloader = dl.ModelDownloader(
                temp,
                "toy",
                connections=3,
                segment_size=1024 * 1024,
                progress_cb=first_progress,
                cancel_event=cancel,
                probe_timeout=5,
            )
            try:
                downloader.download()
            except dl.DownloadCancelled as exc:
                outcome["cancelled"] = str(exc)
            except Exception as exc:  # pragma: no cover - surfaced below
                outcome["error"] = repr(exc)
            finally:
                downloader.close()
            self.assertIn("cancelled", outcome, outcome)
            final = temp / "toy" / "vae_encoder" / "model.onnx"
            self.assertFalse(final.exists())
            self.assertTrue((temp / "toy" / "vae_encoder" / ".download" / "state.json").exists())

            # A fresh downloader (new app session) must pick up the leftover
            # pieces, finish only the missing ranges, then verify and publish.
            server.slow = False
            before_resume = len(server.requests)
            seen = []
            resumed = dl.ModelDownloader(
                temp,
                "toy",
                connections=3,
                segment_size=1024 * 1024,
                progress_cb=seen.append,
                probe_timeout=5,
            )
            try:
                result = resumed.download()
            finally:
                resumed.close()
            self.assertEqual(result, temp / "toy")
            self.assertEqual(final.read_bytes(), payload)
            self.assertTrue((final.parent / ".verified.json").exists())
            self.assertFalse((final.parent / ".download").exists())
            self.assertTrue(any(e.stage == "done" and e.fraction == 1.0 for e in seen))
            # Resume must involve at least one non-zero range request.
            nonzero = [
                r for r, _t in server.requests[before_resume:]
                if r.startswith("bytes=") and not r.startswith("bytes=0-")
            ]
            self.assertTrue(nonzero, server.requests[before_resume:])
            self.assertTrue(all(r for r, _t in server.requests))
        finally:
            dl.MODELS = old_models
            dl.DOWNLOAD_MIRRORS = old_mirrors
            _RangeHandler.do_GET = original_get
            server.shutdown()
            server.server_close()
            shutil.rmtree(temp, ignore_errors=True)


class FormattingTests(unittest.TestCase):
    def test_human_helpers(self) -> None:
        self.assertEqual(human_bytes(0), "0 B")
        self.assertEqual(human_speed(0), "0 KB/s")
        self.assertIn("MB/s", human_speed(3 * 1024 * 1024))
        self.assertEqual(human_eta(None), "--:--")
        self.assertEqual(human_eta(5), "5 秒")
        self.assertEqual(human_eta(125), "2 分 05 秒")
        self.assertEqual(human_eta(3725), "1 小时 02 分")

    def test_registry_hashes_and_totals(self) -> None:
        spec = MODELS["int4"]
        self.assertEqual(spec.total_bytes, 1_462_017_035)
        self.assertEqual(len(spec.files), 4)
        self.assertTrue(all(len(f.sha256) == 64 for f in spec.files))
        self.assertEqual(MODELS["int8"].total_bytes, 1_959_076_039)
        self.assertEqual(MODELS["int8"].key, "int8")
        # The encoders/decoders are shared between both quantisation levels.
        self.assertEqual(
            {f.component: f.sha256 for f in MODELS["int4"].files if f.component != "transformer"},
            {f.component: f.sha256 for f in MODELS["int8"].files if f.component != "transformer"},
        )


class TaskStoreTests(unittest.TestCase):
    def test_queue_persists_and_recovers_interrupted_tasks(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="vosr2-queue-test-") as directory:
            store = TaskStore(directory)
            running = new_task_dict("run1", "C:/in/a.png", "a.png", 512, 512, 4, "int4", 42, "auto", show_in_workspace=True)
            running.update(status="running", progress=0.63, output_path="C:/out/a.png", stage_message="处理中")
            queued = new_task_dict("wait1", "C:/in/b.png", "b.png", 640, 480, 2, "int8", 7, "auto")
            done = new_task_dict("done1", "C:/in/c.png", "c.png", 100, 100, 4, "int4", 42, "auto")
            done.update(status="done", progress=1.0, output_path="C:/out/c.png", output_width=400, output_height=400)
            store.save([running, queued, done])
            self.assertTrue(store.path.is_file())
            loaded = TaskStore(directory).load()
            self.assertEqual([t["id"] for t in loaded], ["run1", "wait1", "done1"])
            recovered = loaded[0]
            self.assertEqual(recovered["status"], "queued")
            self.assertEqual(recovered["progress"], 0.0)
            self.assertEqual(recovered["output_path"], "")
            self.assertIn("中断", recovered["stage_message"])
            self.assertTrue(recovered["show_in_workspace"])
            self.assertEqual(loaded[1]["status"], "queued")
            # Legacy non-4x queued tasks are migrated to the only supported 4x.
            self.assertEqual(loaded[1]["scale"], 4)
            self.assertEqual(loaded[1]["precision"], "int8")
            self.assertEqual(loaded[2]["status"], "done")
            self.assertEqual(loaded[2]["output_width"], 400)
            # The JSON writer must not persist private runtime-only keys.
            running["_runtime_secret"] = object()
            store.save([running])
            self.assertNotIn("_runtime_secret", store.path.read_text(encoding="utf-8"))

    def test_missing_or_corrupt_queue_file_is_safe(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="vosr2-queue-test-") as directory:
            store = TaskStore(directory)
            self.assertEqual(store.load(), [])
            store.path.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(store.load(), [])

    def test_failed_int8_dml_tasks_are_migrated_to_cpu_queue(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="vosr2-queue-test-") as directory:
            store = TaskStore(directory)
            failed = new_task_dict("gpu1", "C:/in/d.png", "d.png", 640, 634, 4, "int8", 42, "auto")
            failed.update(
                status="failed",
                progress=0.42,
                error="推理进程意外退出（退出码 未知）。\nDmlExecutionProvider MLOperatorAuthorImpl",
                provider="auto",
                cpu_fallback_tried=False,
            )
            # A real input error must stay failed and not be retried in a loop.
            other = new_task_dict("bad1", "C:/in/e.png", "e.png", 100, 100, 4, "int8", 42, "auto")
            other.update(status="failed", error="无法读取图片：文件损坏", provider="auto")
            store.save([failed, other])
            loaded = TaskStore(directory).load()
            recovered = loaded[0]
            self.assertEqual(recovered["status"], "queued")
            self.assertEqual(recovered["provider"], "cpu")
            self.assertTrue(recovered["cpu_fallback_tried"])
            self.assertEqual(recovered["progress"], 0.0)
            self.assertEqual(recovered["error"], "")
            self.assertEqual(recovered["scale"], 4)
            self.assertEqual(loaded[1]["status"], "failed")
            self.assertIn("文件损坏", loaded[1]["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
