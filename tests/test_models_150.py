"""v1.5.0 tests: Real-ESRGAN / 4x-UltraSharp V2 model integration."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from vosr2_studio import downloader as dl
from vosr2_studio import inference as inf
from vosr2_studio.registry import (
    CLASSIC_MODEL_ORDER,
    MODEL_ORDER,
    MODELS,
    VOSR_MODEL_ORDER,
    Mirror,
    normalise_scale,
    output_tag_for,
    repo_download_path,
    scales_for,
    supports_scale,
)
from vosr2_studio.task_store import TaskStore, new_task_dict


class ClassicRegistryTests(unittest.TestCase):
    def test_model_order_and_metadata(self) -> None:
        self.assertEqual(
            MODEL_ORDER,
            ("int4", "int8", "realesrgan", "ultrasharp", "kandinsky", "kandinsky_int8"),
        )
        self.assertEqual(VOSR_MODEL_ORDER, ("int4", "int8"))
        self.assertEqual(CLASSIC_MODEL_ORDER, ("realesrgan", "ultrasharp"))
        for key in CLASSIC_MODEL_ORDER:
            spec = MODELS[key]
            self.assertEqual(spec.family, "classic")
            self.assertEqual(len(spec.files), 1)
            self.assertTrue(spec.files[0].source_path)
            self.assertTrue(spec.repo_id)
            self.assertTrue(spec.repo_revision)
            self.assertTrue(spec.license_note)
            self.assertTrue(spec.output_tag)

        reale = MODELS["realesrgan"]
        self.assertEqual(reale.files[0].size, 67_051_650)
        self.assertEqual(
            reale.files[0].sha256,
            "4851ec156207d271f5328605d0582eeb851e656227da8aca093ced9e60789291",
        )
        self.assertIn("BSD-3-Clause", reale.license_note)
        ultra = MODELS["ultrasharp"]
        self.assertEqual(ultra.files[0].size, 51_800_517)
        self.assertEqual(
            ultra.files[0].sha256,
            "6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5",
        )
        self.assertIn("CC BY-NC-SA 4.0", ultra.license_note)

    def test_download_paths_and_output_tags(self) -> None:
        mirror = Mirror("test", "Test", "https://mirror.test", "")
        reale = MODELS["realesrgan"]
        self.assertEqual(repo_download_path(reale, reale.files[0]), "model.onnx")
        self.assertEqual(
            dl.ModelDownloader._source_url(
                dl.ModelDownloader(Path("D:/unused"), "realesrgan"), mirror, reale.files[0]
            ),
            "https://mirror.test/skillsafe-ai/realesrgan-x4plus/resolve/"
            "107475e49b7d46412cc966481efccc3500955801/model.onnx",
        )
        ultra = MODELS["ultrasharp"]
        self.assertEqual(
            dl.ModelDownloader._source_url(
                dl.ModelDownloader(Path("D:/unused"), "ultrasharp"), mirror, ultra.files[0]
            ),
            "https://mirror.test/Kim2091/UltraSharpV2/resolve/"
            "2d1db39ff692c111da92112d49f833e4ad7035ae/"
            "4x-UltraSharpV2_fp32_op17.onnx",
        )
        int4 = MODELS["int4"]
        self.assertEqual(
            repo_download_path(int4, int4.files[0]),
            "int4/vae_encoder/model.onnx",
        )
        self.assertEqual(output_tag_for("int4"), "VOSR2")
        self.assertEqual(output_tag_for("int8"), "VOSR2")
        self.assertEqual(output_tag_for("realesrgan"), "RealESRGAN")
        self.assertEqual(output_tag_for("ultrasharp"), "UltraSharpV2")
        self.assertEqual(output_tag_for("unknown"), "VOSR2")

    def test_per_model_scale_levels(self) -> None:
        self.assertEqual(scales_for("int4"), (4,))
        self.assertEqual(scales_for("int8"), (4,))
        self.assertEqual(scales_for("realesrgan"), (2, 4))
        self.assertEqual(scales_for("ultrasharp"), (2, 3, 4))
        self.assertEqual(len(scales_for("int4")), 1)
        self.assertEqual(len(scales_for("realesrgan")), 2)
        self.assertEqual(len(scales_for("ultrasharp")), 3)
        self.assertTrue(supports_scale("realesrgan", 2))
        self.assertFalse(supports_scale("realesrgan", 3))
        self.assertTrue(supports_scale("ultrasharp", 3))
        self.assertFalse(supports_scale("ultrasharp", 8))
        self.assertFalse(supports_scale("int4", 2))
        self.assertEqual(normalise_scale("realesrgan", 2), 2)
        self.assertEqual(normalise_scale("realesrgan", 3), 4)
        self.assertEqual(normalise_scale("ultrasharp", 3), 3)
        self.assertEqual(normalise_scale("int4", 2), 4)
        self.assertEqual(normalise_scale("int4", "bad"), 4)


class ClassicInstalledTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="vosr2-models150-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_installed_layout_marker_and_missing_bytes(self) -> None:
        for key in CLASSIC_MODEL_ORDER:
            spec = MODELS[key]
            model_file = spec.files[0]
            component = self.temp / key / "model"
            component.mkdir(parents=True)
            final = component / "model.onnx"
            with open(final, "wb") as handle:
                handle.truncate(model_file.size)
            marker = component / ".verified.json"
            marker.write_text(
                json.dumps({"sha256": model_file.sha256, "size": model_file.size}),
                encoding="utf-8",
            )
            self.assertTrue(dl.model_installed(self.temp, key))
            self.assertEqual(dl.existing_bytes(self.temp, key), spec.total_bytes)
            downloader = dl.ModelDownloader(self.temp, key)
            self.assertEqual(downloader.missing_bytes(), 0)
            self.assertEqual(downloader.file_path("model"), component / "model.onnx")
            # Corrupted verification marker must invalidate the install.
            marker.write_text(json.dumps({"sha256": "0" * 64, "size": model_file.size}), encoding="utf-8")
            self.assertFalse(dl.model_installed(self.temp, key))

    def test_task_store_accepts_classic_precision(self) -> None:
        store = TaskStore(self.temp)
        task = new_task_dict(
            "task-1",
            self.temp / "input.png",
            "input.png",
            64,
            64,
            4,
            "realesrgan",
            42,
            "auto",
        )
        bad = dict(task, id="task-2", precision="not-a-model")
        reale_2x = new_task_dict(
            "task-3", self.temp / "b.png", "b.png", 64, 64, 2, "realesrgan", 42, "auto"
        )
        ultra_3x = new_task_dict(
            "task-4", self.temp / "c.png", "c.png", 64, 64, 3, "ultrasharp", 42, "auto"
        )
        reale_bad = new_task_dict(
            "task-5", self.temp / "d.png", "d.png", 64, 64, 3, "realesrgan", 42, "auto"
        )
        int4_bad = new_task_dict(
            "task-6", self.temp / "e.png", "e.png", 64, 64, 2, "int4", 42, "auto"
        )
        store.path.write_text(
            json.dumps([task, bad, reale_2x, ultra_3x, reale_bad, int4_bad]), encoding="utf-8"
        )
        loaded = {t["id"]: t for t in store.load()}
        self.assertEqual(loaded["task-1"]["precision"], "realesrgan")
        self.assertEqual(loaded["task-1"]["scale"], 4)
        self.assertEqual(loaded["task-2"]["precision"], "int4")
        self.assertEqual(loaded["task-2"]["scale"], 4)
        # Real per-model scales survive persistence; unsupported ones fall back to 4x.
        self.assertEqual(loaded["task-3"]["precision"], "realesrgan")
        self.assertEqual(loaded["task-3"]["scale"], 2)
        self.assertEqual(loaded["task-4"]["precision"], "ultrasharp")
        self.assertEqual(loaded["task-4"]["scale"], 3)
        self.assertEqual(loaded["task-5"]["scale"], 4)
        self.assertEqual(loaded["task-6"]["scale"], 4)

        # Legacy queue files (scale 2 with VOSR2) migrate to 4x on load.
        legacy = {"id": "old", "input_path": str(self.temp / "old.png"), "precision": "int8", "scale": 2}
        store.path.write_text(json.dumps([legacy]), encoding="utf-8")
        self.assertEqual(store.load()[0]["scale"], 4)


class ScaleConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="vosr2-scale160-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_config_remembers_scale_per_model_and_validates(self) -> None:
        from vosr2_studio.config import ConfigStore

        home = self.temp / "home"
        home.mkdir()
        (home / "config.json").write_text(
            json.dumps(
                {
                    "precision": "realesrgan",
                    "default_scale": 4,
                    "scale_by_model": {
                        "realesrgan": 2,
                        "ultrasharp": 3,
                        "int4": 2,
                        "unknown": 3,
                    },
                }
            ),
            encoding="utf-8",
        )
        store = ConfigStore(home)
        self.assertEqual(store.config.precision, "realesrgan")
        self.assertEqual(store.config.default_scale, 2)
        self.assertEqual(
            store.config.scale_by_model,
            {"int4": 4, "realesrgan": 2, "ultrasharp": 3},
        )
        store.save()
        reloaded = ConfigStore(home)
        self.assertEqual(reloaded.config.default_scale, 2)
        self.assertEqual(reloaded.config.scale_by_model["ultrasharp"], 3)

        store.set(precision="ultrasharp")
        self.assertEqual(store.config.default_scale, 3)
        store.set(precision="int4")
        self.assertEqual(store.config.default_scale, 4)
        store.set(precision="realesrgan")
        self.assertEqual(store.config.default_scale, 2)


class _Nearest4xSession:
    """Fake single-graph ONNX session: exact nearest-neighbour 4x upscale."""

    def __init__(self) -> None:
        self.calls = []

    def run(self, output_names, feed):  # noqa: ANN001
        x = feed["input"]
        self.calls.append(tuple(int(v) for v in x.shape))
        y = np.repeat(np.repeat(x[0], 4, axis=1), 4, axis=2)
        return [y[None, ...]]


def _fake_classic_engine(precision: str, tile: int = 128, overlap: int = 16) -> inf.SingleGraphUpscaleEngine:
    engine = object.__new__(inf.SingleGraphUpscaleEngine)
    engine.model_dir = Path("unused")
    engine.precision = precision
    engine.spec = MODELS[precision]
    engine.on_event = None
    engine.requested_provider = "cpu"
    engine.plan_cache = None
    engine.pipeline_enabled = False
    engine.pipeline_used = False
    engine.cpu_threads = 1
    engine.tile_size = tile
    engine.overlap = overlap
    engine._ort = None
    engine._loaded = True
    engine.session = _Nearest4xSession()
    engine.session_providers = ["CPUExecutionProvider"]
    engine._input_name = "input"
    engine._weight_cache = {}
    return engine


class SingleGraphEngineTests(unittest.TestCase):
    def test_tile_helpers_and_feather(self) -> None:
        self.assertEqual(inf.tile_positions_for(64, 128, 16), [0])
        self.assertEqual(inf.tile_positions_for(128, 128, 16), [0])
        positions = inf.tile_positions_for(300, 128, 16)
        self.assertEqual(positions, [0, 86, 172])
        self.assertTrue(all(128 - (b - a) >= 16 for a, b in zip(positions, positions[1:])))
        self.assertGreater(positions[-1] - positions[-2], 16)
        # Evenly spread windows also cover long dimensions with minimal waste.
        long_positions = inf.tile_positions_for(1025, 256, 16)
        self.assertEqual(len(long_positions), 5)
        self.assertEqual(long_positions[-1], 1025 - 256)
        self.assertTrue(all(256 - (b - a) >= 16 for a, b in zip(long_positions, long_positions[1:])))
        weights = inf.feather_weight_2d(64, 96, 24)
        self.assertEqual(weights.shape, (64, 96))
        self.assertGreater(float(weights.min()), 0.0)
        self.assertLessEqual(float(weights.max()), 1.0)
        np.testing.assert_allclose(weights, weights[::-1, :], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(weights, weights[:, ::-1], rtol=1e-6, atol=1e-6)

    def test_multitile_non_square_matches_expected_upscale(self) -> None:
        rng = np.random.default_rng(150)
        source = rng.integers(0, 256, size=(230, 310, 3), dtype=np.uint8)
        image = Image.fromarray(source, "RGB")
        engine = _fake_classic_engine("realesrgan", tile=128, overlap=16)
        result, metadata = engine.upscale(image, 4, seed=42)
        self.assertEqual(result.size, (310 * 4, 230 * 4))
        expected = np.repeat(np.repeat(source, 4, axis=0), 4, axis=1)
        actual = np.asarray(result)
        self.assertEqual(actual.shape, expected.shape)
        # Every output pixel must come from the matching source pixel; tiny
        # float rounding differences (<= 1 LSB) are acceptable.
        self.assertLessEqual(int(np.abs(actual.astype(np.int16) - expected.astype(np.int16)).max()), 1)
        self.assertEqual(metadata["width"], 1240)
        self.assertEqual(metadata["height"], 920)
        self.assertEqual(metadata["tiles"], 6)
        self.assertEqual(metadata["tile_size"], 128)
        self.assertEqual(metadata["overlap"], 16)
        self.assertEqual(metadata["precision"], "realesrgan")
        self.assertEqual(metadata["model"], "Real-ESRGAN")
        self.assertEqual(metadata["source"], "skillsafe-ai/realesrgan-x4plus")
        self.assertFalse(metadata["pipeline_used"])
        self.assertEqual(len(engine.session.calls), 6)
        self.assertTrue(all(shape == (1, 3, 128, 128) for shape in engine.session.calls))

    def test_small_image_single_tile_and_odd_dimensions(self) -> None:
        rng = np.random.default_rng(7)
        source = rng.integers(0, 256, size=(45, 67, 3), dtype=np.uint8)
        engine = _fake_classic_engine("ultrasharp", tile=128, overlap=16)
        result, metadata = engine.upscale(Image.fromarray(source, "RGB"), 4)
        self.assertEqual(result.size, (268, 180))
        self.assertEqual(metadata["tiles"], 1)
        self.assertEqual(engine.session.calls, [(1, 3, 45, 67)])
        expected = np.repeat(np.repeat(source, 4, axis=0), 4, axis=1)
        actual = np.asarray(result)
        self.assertLessEqual(int(np.abs(actual.astype(np.int16) - expected.astype(np.int16)).max()), 1)

    def test_supported_outscale_to_each_model_level(self) -> None:
        rng = np.random.default_rng(1500)
        source = rng.integers(0, 256, size=(45, 67, 3), dtype=np.uint8)
        image = Image.fromarray(source, "RGB")
        native_array = np.repeat(np.repeat(source, 4, axis=0), 4, axis=1)
        native_image = Image.fromarray(native_array, "RGB")
        for precision, scale in (
            ("realesrgan", 2),
            ("ultrasharp", 2),
            ("ultrasharp", 3),
        ):
            with self.subTest(precision=precision, scale=scale):
                engine = _fake_classic_engine(precision, tile=128, overlap=16)
                events = []
                engine.on_event = events.append
                result, metadata = engine.upscale(image, scale)
                target = (67 * scale, 45 * scale)
                self.assertEqual(result.size, target)
                self.assertEqual(metadata["scale"], scale)
                self.assertEqual(metadata["native_scale"], 4)
                self.assertEqual((metadata["width"], metadata["height"]), target)
                self.assertEqual((metadata["native_width"], metadata["native_height"]), (268, 180))
                self.assertTrue(metadata["uses_lanczos_for_scale"])
                self.assertEqual(metadata["tiles"], 1)
                self.assertEqual(len(engine.session.calls), 1)
                expected = native_image.resize(target, Image.Resampling.LANCZOS)
                diff = np.abs(
                    np.asarray(result).astype(np.int16) - np.asarray(expected).astype(np.int16)
                )
                self.assertLessEqual(int(diff.max()), 2)
                self.assertLess(float(diff.mean()), 0.5)
                self.assertTrue(
                    any(e.get("stage") == "resample" for e in events),
                    "downscaled output should report a resample progress event",
                )

    def test_4x_reports_native_without_resample(self) -> None:
        engine = _fake_classic_engine("ultrasharp", tile=128, overlap=16)
        events = []
        engine.on_event = events.append
        result, metadata = engine.upscale(Image.new("RGB", (30, 20), (40, 80, 120)), 4)
        self.assertEqual(result.size, (120, 80))
        self.assertFalse(metadata["uses_lanczos_for_scale"])
        self.assertFalse(any(e.get("stage") == "resample" for e in events))

    def test_rejects_unsupported_scales_and_cancel(self) -> None:
        engine = _fake_classic_engine("realesrgan")
        image = Image.new("RGB", (32, 32), (10, 20, 30))
        with self.assertRaises(ValueError):
            engine.upscale(image, 3)
        with self.assertRaises(ValueError):
            engine.upscale(image, 8)
        ultra = _fake_classic_engine("ultrasharp")
        with self.assertRaises(ValueError):
            ultra.upscale(image, 1)
        with self.assertRaises(ValueError):
            ultra.upscale(image, 5)
        self.assertEqual(engine.session.calls, [])
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(inf.InferenceCancelled):
            engine.upscale(image, 2, cancel_event=cancel)
        self.assertEqual(engine.session.calls, [])

        engine = _fake_classic_engine("ultrasharp", tile=64, overlap=8)
        cancel = threading.Event()
        events = []

        def on_event(event):  # noqa: ANN001
            events.append(event)
            if event.get("tile") == 1:
                cancel.set()

        engine.on_event = on_event
        with self.assertRaises(inf.InferenceCancelled):
            engine.upscale(Image.new("RGB", (130, 130)), 4, cancel_event=cancel)
        self.assertEqual(len(engine.session.calls), 1)
        self.assertTrue(any(e.get("type") == "progress" and e.get("tiles", 0) > 1 for e in events))

    def test_create_engine_dispatch(self) -> None:
        with mock.patch.object(inf, "VOSR2Engine") as vosr_cls, mock.patch.object(
            inf, "SingleGraphUpscaleEngine"
        ) as classic_cls:
            inf.create_engine("D:/models", "int4", provider="cpu")
            vosr_cls.assert_called_once()
            classic_cls.assert_not_called()
        with mock.patch.object(inf, "VOSR2Engine") as vosr_cls, mock.patch.object(
            inf, "SingleGraphUpscaleEngine"
        ) as classic_cls:
            inf.create_engine("D:/models", "ultrasharp", provider="cpu")
            classic_cls.assert_called_once()
            vosr_cls.assert_not_called()
        with self.assertRaises(ValueError):
            inf.create_engine("D:/models", "nope")


if __name__ == "__main__":
    unittest.main()