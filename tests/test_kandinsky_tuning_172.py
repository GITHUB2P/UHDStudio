"""Settings and runtime clamping for the Kandinsky tuning knobs (1.7.2)."""

from __future__ import annotations

import importlib.util
import unittest

from vosr2_studio import ai_runtime
from vosr2_studio.config import AppConfig


def _load_runner():
    path = ai_runtime.payload_dir() / "ai_runner.py"
    spec = importlib.util.spec_from_file_location("ai_runner_tuning_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Pipe:
    class _TransformerConfig:
        def __init__(self, baked):
            self.baked_latent_size = baked

    class _Transformer:
        def __init__(self, baked):
            self.config = _Pipe._TransformerConfig(baked)

    def __init__(self, baked=None, tile=1024, overlap=0.25):
        self.config = type("Config", (), {"tile_size": tile, "overlap": overlap})()
        self.transformer = _Pipe._Transformer(baked)


class AppConfigTuningTests(unittest.TestCase):
    def test_defaults(self) -> None:
        config = AppConfig().normalise()
        self.assertEqual(config.kandinsky_creativity, 4)
        self.assertEqual(config.kandinsky_tile_size, 1024)
        self.assertAlmostEqual(config.kandinsky_overlap, 0.25)

    def test_clamps(self) -> None:
        config = AppConfig(
            kandinsky_creativity=99,
            kandinsky_tile_size=999,
            kandinsky_overlap=0.9,
        ).normalise()
        self.assertEqual(config.kandinsky_creativity, 8)
        self.assertEqual(config.kandinsky_tile_size, 1024)
        self.assertAlmostEqual(config.kandinsky_overlap, 0.5)
        config = AppConfig(
            kandinsky_creativity=-3,
            kandinsky_tile_size=768,
            kandinsky_overlap=0.01,
        ).normalise()
        self.assertEqual(config.kandinsky_creativity, 0)
        self.assertEqual(config.kandinsky_tile_size, 768)
        self.assertAlmostEqual(config.kandinsky_overlap, 0.05)

    def test_garbage_falls_back(self) -> None:
        config = AppConfig(
            kandinsky_creativity="loud",  # type: ignore[arg-type]
            kandinsky_tile_size="big",  # type: ignore[arg-type]
            kandinsky_overlap="half",  # type: ignore[arg-type]
        ).normalise()
        self.assertEqual(config.kandinsky_creativity, 4)
        self.assertEqual(config.kandinsky_tile_size, 1024)
        self.assertAlmostEqual(config.kandinsky_overlap, 0.25)


class ResolveTilingTests(unittest.TestCase):
    def test_baked_model_pins_tile(self) -> None:
        runner = _load_runner()
        tile, overlap = runner.resolve_tiling(_Pipe(baked=128), 4, 768, 0.35)
        self.assertEqual(tile, 1024)
        self.assertAlmostEqual(overlap, 0.35)
        tile, _ = runner.resolve_tiling(_Pipe(baked=128), 2, 512, 0.25)
        self.assertEqual(tile, 1024)

    def test_unbaked_model_honours_request(self) -> None:
        runner = _load_runner()
        tile, overlap = runner.resolve_tiling(_Pipe(), 4, 1536, 0.15)
        self.assertEqual(tile, 1536)
        self.assertAlmostEqual(overlap, 0.15)
        # Rounded down to a multiple of the upscale factor.
        tile, _ = runner.resolve_tiling(_Pipe(), 4, 1530, 0.25)
        self.assertEqual(tile, 1528)

    def test_defaults_come_from_pipeline(self) -> None:
        runner = _load_runner()
        tile, overlap = runner.resolve_tiling(_Pipe(tile=1280, overlap=0.3), 4, None, None)
        self.assertEqual(tile, 1280)
        self.assertAlmostEqual(overlap, 0.3)


if __name__ == "__main__":
    unittest.main()