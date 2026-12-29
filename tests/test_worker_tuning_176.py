"""Worker must only pass tuning kwargs to engines that accept them (1.7.6)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vosr2_studio.worker import _call_upscale  # noqa: E402


class _OnnxEngine:
    def __init__(self) -> None:
        self.seen = None

    def upscale(self, image, scale=4, *, seed=42):
        self.seen = {"image": image, "scale": scale, "seed": seed}
        return "onnx-result", {"provider": "CUDA GPU 加速"}


class _KandinskyEngine:
    def __init__(self) -> None:
        self.seen = None

    def upscale(self, image, scale=4, *, seed=42, creativity=4, tile_size=1024, overlap=0.25):
        self.seen = {
            "image": image,
            "scale": scale,
            "seed": seed,
            "creativity": creativity,
            "tile_size": tile_size,
            "overlap": overlap,
        }
        return "kandinsky-result", {"provider": "PyTorch CUDA"}


class WorkerTuningDispatchTests(unittest.TestCase):
    def _call(self, engine):
        return _call_upscale(
            engine,
            "image",
            4,
            seed=7,
            creativity=6,
            tile_size=768,
            overlap=0.35,
        )

    def test_onnx_engine_gets_only_supported_kwargs(self) -> None:
        engine = _OnnxEngine()
        result, metadata = self._call(engine)
        self.assertEqual(result, "onnx-result")
        self.assertEqual(engine.seen, {"image": "image", "scale": 4, "seed": 7})
        self.assertEqual(metadata["provider"], "CUDA GPU 加速")

    def test_kandinsky_engine_gets_all_tuning_kwargs(self) -> None:
        engine = _KandinskyEngine()
        result, _metadata = self._call(engine)
        self.assertEqual(result, "kandinsky-result")
        self.assertEqual(engine.seen["creativity"], 6)
        self.assertEqual(engine.seen["tile_size"], 768)
        self.assertEqual(engine.seen["overlap"], 0.35)


if __name__ == "__main__":
    unittest.main()