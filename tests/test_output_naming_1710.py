"""Output naming: source stem + model + multiplier (1.7.10)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vosr2_studio.ui.app import VOSR2Studio  # noqa: E402


class OutputNamingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = SimpleNamespace(
            output_mode="custom",
            output_dir=str(self.root / "out"),
            output_format="png",
        )
        self.app = SimpleNamespace(store=SimpleNamespace(config=self.config))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _name(self, stem: str, scale: int, precision: str) -> str:
        source = self.root / f"{stem}.png"
        source.write_bytes(b"x")
        path = VOSR2Studio._unique_output_path(self.app, source, scale, precision)
        path.write_bytes(b"out")
        return path.name

    def test_name_keeps_source_stem_and_model_scale(self) -> None:
        name = self._name("photo_2026-04-08_03-34-33", 4, "realesrgan")
        self.assertEqual(name, "photo_2026-04-08_03-34-33_RealESRGAN_4x.png")
        self.assertNotIn("20261226", name)

    def test_collision_uses_counter(self) -> None:
        first = self._name("a", 2, "ultrasharp")
        second = self._name("a", 2, "ultrasharp")
        self.assertEqual(first, "a_UltraSharpV2_2x.png")
        self.assertEqual(second, "a_UltraSharpV2_2x_2.png")

    def test_kandinsky_tag(self) -> None:
        self.assertEqual(self._name("x", 4, "kandinsky"), "x_KandinskySR2_4x.png")


if __name__ == "__main__":
    unittest.main()