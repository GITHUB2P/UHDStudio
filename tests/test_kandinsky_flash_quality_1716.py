"""Kandinsky Flash quality tuning (1.7.16): full-frame VAE and border attention."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vosr2_studio import ai_runtime, __version__  # noqa: E402


class FlashQualitySourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = ai_runtime.payload_dir()
        self.fast_src = (self.payload / "kandinsky_image_sr" / "fast.py").read_text(
            encoding="utf-8"
        )
        self.runner_src = (self.payload / "ai_runner.py").read_text(encoding="utf-8")

    def test_version_and_release_note(self) -> None:
        self.assertEqual(__version__, "1.7.20")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("**v1.7.16**", readme)
        self.assertIn("整图 VAE 直通", readme)

    def test_payload_sources_compile(self) -> None:
        compile(self.fast_src, "fast.py", "exec")
        compile(self.runner_src, "ai_runner.py", "exec")

    def test_full_frame_vae_policy_and_offload(self) -> None:
        self.assertIn("def full_vae_peak_bytes", self.fast_src)
        self.assertIn("def full_vae_affordable", self.fast_src)
        self.assertIn("return 0.30 * _GIB + 3.4 * _GIB", self.fast_src)
        self.assertIn("<= 0.72 * total", self.fast_src)
        self.assertIn("vae_side = max(padded_h, padded_w) if full_vae else side", self.fast_src)
        self.assertIn('transformer.to("cpu")', self.fast_src)
        self.assertIn("torch.cuda.empty_cache()", self.fast_src)
        self.assertIn("transformer.to(device)", self.fast_src)

    def test_border_neighborhood_matches_clipped_natten(self) -> None:
        self.assertIn("delta >= -(window // 2)", self.fast_src)
        self.assertIn("delta <= window // 2", self.fast_src)
        self.assertNotIn("(delta >= 0) & (delta < window)", self.fast_src)

    def test_runner_counts_full_frame_steps(self) -> None:
        self.assertIn("整图 VAE", self.runner_src)
        self.assertIn("full_vae_affordable(padded_h, padded_w, device)", self.runner_src)
        self.assertIn("grid * 2 + max(1, blocks)", self.runner_src)


class FlashGridCountTests(unittest.TestCase):
    @staticmethod
    def _load_runner():
        path = ai_runtime.payload_dir() / "ai_runner.py"
        spec = importlib.util.spec_from_file_location("ai_runner_quality_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _fake_package(self, affordable: bool):
        pkg = types.ModuleType("kandinsky_image_sr")
        fast = types.ModuleType("kandinsky_image_sr.fast")
        processor = types.ModuleType("kandinsky_image_sr.image_processor")
        fast.full_vae_affordable = lambda h, w, device: affordable
        fast.vae_grid = lambda n, side, overlap: ([0, 512], 1024)
        processor.image_to_tensor = lambda source: SimpleNamespace(shape=(1, 3, 384, 512))
        pkg.fast = fast
        pkg.image_processor = processor
        return {
            "kandinsky_image_sr": pkg,
            "kandinsky_image_sr.fast": fast,
            "kandinsky_image_sr.image_processor": processor,
        }

    def test_full_vae_is_one_step_per_pass(self) -> None:
        runner = self._load_runner()
        fakes = self._fake_package(affordable=True)
        saved = {key: sys.modules.get(key) for key in fakes}
        sys.modules.update(fakes)
        try:
            self.assertEqual(
                runner.flash_grid_count("missing.png", 4, 1024, 0.25, object()),
                1,
            )
        finally:
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value

    def test_tiled_fallback_keeps_tile_grid(self) -> None:
        runner = self._load_runner()
        fakes = self._fake_package(affordable=False)
        saved = {key: sys.modules.get(key) for key in fakes}
        sys.modules.update(fakes)
        try:
            self.assertEqual(
                runner.flash_grid_count("missing.png", 4, 1024, 0.25, object()),
                4,
            )
            self.assertEqual(
                runner.flash_grid_count("missing.png", 4, 1024, 0.25, None),
                4,
            )
        finally:
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value


if __name__ == "__main__":
    unittest.main()