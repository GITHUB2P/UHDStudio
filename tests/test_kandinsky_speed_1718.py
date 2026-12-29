"""Kandinsky INT8 ConvRot inference speed-up regression tests (1.7.18).

1.7.18 enables the comfy-kitchen CUDA ConvRot kernels, routes Kandinsky
self-attention through Diffusers' native cuDNN SDPA backend and removes the
BF16 -> FP32 -> BF16 round-trips from the baked modulation path.  The heavy
runtime pieces live in the embedded PyTorch runtime, so these tests pin the
source wiring and version metadata from the host test environment.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vosr2_studio import __version__  # noqa: E402


class KandinskySpeedTests(unittest.TestCase):
    def _read(self, relative: str) -> str:
        return (ROOT / relative).read_text(encoding="utf-8")

    def test_version_is_1718(self) -> None:
        self.assertEqual(__version__, "1.7.20")
        iss = self._read("installer/VOSR2Studio.iss")
        vinfo = self._read("tools/version_info.txt")
        self.assertIn('MyAppVersion "1.7.20"', iss)
        self.assertIn("OutputBaseFilename=VOSR2Studio-Setup-1.7.20", iss)
        self.assertIn("VersionInfoVersion=1.7.20.0", iss)
        self.assertIn("StringStruct('FileVersion', '1.7.20.0')", vinfo)
        self.assertIn("StringStruct('ProductVersion', '1.7.20')", vinfo)

    def test_convrot_linears_prefer_cuda_with_eager_fallback(self) -> None:
        source = self._read("src/vosr2_studio/ai_payload/kandinsky_image_sr/quantization.py")
        self.assertIn('registry.get_constraints("cuda", "int8_linear")', source)
        self.assertIn('min_compute_capability', source)
        self.assertIn('return "cuda"', source)
        self.assertIn('registry.use_backend(self.backend)', source)
        self.assertIn("torch.OutOfMemoryError", source)
        self.assertIn('self.backend = "eager"', source)
        self.assertNotIn("use_reference = bool", source)

    def test_cudnn_attention_backend_is_wired_in_runner(self) -> None:
        acceleration = self._read("src/vosr2_studio/ai_payload/kandinsky_image_sr/acceleration.py")
        runner = self._read("src/vosr2_studio/ai_payload/ai_runner.py")
        self.assertIn("Kandinsky5Attention", acceleration)
        self.assertIn("SDPBackend.CUDNN_ATTENTION", acceleration)
        self.assertIn('_attention_backend = "_native_cudnn"', acceleration)
        self.assertIn("enable_cudnn_attention(pipe.transformer", runner)
        self.assertIn("torch.device(device)", runner)

    def test_baked_modulation_stays_in_activation_dtype(self) -> None:
        source = self._read("src/vosr2_studio/ai_payload/kandinsky_image_sr/baked_transformer.py")
        self.assertIn(
            "modulation = self.visual_modulation_table.index_select(0, timestep_indices).unsqueeze(1).to(dtype)",
            source,
        )
        self.assertIn("visual_out = self.self_attention_norm(visual_embed) * (scale + 1.0) + shift", source)
        self.assertIn("baked_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(1).to(dtype)", source)
        # The non-baked modulation path for un-baked checkpoints keeps the fp32 reference math.
        self.assertIn("self.visual_modulation(time_embed).unsqueeze(1).chunk(3, dim=-1)", source)

    def test_readme_documents_1718(self) -> None:
        readme = self._read("README.md")
        self.assertIn("**v1.7.18**", readme)
        self.assertIn("15.6 秒降至约 6.3 秒", readme)
        self.assertIn("45.4 dB", readme)


if __name__ == "__main__":
    unittest.main()