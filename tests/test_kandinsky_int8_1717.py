"""Kandinsky 4B INT8 ConvRot integration tests (1.7.17).

The Flash 2B slot from 1.7.15 was replaced by the official
``kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot`` model.  These tests pin
the model registry/download layout, runtime dependency bootstrap, config
migration and output naming.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vosr2_studio import ai_runtime, downloader as dl  # noqa: E402
from vosr2_studio.config import AppConfig  # noqa: E402
from vosr2_studio.registry import (  # noqa: E402
    AI_MODEL_ORDER,
    MODELS,
    MODEL_ORDER,
    Mirror,
    output_tag_for,
    repo_download_path,
    scales_for,
)
from vosr2_studio.ui.app import VOSR2Studio  # noqa: E402
from vosr2_studio.ui.preview import ComparePreview  # noqa: E402


class Int8RegistryTests(unittest.TestCase):
    def test_spec_metadata(self) -> None:
        self.assertEqual(
            MODEL_ORDER,
            ("int4", "int8", "realesrgan", "ultrasharp", "kandinsky", "kandinsky_int8"),
        )
        self.assertEqual(AI_MODEL_ORDER, ("kandinsky", "kandinsky_int8"))
        self.assertNotIn("kandinsky_flash", MODELS)
        spec = MODELS["kandinsky_int8"]
        self.assertEqual(spec.name, "Kandinsky INT8")
        self.assertEqual(spec.family, "kandinsky")
        self.assertTrue(spec.needs_runtime)
        self.assertEqual(spec.repo_id, "kandinskylab/Kandinsky-ImageSR-2.0")
        self.assertEqual(spec.repo_revision, "8282a763d733ca85c05ec239f0b8056b8248c0bd")
        self.assertEqual(scales_for("kandinsky_int8"), (1, 2, 4))
        self.assertEqual(output_tag_for("kandinsky_int8"), "KandinskyINT8")
        self.assertEqual(spec.total_bytes, 4_170_148_860)
        self.assertEqual(len(spec.files), 5)
        self.assertEqual(
            {f.component for f in spec.files},
            {"index", "transformer", "transformer_config", "vae", "vae_config"},
        )

        transformer = next(f for f in spec.files if f.component == "transformer")
        self.assertEqual(transformer.label, "4B INT8 ConvRot 权重")
        self.assertEqual(transformer.size, 4_002_479_920)
        self.assertEqual(
            transformer.sha256,
            "0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084",
        )
        self.assertEqual(
            repo_download_path(spec, transformer),
            "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
        )
        self.assertEqual(
            transformer.repo_id,
            "kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
        )
        self.assertEqual(
            transformer.repo_revision,
            "5e70a96166b13154cad9f773d1fc3d66a27f3946",
        )

    def test_repo_and_install_paths(self) -> None:
        spec = MODELS["kandinsky_int8"]
        transformer = next(f for f in spec.files if f.component == "transformer")
        root = Path(r"D:\models")
        self.assertEqual(
            spec.path_of(root, transformer),
            root
            / "kandinsky_int8"
            / "transformer"
            / "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
        )
        self.assertEqual(
            spec.path_of(root, spec.files[0]),
            root / "kandinsky_int8" / "model_index.json",
        )
        self.assertEqual(
            spec.path_of(root, next(f for f in spec.files if f.component == "vae")),
            root / "kandinsky_int8" / "vae" / "diffusion_pytorch_model.safetensors",
        )

    def test_downloader_urls_use_base_and_quantized_repos(self) -> None:
        spec = MODELS["kandinsky_int8"]
        transformer = next(f for f in spec.files if f.component == "transformer")
        vae = next(f for f in spec.files if f.component == "vae")
        downloader = dl.ModelDownloader(Path(r"D:\unused"), "kandinsky_int8")
        mirror = Mirror("test", "Test", "https://mirror.test", "")
        self.assertEqual(
            downloader._source_url(mirror, transformer),
            "https://mirror.test/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/"
            "resolve/5e70a96166b13154cad9f773d1fc3d66a27f3946/"
            "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
        )
        self.assertEqual(
            downloader._source_url(mirror, vae),
            "https://mirror.test/kandinskylab/Kandinsky-ImageSR-2.0/"
            "resolve/8282a763d733ca85c05ec239f0b8056b8248c0bd/"
            "vae/diffusion_pytorch_model.safetensors",
        )
        self.assertEqual(
            downloader.file_path("vae"),
            Path(r"D:\unused\kandinsky_int8\vae\diffusion_pytorch_model.safetensors"),
        )
        self.assertEqual(
            downloader._marker_path("transformer"),
            Path(
                r"D:\unused\kandinsky_int8\transformer"
                r"\Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors.verified.json"
            ),
        )

    def test_downloader_layout_and_installed_detection(self) -> None:
        spec = MODELS["kandinsky_int8"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(dl.model_installed(root, "kandinsky_int8"))
            for model_file in spec.files:
                target = spec.path_of(root, model_file)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x" * min(model_file.size, 8))
                if model_file.size > 8:
                    with open(target, "r+b") as handle:
                        handle.truncate(model_file.size)
                marker = target.with_name(target.name + ".verified.json")
                marker.write_text(
                    json.dumps({"sha256": model_file.sha256, "size": model_file.size}),
                    encoding="utf-8",
                )
            self.assertTrue(dl.model_installed(root, "kandinsky_int8"))
            self.assertEqual(dl.existing_bytes(root, "kandinsky_int8"), spec.total_bytes)
            self.assertEqual(dl.ModelDownloader(root, "kandinsky_int8").missing_bytes(), 0)

    def test_marker_records_per_file_repository(self) -> None:
        spec = MODELS["kandinsky_int8"]
        transformer = next(f for f in spec.files if f.component == "transformer")
        with tempfile.TemporaryDirectory() as tmp:
            downloader = dl.ModelDownloader(Path(tmp), "kandinsky_int8")
            target = spec.path_of(Path(tmp), transformer)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
            downloader._write_marker(transformer)
            marker = json.loads(downloader._marker_path("transformer").read_text(encoding="utf-8"))
            self.assertEqual(marker["source"], transformer.repo_id)
            self.assertEqual(marker["revision"], transformer.repo_revision)


class Int8RuntimeTests(unittest.TestCase):
    def test_runtime_packages_include_comfy_kitchen(self) -> None:
        self.assertIn("comfy-kitchen>=0.2.42,<1", ai_runtime.PACKAGES)
        source = (Path(ai_runtime.__file__)).read_text(encoding="utf-8")
        self.assertIn("def convrot_ready", source)
        self.assertIn("def ensure_convrot", source)
        self.assertIn("import comfy_kitchen", source)

    def test_runner_uses_quantized_loader_for_convrot_weights(self) -> None:
        runner = (ai_runtime.payload_dir() / "ai_runner.py").read_text(encoding="utf-8")
        compile(runner, "ai_runner.py", "exec")
        self.assertIn("Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", runner)
        self.assertIn("load_quantized_pipeline(model_path, convrot, device, dtype=dtype)", runner)
        self.assertIn("Kandinsky 4B INT8 ConvRot 需要 NVIDIA CUDA 显卡运行", runner)

    def test_ensure_convrot_installs_into_existing_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp) / "rt")
            runtime.python.parent.mkdir(parents=True, exist_ok=True)
            runtime.python.write_bytes(b"")
            package = runtime.site_packages / "kandinsky_image_sr" / "__init__.py"
            package.parent.mkdir(parents=True, exist_ok=True)
            package.write_text("", encoding="utf-8")
            runtime.marker.write_text(json.dumps({"runtime_version": ai_runtime.RUNTIME_VERSION}), encoding="utf-8")
            with mock.patch.object(runtime, "convrot_ready", side_effect=[False, True, True]) as ready, mock.patch.object(
                runtime, "_pip", return_value=(0, "installed")
            ) as pip:
                self.assertTrue(runtime.ensure_convrot())
                self.assertEqual(pip.call_args.args[0], ["comfy-kitchen>=0.2.42,<1"])
                self.assertEqual(pip.call_args.kwargs["index_url"], ai_runtime.PYPI_MIRRORS[0])
                self.assertEqual(ready.call_count, 2)
                self.assertFalse(runtime.ensure_convrot())
                self.assertEqual(ready.call_count, 3)
                self.assertEqual(pip.call_count, 1)


class Int8ConfigAndUiTests(unittest.TestCase):
    def test_config_migrates_old_flash_slot(self) -> None:
        config = AppConfig(
            precision="kandinsky_flash",
            scale_by_model={"kandinsky_flash": 2, "kandinsky_int8": 1},
        ).normalise()
        self.assertEqual(config.precision, "kandinsky_int8")
        # Explicit new-slot choice wins over the legacy Flash entry.
        self.assertEqual(config.scale_by_model["kandinsky_int8"], 1)
        self.assertEqual(config.default_scale, 1)

        fallback = AppConfig(precision="kandinsky_flash", scale_by_model={"kandinsky_flash": 2}).normalise()
        self.assertEqual(fallback.precision, "kandinsky_int8")
        self.assertEqual(fallback.default_scale, 2)

    def test_output_naming_caption_and_badges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "街景 (1).png"
            source.write_bytes(b"x")
            config = SimpleNamespace(
                output_mode="custom",
                output_dir=str(root / "out"),
                output_format="jpg",
            )
            app = SimpleNamespace(store=SimpleNamespace(config=config))
            path = VOSR2Studio._unique_output_path(app, source, 4, "kandinsky_int8")
            self.assertEqual(path.name, "街景 (1)_KandinskyINT8_4x.jpg")

        self.assertEqual(
            VOSR2Studio.product_caption({"precision": "kandinsky_int8", "scale": 2}),
            "Kandinsky INT8 2×",
        )
        # Historical Flash records keep their original label.
        self.assertEqual(
            VOSR2Studio.product_caption({"precision": "kandinsky_flash", "scale": 2}),
            "Kandinsky 轻量版 2×",
        )
        self.assertEqual(
            VOSR2Studio.product_caption({"precision": "kandinsky", "scale": 4}),
            "Kandinsky SR 2.0 4×",
        )

        preview = object.__new__(ComparePreview)
        self.assertEqual(
            preview._result_badge_text("photo_KandinskyINT8_4x.jpg"),
            "Kandinsky INT8 4× 成品",
        )
        self.assertEqual(
            preview._result_badge_text("photo_KandinskyLite_4x.jpg"),
            "Kandinsky 轻量版 4× 成品",
        )
        self.assertEqual(
            preview._result_badge_text("photo_KandinskySR2_2x.jpg"),
            "Kandinsky SR 2.0 2× 成品",
        )

    def test_ai_tuning_applies_to_both_kandinsky_models(self) -> None:
        config = SimpleNamespace(
            kandinsky_creativity=5,
            kandinsky_tile_size=1024,
            kandinsky_overlap=0.35,
        )
        app = SimpleNamespace(
            store=SimpleNamespace(config=config),
            workspace=SimpleNamespace(get_creativity=lambda: 6),
        )
        for precision in ("kandinsky", "kandinsky_int8"):
            task = {"precision": precision}
            VOSR2Studio._apply_ai_tuning(app, task)  # type: ignore[arg-type]
            self.assertEqual(task["creativity"], 6)
            self.assertEqual(task["tile_size"], 1024)
            self.assertEqual(task["overlap"], 0.35)
        classic = {"precision": "realesrgan"}
        VOSR2Studio._apply_ai_tuning(app, classic)  # type: ignore[arg-type]
        self.assertNotIn("creativity", classic)


class RuntimePayloadRefreshTests(unittest.TestCase):
    def test_sync_updates_changed_package_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp) / "rt")
            runtime.python.parent.mkdir(parents=True, exist_ok=True)
            runtime.python.write_bytes(b"")
            runtime.sync_payload()
            fast_dst = runtime.site_packages / "kandinsky_image_sr" / "fast.py"
            self.assertTrue(fast_dst.is_file())
            fast_dst.write_text("# stale instrumentation\n", encoding="utf-8")
            self.assertTrue(runtime.sync_payload())
            self.assertEqual(
                fast_dst.read_bytes(),
                (ai_runtime.payload_dir() / "kandinsky_image_sr" / "fast.py").read_bytes(),
            )
            self.assertIn("_progress_hook", fast_dst.read_text(encoding="utf-8"))
            self.assertFalse(runtime.sync_payload())


if __name__ == "__main__":
    unittest.main()