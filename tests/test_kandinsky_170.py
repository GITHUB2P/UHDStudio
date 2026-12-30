"""Registry, download-path and runtime layout tests for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from uhd_studio import ai_runtime, downloader as dl
from uhd_studio.registry import (
    AI_MODEL_ORDER,
    MODELS,
    MODEL_ORDER,
    repo_download_path,
    scales_for,
)


class KandinskyRegistryTests(unittest.TestCase):
    def test_spec_shape(self) -> None:
        self.assertIn("kandinsky", MODEL_ORDER)
        self.assertIn("kandinsky_int8", MODEL_ORDER)
        self.assertEqual(AI_MODEL_ORDER, ("kandinsky", "kandinsky_int8"))
        spec = MODELS["kandinsky"]
        self.assertEqual(spec.family, "kandinsky")
        self.assertTrue(spec.needs_runtime)
        self.assertEqual(scales_for("kandinsky"), (1, 2, 4))
        self.assertEqual(len(spec.files), 5)
        self.assertEqual(
            spec.total_bytes,
            7_929_931_224 + 167_666_902 + 477 + 737 + 824,
        )
        names = {f.component for f in spec.files}
        self.assertEqual(
            names, {"index", "transformer", "transformer_config", "vae", "vae_config"}
        )

    def test_repo_and_install_paths(self) -> None:
        spec = MODELS["kandinsky"]
        weights = next(f for f in spec.files if f.component == "transformer")
        self.assertEqual(
            repo_download_path(spec, weights),
            "transformer/diffusion_pytorch_model.safetensors",
        )
        root = Path(r"D:\models")
        self.assertEqual(
            spec.path_of(root, weights),
            root / "kandinsky" / "transformer" / "diffusion_pytorch_model.safetensors",
        )
        self.assertEqual(
            spec.path_of(root, spec.files[0]), root / "kandinsky" / "model_index.json"
        )

    def test_downloader_layout(self) -> None:
        downloader = dl.ModelDownloader(Path(r"D:\unused"), "kandinsky")
        self.assertEqual(
            downloader.file_path("vae"),
            Path(r"D:\unused\kandinsky\vae\diffusion_pytorch_model.safetensors"),
        )
        self.assertEqual(
            downloader._marker_path("vae"),
            Path(
                r"D:\unused\kandinsky\vae"
                r"\diffusion_pytorch_model.safetensors.verified.json"
            ),
        )
        # Legacy ONNX layout must not change, otherwise installed models would
        # be re-downloaded on upgrade.
        legacy = dl.ModelDownloader(Path(r"D:\unused"), "realesrgan")
        self.assertEqual(legacy.file_path("model"), Path(r"D:\unused\realesrgan\model\model.onnx"))
        self.assertEqual(
            legacy._marker_path("model"), Path(r"D:\unused\realesrgan\model\.verified.json")
        )

    def test_installed_detection(self) -> None:
        spec = MODELS["kandinsky"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(dl.model_installed(root, "kandinsky"))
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
            self.assertTrue(dl.model_installed(root, "kandinsky"))
            self.assertEqual(dl.existing_bytes(root, "kandinsky"), spec.total_bytes)


class RuntimeLayoutTests(unittest.TestCase):
    def test_paths_and_install_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp).resolve() / "ai_runtime")
            self.assertFalse(runtime.installed())
            self.assertEqual(runtime.disk_bytes(), 0)
            self.assertEqual(ai_runtime.runtime_root(Path(tmp) / "models"), Path(tmp).resolve() / "ai_runtime")
            self.assertTrue(ai_runtime.payload_dir().is_dir())
            self.assertTrue(
                (ai_runtime.payload_dir() / "kandinsky_image_sr" / "pipeline.py").is_file()
            )
            self.assertTrue((ai_runtime.payload_dir() / "ai_runner.py").is_file())

    def test_marker_requires_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(tmp)
            runtime.marker.write_text(json.dumps({"runtime_version": 1}), encoding="utf-8")
            runtime.python.parent.mkdir(parents=True, exist_ok=True)
            runtime.python.write_bytes(b"")
            self.assertFalse(runtime.installed())



class RunnerProgressTests(unittest.TestCase):
    """The runner must report per-tile progress instead of one jump at the end."""

    @staticmethod
    def _load_runner():
        import importlib.util

        path = ai_runtime.payload_dir() / "ai_runner.py"
        spec = importlib.util.spec_from_file_location("ai_runner_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_progress_ramps_per_tile(self) -> None:
        runner = self._load_runner()
        events: list[dict] = []
        runner.emit = lambda payload: events.append(payload)  # type: ignore[assignment]
        progress = runner.JobProgress()
        progress.set_total(4, "start")
        for _ in range(4):
            progress.advance(1)
        fractions = [event["fraction"] for event in events]
        self.assertAlmostEqual(fractions[0], 0.22, places=3)
        self.assertAlmostEqual(fractions[-1], 0.90, places=3)
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(events[-1]["tile"], 4)
        self.assertTrue(all(event["type"] == "progress" for event in events))

    def test_advance_never_moves_backwards(self) -> None:
        runner = self._load_runner()
        events: list[dict] = []
        runner.emit = lambda payload: events.append(payload)  # type: ignore[assignment]
        progress = runner.JobProgress()
        progress.set_total(3, "start")
        progress.advance(2)
        before = len(events)
        progress.advance(0)
        self.assertEqual(len(events), before)


class PayloadSyncTests(unittest.TestCase):
    def test_sync_replaces_stale_runner_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp) / "rt")
            runtime.python.parent.mkdir(parents=True, exist_ok=True)
            runtime.python.write_bytes(b"")
            (runtime.root / "ai_runner.py").write_text("stale", encoding="utf-8")
            self.assertTrue(runtime.sync_payload())
            self.assertEqual(
                (runtime.root / "ai_runner.py").read_bytes(),
                (ai_runtime.payload_dir() / "ai_runner.py").read_bytes(),
            )
            self.assertFalse(runtime.sync_payload())
            # A missing package is restored without touching PyTorch.
            shutil.rmtree(runtime.site_packages / "kandinsky_image_sr")
            self.assertTrue(runtime.sync_payload())
            self.assertTrue(
                (runtime.site_packages / "kandinsky_image_sr" / "__init__.py").is_file()
            )


if __name__ == "__main__":
    unittest.main()
