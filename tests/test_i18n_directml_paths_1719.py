"""Regression tests for 1.7.19: DirectML packaging, i18n and install defaults.

Covers the three changes shipped in 1.7.19:

* build.ps1 must validate/collect/verify onnxruntime-directml so clean installs
  can run Real-ESRGAN / UltraSharp / VOSR2 without ``No module named onnxruntime``.
* Runtime Chinese/English switching covers every static and dynamic UI string
  and persists the choice in config.json.
* Fresh installs default to ``D:\\UHDStudio\\models`` and
  ``%USERPROFILE%\\Pictures\\UHDStudio\\OUT`` while existing configs keep paths.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from vosr2_studio import __version__  # noqa: E402
from vosr2_studio import i18n  # noqa: E402
from vosr2_studio.config import (  # noqa: E402
    AppConfig,
    ConfigStore,
    DEFAULT_MODEL_DIR,
    default_model_dir,
    default_output_dir,
)


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


class BuildDirectML1719Tests(unittest.TestCase):
    def _read(self, relative: str) -> str:
        return (ROOT / relative).read_text(encoding="utf-8")

    def test_version_metadata_is_1719(self) -> None:
        self.assertEqual(__version__, "1.7.20")
        iss = self._read("installer/VOSR2Studio.iss")
        vinfo = self._read("tools/version_info.txt")
        self.assertIn('MyAppVersion "1.7.20"', iss)
        self.assertIn("VersionInfoVersion=1.7.20.0", iss)
        self.assertIn("OutputBaseFilename=VOSR2Studio-Setup-1.7.20", iss)
        self.assertIn("StringStruct('FileVersion', '1.7.20.0')", vinfo)
        self.assertIn("StringStruct('ProductVersion', '1.7.20')", vinfo)
        self.assertIn("filevers=(1, 7, 20, 0)", vinfo)
        self.assertIn("prodvers=(1, 7, 20, 0)", vinfo)

    def test_build_script_requires_and_verifies_directml_payload(self) -> None:
        script = self._read("build.ps1")
        # Build-time Python has to provide the DirectML execution provider.
        self.assertIn("import onnxruntime as ort", script)
        self.assertIn("DmlExecutionProvider", script)
        self.assertIn("onnxruntime-directml", script)
        # PyInstaller must collect binaries/metadata, not just the bare module.
        self.assertIn('"--collect-all", "onnxruntime"', script)
        # A clean install must contain the full DirectML payload.
        for filename in (
            "onnxruntime.dll",
            "DirectML.dll",
            "onnxruntime_providers_shared.dll",
            "onnxruntime_pybind11_state.pyd",
        ):
            self.assertIn(filename, script)
        self.assertIn("Frozen build is missing onnxruntime component", script)
        self.assertIn("Verified DirectML ONNX Runtime payload", script)

    def test_gpu_requirements_pin_directml_runtime(self) -> None:
        req = self._read("requirements-gpu.txt")
        self.assertIn("onnxruntime-directml>=1.24,<2", req)

    def test_readme_documents_1719(self) -> None:
        readme = self._read("README.md")
        self.assertIn("**v1.7.19**", readme)
        self.assertIn("onnxruntime-directml", readme)
        self.assertIn("D:\\UHDStudio\\models", readme)
        self.assertIn("Pictures\\UHDStudio\\OUT", readme)
        # Older release notes remain intact for regression traceability.
        self.assertIn("**v1.7.18**", readme)
        self.assertIn("15.6 秒降至约 6.3 秒", readme)
        self.assertIn("45.4 dB", readme)


class DefaultPaths1719Tests(unittest.TestCase):
    def test_first_install_defaults(self) -> None:
        expected_models = DEFAULT_MODEL_DIR
        expected_output = str(Path.home() / "Pictures" / "UHDStudio" / "OUT")
        self.assertEqual(expected_models, r"D:\UHDStudio\models")
        self.assertEqual(default_model_dir(), expected_models)
        self.assertEqual(str(default_output_dir()), expected_output)
        with tempfile.TemporaryDirectory() as tmp:
            store = ConfigStore(tmp)
            self.assertEqual(store.config.model_dir, expected_models)
            self.assertEqual(store.config.output_dir, expected_output)
            self.assertEqual(store.config.language, "zh")
            self.assertEqual(store.config.output_mode, "custom")

    def test_existing_paths_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "config.json").write_text(
                json.dumps(
                    {
                        "model_dir": r"E:\OldModels",
                        "output_dir": r"E:\OldOut",
                        "language": "en",
                    }
                ),
                encoding="utf-8",
            )
            store = ConfigStore(home)
            self.assertEqual(store.config.model_dir, r"E:\OldModels")
            self.assertEqual(store.config.output_dir, r"E:\OldOut")
            self.assertEqual(store.config.language, "en")
            # Empty paths in an older config heal to the new defaults.
            (home / "config.json").write_text(
                json.dumps({"model_dir": "", "output_dir": ""}), encoding="utf-8"
            )
            healed = ConfigStore(home)
            self.assertEqual(healed.config.model_dir, DEFAULT_MODEL_DIR)
            self.assertEqual(healed.config.output_dir, str(default_output_dir()))

    def test_language_setting_round_trip_and_normalisation(self) -> None:
        cfg = AppConfig(language="fr")
        cfg.normalise()
        self.assertEqual(cfg.language, "zh")
        cfg = AppConfig(language="EN")
        cfg.normalise()
        self.assertEqual(cfg.language, "en")
        with tempfile.TemporaryDirectory() as tmp:
            store = ConfigStore(tmp)
            store.set(language="en")
            again = ConfigStore(tmp)
            self.assertEqual(again.config.language, "en")
            again.set(language="zh")
            self.assertEqual(ConfigStore(tmp).config.language, "zh")


class I18n1719Tests(unittest.TestCase):
    def tearDown(self) -> None:
        i18n.set_language("zh")

    def test_language_switch_and_fallback(self) -> None:
        self.assertEqual(i18n.set_language("en"), "en")
        self.assertEqual(i18n.get_language(), "en")
        self.assertEqual(i18n.t("界面语言"), "Interface language")
        self.assertEqual(i18n.t("设置"), "Settings")
        self.assertEqual(i18n.t("重置画布"), "Reset canvas")
        self.assertEqual(i18n.t("VOSR2 轻量版"), "VOSR2 Lite")
        self.assertEqual(i18n.t("1 档可选"), "1 level")
        # Unsupported language codes fall back to Chinese.
        self.assertEqual(i18n.set_language("fr"), "zh")
        self.assertEqual(i18n.t("设置"), "设置")

    def test_dynamic_and_nested_messages(self) -> None:
        i18n.set_language("en")
        cases = {
            "3 档可选": "3 level(s)",
            "剩余 1m 35s": "Remaining 1m 35s",
            "正在准备模型中心…": "Preparing Model Center…",
            "推理进程意外退出（退出码 未知）。": (
                "Inference process exited unexpectedly (exit code unknown)."
            ),
            "完成 · 5.2s · 6 个图块 · DirectML (GPU)": (
                "Done · 5.2s · 6 tiles · DirectML (GPU)"
            ),
            "队列完成：图片 · 4× · 1200×676 px": (
                "Queue finished: Image · 4× · 1200×676 px"
            ),
            "正在加载 Kandinsky INT8 模型…": "Loading Kandinsky INT8 model…",
            "VOSR2 Lite · 4×（1 档可选）": "VOSR2 Lite · 4× (1 level(s) available)",
            "开始超清放大  4×": "Start upscaling  4×",
            "正在下载 Kandinsky 2.0 · 准备中": "Downloading Kandinsky 2.0 · Preparing",
            "版本 1.7.19  ·  多模型超分": "v1.7.19 · Multi-model",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(i18n.t(source), expected)

    def test_every_static_t_literal_is_translated(self) -> None:
        """Every Chinese literal passed directly to t() has an English result."""
        i18n.set_language("en")
        allowed_untranslated = {"超清工坊"}  # brand name stays Chinese in both locales
        checked = 0
        missing: list[tuple[str, int, str]] = []
        targets = list(SRC.joinpath("vosr2_studio").glob("*.py")) + list(
            SRC.joinpath("vosr2_studio", "ui").glob("*.py")
        )
        for path in targets:
            if path.name == "i18n.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "t"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    continue
                value = node.args[0].value
                if not _has_cjk(value) or value in allowed_untranslated:
                    continue
                checked += 1
                if i18n.t(value) == value:
                    missing.append((path.name, node.lineno, value))
        self.assertGreaterEqual(checked, 400)
        self.assertEqual(missing, [])
        self.assertGreaterEqual(len(i18n.EN), 450)
        self.assertGreaterEqual(len(i18n._DYNAMIC_RULES), 110)

    def test_language_ui_wiring(self) -> None:
        settings = (SRC / "vosr2_studio" / "ui" / "settings_page.py").read_text(
            encoding="utf-8"
        )
        app = (SRC / "vosr2_studio" / "ui" / "app.py").read_text(encoding="utf-8")
        self.assertIn('values=[LANGUAGE_LABELS["zh"], LANGUAGE_LABELS["en"]]', settings)
        self.assertIn("def _on_language_change", settings)
        self.assertIn("self.app.store.set(language=key)", settings)
        self.assertIn("self.app.restart_app()", settings)
        self.assertIn("set_language(self.config.language)", app)
        # Restarting from source must relaunch the module, not a bare REPL.
        self.assertIn('"-m", "vosr2_studio"', app)
        self.assertIn('env["PYTHONPATH"]', app)


if __name__ == "__main__":
    unittest.main()