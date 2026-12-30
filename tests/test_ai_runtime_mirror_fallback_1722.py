"""Regression tests for 1.7.22: PyPI mirror failover during AI runtime install."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from uhd_studio import ai_runtime  # noqa: E402


class RuntimeMirrorFallbackTests(unittest.TestCase):
    def test_pip_with_fallback_switches_mirror_after_403(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp) / "rt")
            calls: list[str] = []

            def fake_pip(packages, **kwargs):
                calls.append(kwargs["index_url"])
                if len(calls) == 1:
                    return 1, (
                        "ERROR: HTTP error 403 while getting "
                        "https://pypi.tuna.tsinghua.edu.cn/packages/filelock-4.7.0-py3-none-any.whl "
                        "(from https://pypi.tuna.tsinghua.edu.cn/simple/filelock/)"
                    )
                return 0, "Successfully installed"

            with mock.patch.object(runtime, "_pip", side_effect=fake_pip), mock.patch.object(
                ai_runtime.time, "sleep", lambda _seconds: None
            ):
                ok, error, used = runtime._pip_with_fallback(
                    ["torch.whl"],
                    progress=None,
                    cancel=threading.Event(),
                    start=0.71,
                    end=0.76,
                    label="PyTorch 2.9.1",
                )

            self.assertTrue(ok)
            self.assertEqual(error, "")
            self.assertEqual(used, ai_runtime.PYPI_MIRRORS[1])
            self.assertEqual(calls, list(ai_runtime.PYPI_MIRRORS[:2]))

    def test_pip_with_fallback_reports_all_mirror_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp) / "rt")
            calls: list[str] = []

            def fake_pip(packages, **kwargs):
                calls.append(kwargs["index_url"])
                return 1, f"403 Forbidden for {kwargs['index_url']}"

            with mock.patch.object(runtime, "_pip", side_effect=fake_pip), mock.patch.object(
                ai_runtime.time, "sleep", lambda _seconds: None
            ):
                ok, error, used = runtime._pip_with_fallback(
                    ["torch.whl"],
                    progress=None,
                    cancel=threading.Event(),
                    start=0.71,
                    end=0.76,
                    label="PyTorch 2.9.1",
                )

            self.assertFalse(ok)
            self.assertEqual(calls, list(ai_runtime.PYPI_MIRRORS))
            self.assertEqual(used, ai_runtime.PYPI_MIRRORS[-1])
            for mirror in ai_runtime.PYPI_MIRRORS:
                self.assertIn(mirror, error)

    def test_install_pytorch_uses_mirror_fallback_and_reuses_working_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ai_runtime.AIRuntime(Path(tmp) / "ai_runtime")
            runtime.python.parent.mkdir(parents=True, exist_ok=True)
            runtime.python.write_bytes(b"")
            runtime.site_packages.mkdir(parents=True, exist_ok=True)
            wheel = runtime.root / "downloads" / ai_runtime.TORCH_WHL_FILE
            wheel.parent.mkdir(parents=True, exist_ok=True)
            wheel.write_bytes(b"x")

            calls: list[tuple[str, str]] = []

            def fake_pip(packages, **kwargs):
                package = packages[0]
                calls.append((package, kwargs["index_url"]))
                if package == str(wheel) and kwargs["index_url"] == ai_runtime.PYPI_MIRRORS[0]:
                    return 1, "403 Client Error: Forbidden for url: filelock-4.7.0-py3-none-any.whl"
                return 0, "Successfully installed"

            with mock.patch.object(ai_runtime, "TORCH_WHL_BYTES", 1), mock.patch.object(
                runtime, "_run_python", return_value=0
            ), mock.patch.object(runtime, "_pip", side_effect=fake_pip), mock.patch.object(
                runtime, "_install_payload"
            ), mock.patch.object(
                runtime, "_verify_imports"
            ), mock.patch.object(
                ai_runtime.time, "sleep", lambda _seconds: None
            ):
                runtime.install()

            torch_mirrors = [mirror for package, mirror in calls if package == str(wheel)]
            deps_mirrors = [mirror for package, mirror in calls if package != str(wheel)]
            self.assertEqual(torch_mirrors, [ai_runtime.PYPI_MIRRORS[0], ai_runtime.PYPI_MIRRORS[1]])
            self.assertEqual(deps_mirrors[0], ai_runtime.PYPI_MIRRORS[1])
            self.assertTrue(runtime.marker.is_file())


if __name__ == "__main__":
    unittest.main()
