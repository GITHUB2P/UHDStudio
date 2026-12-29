"""Rebrand to 超清工坊, about card, and clearing finished queue entries on exit (1.7.12)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vosr2_studio import APP_NAME, __version__  # noqa: E402
from vosr2_studio.task_store import split_finished_tasks  # noqa: E402
from vosr2_studio.ui.app import VOSR2Studio  # noqa: E402


class RebrandTests(unittest.TestCase):
    def test_app_name_and_version(self) -> None:
        self.assertEqual(APP_NAME, "超清工坊")
        self.assertEqual(__version__, "1.7.20")

    def test_about_card_lists_all_models_and_free_notice(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "vosr2_studio"
            / "ui"
            / "settings_page.py"
        ).read_text(encoding="utf-8")
        for token in (
            "VOSR 2.0",
            "Real-ESRGAN x4plus",
            "4x-UltraSharp V2",
            "Kandinsky ImageSR 2.0",
            "Kandinsky INT8",
            "本软件完全免费分享",
        ):
            self.assertIn(token, source)


class SplitFinishedTests(unittest.TestCase):
    def test_split_keeps_active_and_returns_finished(self) -> None:
        tasks = [
            {"id": "1", "status": "queued"},
            {"id": "2", "status": "running"},
            {"id": "3", "status": "done"},
            {"id": "4", "status": "failed"},
            {"id": "5", "status": "cancelled"},
        ]
        active, finished = split_finished_tasks(tasks)
        self.assertEqual([t["id"] for t in active], ["1", "2"])
        self.assertEqual([t["id"] for t in finished], ["3", "4", "5"])


class ExitCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.thumb_dir = self.root / "thumbs"
        self.thumb_dir.mkdir()
        self.finished_thumb = self.thumb_dir / "task_done.png"
        self.finished_thumb.write_bytes(b"x")
        self.queued_thumb = self.thumb_dir / "task_wait.png"
        self.queued_thumb.write_bytes(b"x")
        self.saved: list[list[dict]] = []
        self.confirmed: list[tuple[str, str]] = []

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_app(self, restart_args=None):
        app = VOSR2Studio.__new__(VOSR2Studio)
        app._closing = False
        app.processing = False
        app.download_state = None
        app.cuda_state = None
        app._download_cancel = None
        app._cuda_cancel = None
        app.proc = None
        app.tasks = [
            {"id": "q", "status": "queued", "thumbnail": str(self.queued_thumb)},
            {"id": "d", "status": "done", "thumbnail": str(self.finished_thumb)},
            {"id": "f", "status": "failed"},
        ]
        app.store = SimpleNamespace(thumb_dir=self.thumb_dir)
        app._save_tasks = lambda force=False: self.saved.append(
            [dict(t) for t in app.tasks]
        )
        app._detach_worker = lambda: None
        app.destroy = lambda: None
        app.confirm = lambda title, message: self.confirmed.append(
            (title, message)
        ) or True
        return app

    def test_real_exit_discards_finished_and_keeps_queued(self) -> None:
        app = self._make_app()
        app._on_close()
        self.assertEqual([t["id"] for t in app.tasks], ["q"])
        self.assertTrue(self.queued_thumb.exists())
        self.assertFalse(self.finished_thumb.exists())
        self.assertEqual(self.saved[-1][0]["id"], "q")
        self.assertEqual(len(self.saved[-1]), 1)
        self.assertEqual(self.confirmed[0][0], "关闭超清工坊")
        self.assertIn("确定要关闭超清工坊吗？", self.confirmed[0][1])

    def test_theme_restart_keeps_finished_tasks(self) -> None:
        app = self._make_app()
        with mock.patch("vosr2_studio.ui.app.subprocess.Popen") as popen:
            app._on_close(restart_args=["python", "-m", "vosr2_studio"])
        popen.assert_called_once()
        self.assertEqual([t["id"] for t in app.tasks], ["q", "d", "f"])
        self.assertTrue(self.finished_thumb.exists())
        self.assertEqual(len(self.saved[-1]), 3)

    def test_cancel_exit_keeps_everything(self) -> None:
        app = self._make_app()
        app.confirm = lambda title, message: False
        app._on_close()
        self.assertEqual([t["id"] for t in app.tasks], ["q", "d", "f"])
        self.assertEqual(self.saved, [])
        self.assertTrue(self.finished_thumb.exists())


if __name__ == "__main__":
    unittest.main()