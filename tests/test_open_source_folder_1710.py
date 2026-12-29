"""Source-folder button should reveal the active source image (1.7.10)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vosr2_studio.ui.workspace import WorkspacePage  # noqa: E402


class OpenSourceFolderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = self.root / "src" / "photo with space.png"
        self.source.parent.mkdir()
        self.source.write_bytes(b"x")
        self.revealed: list[Path] = []
        self.opened: list[Path] = []

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _workspace(self, mode: str):
        config = SimpleNamespace(
            output_mode=mode,
            output_dir=str(self.root / "out"),
        )
        app = SimpleNamespace(
            store=SimpleNamespace(config=config),
            input_path=self.source,
            reveal_file=lambda p: self.revealed.append(Path(p)),
            open_folder=lambda p: self.opened.append(Path(p)),
        )
        return SimpleNamespace(app=app)

    def test_source_mode_reveals_the_source_file(self) -> None:
        WorkspacePage._open_output_folder(self._workspace("source"))
        self.assertEqual(self.revealed, [self.source])
        self.assertEqual(self.opened, [])

    def test_custom_mode_still_opens_output_folder(self) -> None:
        WorkspacePage._open_output_folder(self._workspace("custom"))
        self.assertEqual(self.revealed, [])
        self.assertEqual(self.opened, [self.root / "out"])


if __name__ == "__main__":
    unittest.main()