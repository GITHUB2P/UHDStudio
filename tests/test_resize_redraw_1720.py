"""Regression tests for 1.7.20: smooth window dragging without Tk repaint storm.

Tk registers its ``TkTopLevel`` and ``TkChild`` window classes with
``CS_HREDRAW | CS_VREDRAW``.  On Windows a single top-level resize then
invalidates every visible native child window, which made dragging a window
edge repaint hundreds of unchanged widgets per frame.  The app clears those
two class flags for its own process at startup.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from vosr2_studio import __version__  # noqa: E402
from vosr2_studio.ui.winui import disable_tk_class_resize_redraw  # noqa: E402


class ResizeRedrawSourceTests(unittest.TestCase):
    def _read(self, relative: str) -> str:
        return (ROOT / relative).read_text(encoding="utf-8")

    def test_version_and_release_note(self) -> None:
        self.assertEqual(__version__, "1.7.20")
        self.assertIn("**v1.7.20**", self._read("README.md"))
        iss = self._read("installer/VOSR2Studio.iss")
        vinfo = self._read("tools/version_info.txt")
        self.assertIn('MyAppVersion "1.7.20"', iss)
        self.assertIn("OutputBaseFilename=VOSR2Studio-Setup-1.7.20", iss)
        self.assertIn("StringStruct('FileVersion', '1.7.20.0')", vinfo)

    def test_startup_clears_tk_class_redraw_flags(self) -> None:
        app = self._read("src/vosr2_studio/ui/app.py")
        winui = self._read("src/vosr2_studio/ui/winui.py")
        self.assertIn("disable_tk_class_resize_redraw", app)
        self.assertIn("disable_tk_class_resize_redraw(self)", app)
        self.assertIn("GCL_STYLE = -26", winui)
        self.assertIn("CS_HREDRAW = 0x0002", winui)
        self.assertIn("CS_VREDRAW = 0x0001", winui)
        self.assertIn("GetClassLongPtrW", winui)
        self.assertIn("SetClassLongPtrW", winui)
        self.assertIn("~(CS_HREDRAW | CS_VREDRAW)", winui)


class ResizeRedrawPlatformTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows-only Tk class styles")
    def test_clears_both_tk_window_classes(self) -> None:
        try:
            import ctypes
            import tkinter as tk
            from ctypes import wintypes

            root = tk.Tk()
        except Exception as exc:  # pragma: no cover - needs a display
            self.skipTest(f"Tk display unavailable: {exc}")
        try:
            user32 = ctypes.windll.user32
            user32.GetClassLongPtrW.restype = ctypes.c_ssize_t
            user32.GetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
            client = int(root.winfo_id())
            frame = int(user32.GetAncestor(client, 2) or client)
            self.assertTrue(disable_tk_class_resize_redraw(root))
            for hwnd in {client, frame}:
                style = int(user32.GetClassLongPtrW(hwnd, -26))
                self.assertEqual(style & 0x3, 0)
            # Repeat calls are harmless and keep the flags clear.
            self.assertFalse(disable_tk_class_resize_redraw(root))
            self.assertEqual(int(user32.GetClassLongPtrW(client, -26)) & 0x3, 0)
        finally:
            root.destroy()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()