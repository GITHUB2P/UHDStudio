"""1.7.13/1.7.14: UHDStudio naming, smooth page switch, stable wheel zoom."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vosr2_studio import __version__  # noqa: E402
from vosr2_studio.ui.app import VOSR2Studio  # noqa: E402
from vosr2_studio.ui.preview import ComparePreview  # noqa: E402


class UhdStudioNamingTests(unittest.TestCase):
    def test_version_is_1714(self) -> None:
        self.assertEqual(__version__, "1.7.20")

    def test_build_script_and_installer_use_uhdstudio(self) -> None:
        build = (ROOT / "build.ps1").read_text(encoding="utf-8")
        iss = (ROOT / "installer" / "VOSR2Studio.iss").read_text(encoding="utf-8")
        vinfo = (ROOT / "tools" / "version_info.txt").read_text(encoding="utf-8")
        self.assertIn('"--name", "UHDStudio"', build)
        self.assertIn(r'$dist\UHDStudio.exe', build)
        self.assertIn('Join-Path $DistDir "UHDStudio"', build)
        self.assertNotIn('Join-Path $DistDir "VOSR2Studio"', build)
        self.assertIn('#define MyAppExeName "UHDStudio.exe"', iss)
        self.assertIn(r"DefaultDirName={localappdata}\Programs\UHDStudio", iss)
        self.assertIn(r'Source: "..\dist\UHDStudio\*"', iss)
        self.assertIn("OutputBaseFilename=VOSR2Studio-Setup-1.7.20", iss)
        self.assertIn("'OriginalFilename', 'UHDStudio.exe'", vinfo)
        self.assertIn("'FileVersion', '1.7.20.0'", vinfo)


class NavigationSwapTests(unittest.TestCase):
    def _build_app(self, cold: bool):
        ops: list[tuple[str, str]] = []

        class FakePage:
            def __init__(self, name: str) -> None:
                self.name = name
                self.visible = True

            def tkraise(self) -> None:
                ops.append((self.name, "raise"))

            def place_forget(self) -> None:
                self.visible = False
                ops.append((self.name, "forget"))

        app = VOSR2Studio.__new__(VOSR2Studio)
        app._closing = False
        app.current_page = "workspace"
        app._host_w = 1000
        app._host_h = 700
        app._nav_buttons = {}
        app._loading_hint = None
        app.page_host = SimpleNamespace(winfo_width=lambda: 1000, winfo_height=lambda: 700)
        old = FakePage("workspace")
        app.pages = {"workspace": old}
        if not cold:
            app.pages["models"] = FakePage("models")
        new_page = FakePage("models")

        hints: list[str] = []
        app._show_loading_hint = lambda target="": hints.append(("show", target))
        app._hide_loading_hint = lambda: hints.append(("hide", ""))

        def fake_page_for(name: str, *, show_hint: bool = True):
            ops.append((name, f"build:{show_hint}"))
            # The outgoing page must still be on screen while building.
            assert old.visible, "previous page was hidden before the cold build finished"
            return new_page

        app._page_for = fake_page_for
        app._place_abs = lambda page, w, h, pad: ops.append((page.name, "place"))
        app._page_pad = lambda name: (0, 0, 0, 0)

        def fake_refresh(name: str) -> None:
            ops.append((name, "refresh"))
            assert old.visible, "outgoing page should still cover the incoming page during refresh"

        app._refresh_page = fake_refresh
        return app, old, new_page, ops, hints

    def test_cold_navigate_builds_and_refreshes_before_atomic_swap(self) -> None:
        app, old, new_page, ops, hints = self._build_app(cold=True)
        app.navigate("models")
        self.assertEqual(hints, [("show", "models"), ("hide", "")])
        self.assertIn(("models", "build:False"), ops)
        self.assertTrue(new_page.visible)
        self.assertFalse(old.visible)
        self.assertEqual(app.current_page, "models")
        # Reveal happens in one order: refresh first, then raise new, then drop old.
        self.assertLess(ops.index(("models", "refresh")), ops.index(("models", "raise")))
        self.assertLess(ops.index(("models", "raise")), ops.index(("workspace", "forget")))
        # The outgoing page is raised over the incoming page while refreshing.
        self.assertLess(ops.index(("workspace", "raise")), ops.index(("models", "refresh")))

    def test_warm_navigate_uses_no_loading_pill(self) -> None:
        app, old, new_page, ops, hints = self._build_app(cold=False)
        app.navigate("models")
        self.assertEqual(hints, [])
        self.assertFalse(old.visible)
        self.assertTrue(new_page.visible)
        self.assertNotIn(("models", "build:True"), ops)


class WheelZoomStabilityTests(unittest.TestCase):
    CANVAS_W = 754
    CANVAS_H = 766

    def _make_preview(self):
        preview = ComparePreview.__new__(ComparePreview)
        preview.original = SimpleNamespace(size=(1200, 800))
        preview.result = None
        preview.zoom = 1.0
        preview.center_x = 0.5
        preview.center_y = 0.5
        preview.split = 0.5
        preview.canvas = SimpleNamespace(
            winfo_width=lambda: self.CANVAS_W,
            winfo_height=lambda: self.CANVAS_H,
        )
        preview._refresh_zoom_controls = lambda: None
        preview._schedule_redraw = lambda: None
        return preview

    def _point_under(self, preview, ax: int, ay: int):
        _size, (img_x, img_y, dw, dh), (sx, sy, sw, sh) = preview._compute_geometry(
            self.CANVAS_W, self.CANVAS_H
        )
        return (
            sx + (ax - img_x) / max(1, dw) * sw,
            sy + (ay - img_y) / max(1, dh) * sh,
        )

    def test_anchored_zoom_keeps_point_under_cursor_fixed(self) -> None:
        preview = self._make_preview()
        ax, ay = 467, 291
        # The freshly fitted view is centred; the first notch only differs by
        # sub-pixel destination rounding.
        start = self._point_under(preview, ax, ay)
        preview.zoom_in((ax, ay))
        # A vertically fitting axis must NOT snap back to 0.5 mid-zoom.
        self.assertNotAlmostEqual(preview.center_y, 0.5, places=3)
        first = self._point_under(preview, ax, ay)
        self.assertLess(abs(first[0] - start[0]), 0.05)
        self.assertLess(abs(first[1] - start[1]), 3.0)
        for _ in range(5):
            preview.zoom_in((ax, ay))
            point = self._point_under(preview, ax, ay)
            self.assertAlmostEqual(point[0], first[0], places=1)
            self.assertAlmostEqual(point[1], first[1], places=1)
        for _ in range(3):
            preview.zoom_out((ax, ay))
            point = self._point_under(preview, ax, ay)
            self.assertAlmostEqual(point[0], first[0], places=1)
            self.assertAlmostEqual(point[1], first[1], places=1)

    def test_zoom_out_to_fit_recentres(self) -> None:
        preview = self._make_preview()
        preview.zoom_in((467, 291))
        preview.zoom_in((467, 291))
        preview.zoom_out((467, 291))
        preview.zoom_out((467, 291))
        self.assertEqual(preview.zoom, 1.0)
        self.assertEqual((preview.center_x, preview.center_y), (0.5, 0.5))


class HeaderLayoutStabilityTests(unittest.TestCase):
    """The header and zoom bar must keep a constant height while zooming.

    CustomTkinter's small zoom buttons briefly request 2 px less height when
    their state is refreshed. That used to shrink the header for one idle
    frame, resizing the canvas (Configure -> debounce -> delayed, skipped
    redraws), which is what made wheel zoom visibly jitter.
    """

    def test_header_zoom_bar_and_canvas_heights_stay_fixed(self) -> None:
        try:
            import customtkinter as ctk

            root = ctk.CTk()
        except Exception as exc:  # pragma: no cover - needs a display
            self.skipTest(f"Tk display unavailable: {exc}")
        try:
            root.geometry("900x700")
            preview = ComparePreview(root, lambda: None)
            preview.pack(fill="both", expand=True)
            preview.original = Image.new("RGB", (400, 300))
            preview.result = Image.new("RGB", (800, 600))
            preview._hide_empty()
            root.update()

            bar = preview.grid_slaves(row=0, column=0)[0]
            bar_h = bar.winfo_height()
            zoom_h = preview.zoom_bar.winfo_height()
            canvas_h = preview.canvas.winfo_height()
            self.assertGreater(zoom_h, 20)

            for zoom in (1.5, 2.0, 3.0, 4.0, 2.0, 1.5, 1.0):
                preview.zoom = zoom
                preview._refresh_zoom_controls()
                # Pump several idle frames across the button-redraw window.
                for _ in range(4):
                    root.update_idletasks()
                    time.sleep(0.008)
                    root.update()
                self.assertEqual(
                    preview.grid_slaves(row=0, column=0)[0].winfo_height(), bar_h
                )
                self.assertEqual(preview.zoom_bar.winfo_height(), zoom_h)
                self.assertEqual(preview.canvas.winfo_height(), canvas_h)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()