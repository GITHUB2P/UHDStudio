"""Runtime tweaks for CustomTkinter internals.

CustomTkinter re-flushes the whole Tk event queue every time a scrollbar or an
option menu repaints (``self._canvas.update_idletasks()`` inside ``_draw``).
On a 1300x840 window with hundreds of widgets that turns one dropdown repaint
into a synchronous full-app layout pass, which is what makes the UI feel sticky
on slower machines: a single page build can spend seconds in those flushes.

Tk repaints on its own idle cycle anyway, so the forced flush is dropped here.
Nothing visual changes - we only stop forcing a synchronous redraw.
"""

from __future__ import annotations

import customtkinter  # noqa: F401  (ensures the package is importable first)

_PATCHED = False


def _skip_forced_flush(cls) -> None:
    original = cls._draw
    if getattr(original, "_uhdstudio_patched", False):
        return

    def _draw(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        canvas = getattr(self, "_canvas", None)
        if canvas is None:
            return original(self, *args, **kwargs)
        real = canvas.update_idletasks
        canvas.update_idletasks = lambda *a, **k: None  # type: ignore[assignment]
        try:
            return original(self, *args, **kwargs)
        finally:
            canvas.update_idletasks = real  # type: ignore[assignment]

    _draw._uhdstudio_patched = True  # type: ignore[attr-defined]
    cls._draw = _draw


def install() -> None:
    global _PATCHED
    if _PATCHED:
        return
    try:
        from customtkinter.windows.widgets import ctk_optionmenu, ctk_scrollbar

        _skip_forced_flush(ctk_scrollbar.CTkScrollbar)
        _skip_forced_flush(ctk_optionmenu.CTkOptionMenu)
        _PATCHED = True
    except Exception:  # pragma: no cover - never break the app over a tweak
        _PATCHED = False