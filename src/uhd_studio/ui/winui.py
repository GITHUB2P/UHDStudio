"""Windows 11 (WinUI 3) window treatment for the Tk toplevel.

A Tk window is a plain Win32 window, so it inherits the legacy frame: square
corners, a dark 1 px outline and a caption that ignores the app palette. WinUI 3
apps get their chrome from the Desktop Window Manager instead: rounded corners,
a hairline border in the app accent, a Mica backdrop behind the caption and a
caption text colour that follows the theme.

Those are all published DWM attributes, so the same window can be given the same
treatment without leaving Tk. The attributes only exist from Windows 11 22000
onwards; every call is best effort and silently ignored on older systems.
"""

from __future__ import annotations

import sys
from typing import Any

from .theme import BORDER, CARD_ALT, DARK_MODE, TEXT

# dwmapi.h
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_BORDER_COLOR = 34
DWMWA_CAPTION_COLOR = 35
DWMWA_TEXT_COLOR = 36
DWMWA_SYSTEMBACKDROP_TYPE = 38

# GetClassLongPtr/SetClassLongPtr index (winuser.h) and window-class styles.
GCL_STYLE = -26
CS_VREDRAW = 0x0001
CS_HREDRAW = 0x0002

# DWMWCP_* / DWMSBT_*
DWMWCP_ROUND = 2
DWMSBT_MAINWINDOW = 2  # Mica


def _colorref(color: str) -> int:
    """COLORREF is 0x00BBGGRR."""
    value = color.lstrip("#")
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return (blue << 16) | (green << 8) | red


def apply_winui_chrome(root: Any, *, backdrop: bool = True) -> bool:
    """Give the toplevel the Windows 11 / WinUI 3 window chrome.

    Returns True when at least the corner preference was accepted, so callers
    can log or re-apply later. Safe to call repeatedly.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        dwm = ctypes.windll.dwmapi
        client = wintypes.HWND(root.winfo_id())
        # Tk's own HWND is a child of the real top-level window; DWM only paints
        # the caption of the root, so walk up before touching the frame.
        user32 = ctypes.windll.user32
        root_hwnd = wintypes.HWND(user32.GetAncestor(client, 2))  # GA_ROOT
        hwnd = root_hwnd if root_hwnd.value else client

        def put(attribute: int, value: int) -> int:
            data = ctypes.c_int(value)
            try:
                return int(dwm.DwmSetWindowAttribute(
                    hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data)
                ))
            except Exception:
                return -1

        ok = put(DWMWA_USE_IMMERSIVE_DARK_MODE, 1 if DARK_MODE else 0) == 0
        ok = (put(DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND) == 0) or ok
        put(DWMWA_BORDER_COLOR, _colorref(BORDER))
        if backdrop:
            # Mica would sample the wallpaper through the caption, which reads
            # as a stray grey strip next to an opaque Tk client area; keep the
            # caption on our own card colour instead.
            put(DWMWA_SYSTEMBACKDROP_TYPE, 0)  # DWMSBT_AUTO / none
        # The caption must follow the palette in both themes: with the dark
        # palette an untouched caption stays white, and a light caption text
        # colour on it would be unreadable.
        put(DWMWA_CAPTION_COLOR, _colorref(CARD_ALT))
        put(DWMWA_TEXT_COLOR, _colorref(TEXT))
        return ok
    except Exception:
        return False


def disable_tk_class_resize_redraw(root: Any) -> bool:
    """Stop Windows repainting every Tk child window on each resize frame.

    Tk registers its ``TkTopLevel`` and ``TkChild`` window classes with
    ``CS_HREDRAW | CS_VREDRAW``.  Windows therefore invalidates the whole
    window hierarchy whenever an ancestor resizes, and CustomTkinter creates a
    separate native HWND for every widget: dragging a window edge repainted
    hundreds of unchanged widgets per frame (measured ~35 ms/frame vs ~16 ms).

    Clearing the two class flags only affects this process.  Tk's own layout
    and widget redraws stay intact: plain Tk widgets repaint when their own
    geometry changes, and CustomTkinter canvases redraw via <Configure>.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        long_ptr = ctypes.c_ssize_t
        user32.GetClassLongPtrW.restype = long_ptr
        user32.GetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.SetClassLongPtrW.restype = long_ptr
        user32.SetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, long_ptr]

        client = int(root.winfo_id())
        # Tk's client child is TkChild; its frame ancestor is TkTopLevel.
        root_hwnd = int(user32.GetAncestor(client, 2) or 0)  # GA_ROOT
        clear = ~(CS_HREDRAW | CS_VREDRAW)
        changed = False
        for hwnd in {client, root_hwnd}:
            if not hwnd:
                continue
            style = int(user32.GetClassLongPtrW(hwnd, GCL_STYLE))
            if style:
                user32.SetClassLongPtrW(hwnd, GCL_STYLE, style & clear)
                changed = True
        return changed
    except Exception:
        return False