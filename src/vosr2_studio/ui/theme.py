"""Visual identity: palette, typography and asset lookup.

Two palettes live here: the default light scheme modelled on the Doubao desktop
client (white surfaces, hairlines, one strong blue accent) and a dark scheme
taken from the app's own dark screenshot - near-black navy surfaces, layered
panels and a mint accent with a deep-teal selection fill.

The active palette is resolved once at import time from ``theme`` in
config.json (or the ``VOSR2_STUDIO_THEME`` environment variable), because Tk
cannot repaint a live widget tree: switching the theme in Settings writes the
file and asks the user to reopen the app. Every colour used anywhere in the UI
is a module-level name from this file, so neither palette leaves inline hex
codes behind.
"""

from __future__ import annotations

import json
import os
import sys
import tkinter
from pathlib import Path
from typing import Dict, Tuple

import customtkinter as ctk


LIGHT: Dict[str, str] = {
    "BG": "#F4F5F7",
    "SIDEBAR": "#F0F1F4",
    "CARD": "#FFFFFF",
    "CARD_ALT": "#F7F8FA",
    "CANVAS_BG": "#F1F2F4",
    "INSET": "#F2F3F5",
    "BORDER": "#E3E6EC",
    "BORDER_SOFT": "#EEF0F3",
    "BORDER_STRONG": "#E4E7EC",
    "ACCENT": "#3B62F6",
    "ACCENT_HOVER": "#2C50E0",
    "ACCENT_DIM": "#E9EEFE",
    "ACCENT_DARK": "#FFFFFF",
    "ACCENT_ALT": "#4F5FE8",
    "SELECT_FILL": "#E4EAFE",
    "SELECT_HOVER": "#DCE5FE",
    "SELECT_TEXT": "#3B62F6",
    "INDIGO": "#6C5CE7",
    "TEXT": "#15181D",
    "TEXT_2": "#3C4654",
    "MUTED": "#66707D",
    "DIM": "#9AA3B0",
    "SUCCESS": "#0FA968",
    "SUCCESS_SOFT": "#E9F8F1",
    "SUCCESS_LINE": "#B7E8CE",
    "WARNING": "#E8830B",
    "WARNING_SOFT": "#FFF5E6",
    "WARNING_LINE": "#F6D5A6",
    "DANGER": "#E5484D",
    "DANGER_DIM": "#FDECEC",
    "DANGER_SOFT": "#FDECEC",
    "DANGER_LINE": "#F5C2C4",
    "INFO_SOFT": "#EDF1FE",
    "INFO_LINE": "#CBD8FB",
    "INFO_TEXT": "#3F5BD8",
    "HOVER": "#E9EDF3",
    "HOVER_2": "#EEF0F3",
    "HOVER_STRONG": "#D8DEE9",
    "NAV_HOVER": "#E7EAF0",
    "SCROLL": "#F2F3F5",
    "SCROLL_HOVER": "#C9CFDA",
    "EMPTY_ICON": "#F2F3F5",
    "ROW_RUNNING": "#F2F3F5",
    "AMBER_TEXT": "#D97706",
    "MAGENTA_TEXT": "#C026D3",
    "DIVIDER": "#FFFFFF",
}

DARK: Dict[str, str] = {
    "BG": "#080E1B",
    "SIDEBAR": "#0B1323",
    "CARD": "#101A2D",
    "CARD_ALT": "#0C1526",
    "CANVAS_BG": "#0B1524",
    "INSET": "#16233A",
    "BORDER": "#1D2C45",
    "BORDER_SOFT": "#1B2C45",
    "BORDER_STRONG": "#24354F",
    "ACCENT": "#3BC675",
    "ACCENT_HOVER": "#34B76B",
    "ACCENT_DIM": "#153C3B",
    "ACCENT_DARK": "#062018",
    "ACCENT_ALT": "#4BD2AE",
    "SELECT_FILL": "#153C3B",
    "SELECT_HOVER": "#1A4A48",
    "SELECT_TEXT": "#6FE7B4",
    "INDIGO": "#8F7CF2",
    "TEXT": "#E8F2F5",
    "TEXT_2": "#C3D2DA",
    "MUTED": "#8CA1AD",
    "DIM": "#7B8E9F",
    "SUCCESS": "#3ED598",
    "SUCCESS_SOFT": "#0F3329",
    "SUCCESS_LINE": "#1E5A46",
    "WARNING": "#F2B25C",
    "WARNING_SOFT": "#2E2411",
    "WARNING_LINE": "#55411F",
    "DANGER": "#FF6F6F",
    "DANGER_DIM": "#33161A",
    "DANGER_SOFT": "#33161A",
    "DANGER_LINE": "#5E2C31",
    "INFO_SOFT": "#102E31",
    "INFO_LINE": "#1D4A4C",
    "INFO_TEXT": "#5FD9C4",
    "HOVER": "#1A2A44",
    "HOVER_2": "#16233A",
    "HOVER_STRONG": "#22344F",
    "NAV_HOVER": "#16253C",
    "SCROLL": "#16243A",
    "SCROLL_HOVER": "#24354F",
    "EMPTY_ICON": "#1A2740",
    "ROW_RUNNING": "#22405C",
    "AMBER_TEXT": "#F2B75E",
    "MAGENTA_TEXT": "#E48CF0",
    "DIVIDER": "#E8F2F5",
}

PALETTES = {"light": LIGHT, "dark": DARK}
THEME_LABELS = {"light": "浅色 · 云白", "dark": "深色 · 墨青"}
LABEL_TO_THEME = {label: key for key, label in THEME_LABELS.items()}


def _stored_theme() -> str:
    """Read the saved theme straight from config.json.

    config.py imports this module, so it cannot be imported back here; the
    file is read directly instead. Any problem falls back to the light theme.
    """
    try:
        home = os.environ.get("VOSR2_STUDIO_HOME")
        if home:
            base = Path(home)
        else:
            base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "VOSR2Studio"
        data = json.loads((base / "config.json").read_text(encoding="utf-8-sig"))
        name = data.get("theme")
    except Exception:
        name = None
    return name if name in PALETTES else "light"


THEME_NAME = os.environ.get("VOSR2_STUDIO_THEME") or _stored_theme()
if THEME_NAME not in PALETTES:
    THEME_NAME = "light"
DARK_MODE = THEME_NAME == "dark"

globals().update(PALETTES[THEME_NAME])

FONT_FAMILY = "Microsoft YaHei UI"

# CustomTkinter allocates one Tk font object per widget. Windows destroys those
# font handles slowly on some machines, and every rebuild of a list used to
# create hundreds of them. Sharing one font object per (family, size, weight)
# keeps widget teardown cheap without changing a single pixel.
_FONT_CACHE: Dict[Tuple[int, str, int, str], ctk.CTkFont] = {}


def _root_token() -> int:
    root = tkinter._default_root
    if root is None:
        return 0
    return id(root)


# Every piece of text in the UI resolves its size through font(), so one step
# here lifts the whole type scale: 10 px body copy becomes 11 px, 11 -> 12,
# 12 -> 13. Display sizes (the big stat numbers and the brand mark) are left
# alone so fixed-height blocks keep their proportions.
FONT_STEP = 1
_FONT_STEP_MAX = 26


def type_size(size: int) -> int:
    size = int(size)
    return size + FONT_STEP if 8 <= size <= _FONT_STEP_MAX else size


def font(size: int = 13, weight: str = "normal", family: str = FONT_FAMILY) -> ctk.CTkFont:
    size = type_size(size)
    key = (_root_token(), family, int(size), weight)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        try:
            cached.actual("size")
        except Exception:
            cached = None
        if cached is not None:
            return cached
    cached = ctk.CTkFont(family=family, size=size, weight=weight)
    _FONT_CACHE[key] = cached
    return cached


def mono_font(size: int = 12, weight: str = "normal") -> ctk.CTkFont:
    return font(size, weight, family="Cascadia Mono")


def resource_path(name: str) -> Path:
    """Find a bundled asset both in development and in a PyInstaller build."""
    candidates = []
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        candidates.extend([base / "assets" / name, Path(sys.executable).parent / "assets" / name])
    here = Path(__file__).resolve()
    candidates.extend(
        [
            here.parents[3] / "assets" / name,
            here.parents[2] / "assets" / name,
            Path.cwd() / "assets" / name,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def contrast_text(hex_color: str) -> str:
    return ACCENT_DARK if hex_color.upper() == ACCENT.upper() else TEXT