"""Small reusable UI primitives."""

from __future__ import annotations

import tkinter as tk
from typing import Any, Callable, Optional

import customtkinter as ctk

from .theme import (
    ACCENT,
    ACCENT_DARK,
    ACCENT_DIM,
    ACCENT_HOVER,
    BG,
    BORDER,
    BORDER_SOFT,
    CARD,
    CARD_ALT,
    DANGER,
    DIM,
    font,
    HOVER,
    INSET,
    MUTED,
    TEXT,
    TEXT_2,
)


def _color_value(value: Any) -> Optional[str]:
    if isinstance(value, (tuple, list)):
        if not value:
            return None
        try:
            index = 1 if ctk.get_appearance_mode() == "Dark" else 0
        except Exception:
            index = 0
        value = value[index] if index < len(value) else value[0]
    if isinstance(value, str) and value and value.lower() != "transparent":
        return value
    return None


def resolve_bg(master: Any) -> str:
    """Best-effort background colour of a container, used by flat frames."""
    node = master
    for _ in range(8):
        if node is None:
            break
        if isinstance(node, tk.Widget):
            for key in ("fg_color", "bg"):
                try:
                    color = _color_value(node.cget(key))
                except Exception:
                    continue
                if color:
                    return color
        node = getattr(node, "master", None)
    return BG


class FlatFrame(tk.Frame):
    """A transparent-looking layout container backed by a plain Tk frame.

    CustomTkinter frames are real windows that allocate a canvas each. This app
    nests dozens of invisible containers per page; plain Tk frames look exactly
    the same (they inherit the parent colour) but are an order of magnitude
    cheaper to create, lay out and destroy on Windows.

    Passing ``border_width``/``border_color`` draws a one-pixel hairline with
    Tk's own highlight ring, which costs nothing compared with the canvas a
    rounded CustomTkinter border needs.
    """

    def __init__(self, master: Any, fg_color: Any = "transparent", corner_radius: int = 0,
                 border_width: int = 0, border_color: Any = None, **kwargs: Any) -> None:
        color = _color_value(fg_color) or resolve_bg(master)
        line = _color_value(border_color)
        thickness = 1 if (border_width and line) else 0
        super().__init__(
            master,
            bg=color,
            bd=0,
            highlightthickness=thickness,
            highlightbackground=line or color,
            highlightcolor=line or color,
            **kwargs,
        )
        self._flat_bg = color
        self._flat_line = line or color

    # Keep the CustomTkinter call signature working for existing call sites.
    def configure(self, require_redraw: bool = False, **kwargs: Any) -> Any:  # type: ignore[override]
        color = _color_value(kwargs.pop("fg_color", None))
        kwargs.pop("corner_radius", None)
        border_width = kwargs.pop("border_width", None)
        border_color = _color_value(kwargs.pop("border_color", None))
        if color:
            self._flat_bg = color
            kwargs["bg"] = color
        if border_width or border_color:
            self._flat_line = border_color or self._flat_line
            super().configure(highlightthickness=1, highlightbackground=self._flat_line)
        return super().configure(**kwargs)

    config = configure


class Label(tk.Label):
    """Plain Tk label that accepts the CustomTkinter colour keywords.

    Text labels are the most numerous widget in this UI. A CustomTkinter label
    owns a canvas and repaints itself through Pillow on every resize, which is
    pure overhead for a piece of static text - and on Windows each of those
    canvases is an extra native window. A plain label looks identical when it
    simply paints the parent colour behind the text.
    """

    def __init__(self, master: Any, *, text_color: str = TEXT, bg: Optional[str] = None,
                 fg_color: Any = "transparent", corner_radius: int = 0, **kwargs: Any) -> None:
        background = _color_value(fg_color) or bg or resolve_bg(master)
        self._label_font = kwargs.get("font")
        if "pady" not in kwargs and "wraplength" not in kwargs:
            # CustomTkinter labels always request 28 px of height; match that so
            # rows built around them keep exactly the same spacing.
            try:
                linespace = int(self._label_font.metrics("linespace"))
            except Exception:
                linespace = 16
            kwargs["pady"] = max(0, (max(28, linespace) - linespace) // 2)
        super().__init__(master, bg=background, fg=text_color, bd=0, highlightthickness=0, **kwargs)
        self._text_color = text_color
        self._bg_color = background

    def configure(self, require_redraw: bool = False, **kwargs: Any) -> Any:  # type: ignore[override]
        if "text_color" in kwargs:
            self._text_color = kwargs.pop("text_color")
            kwargs["fg"] = self._text_color
        color = _color_value(kwargs.pop("fg_color", None))
        if color:
            self._bg_color = color
            kwargs["bg"] = color
        kwargs.pop("corner_radius", None)
        kwargs.pop("border_width", None)
        kwargs.pop("border_color", None)
        return super().configure(**kwargs)

    config = configure


def card(master: Any, **kwargs: Any) -> FlatFrame:
    """A flat white panel with a hairline frame.

    The old implementation was a rounded CustomTkinter frame, i.e. one native
    window plus one canvas per card, and roughly 4.5 ms to create on machines
    where window creation is slow. A plain frame with a 1 px highlight ring
    draws the same border for a fraction of the cost.
    """
    options = dict(
        fg_color=kwargs.pop("fg_color", CARD),
        border_width=kwargs.pop("border_width", 1),
        border_color=kwargs.pop("border_color", BORDER),
        corner_radius=0,
    )
    options.update(kwargs)
    return FlatFrame(master, **options)


def flat(master: Any, **kwargs: Any) -> FlatFrame:
    options = dict(fg_color="transparent", corner_radius=0)
    options.update(kwargs)
    return FlatFrame(master, **options)


def label(
    master: Any,
    text: str = "",
    *,
    size: int = 13,
    weight: str = "normal",
    color: str = TEXT,
    **kwargs: Any,
) -> Any:
    # Labels that need a filled or fixed-height box (status chips, pills) keep
    # the CustomTkinter implementation; everything else uses the cheap one.
    needs_box = any(key in kwargs for key in ("fg_color", "corner_radius", "height"))
    options = dict(text=text, font=font(size, weight), text_color=color)
    options.update(kwargs)
    if needs_box:
        return ctk.CTkLabel(master, **options)
    options.pop("text_color", None)
    return Label(master, text_color=color, **options)


def pill(
    master: Any,
    text: str,
    *,
    fg_color: str = INSET,
    text_color: str = MUTED,
    size: int = 11,
    height: int = 26,
    **kwargs: Any,
) -> ctk.CTkLabel:
    return ctk.CTkLabel(
        master,
        text=text,
        fg_color=fg_color,
        text_color=text_color,
        font=font(size, "bold"),
        corner_radius=height // 2,
        height=height,
        padx=0,
        **kwargs,
    )


def primary_button(
    master: Any,
    text: str,
    command: Optional[Callable[[], Any]] = None,
    *,
    height: int = 46,
    width: int = 140,
    **kwargs: Any,
) -> ctk.CTkButton:
    options = dict(
        text=text,
        command=command,
        height=height,
        width=width,
        corner_radius=16,
        border_width=0,
        fg_color=ACCENT,
        hover_color=ACCENT_HOVER,
        text_color=ACCENT_DARK,
        font=font(14, "bold"),
    )
    options.update(kwargs)
    return ctk.CTkButton(master, **options)


def secondary_button(
    master: Any,
    text: str,
    command: Optional[Callable[[], Any]] = None,
    *,
    height: int = 36,
    width: int = 120,
    **kwargs: Any,
) -> ctk.CTkButton:
    options = dict(
        text=text,
        command=command,
        height=height,
        width=width,
        corner_radius=14,
        border_width=1,
        fg_color=INSET,
        hover_color=HOVER,
        border_color=BORDER,
        text_color=TEXT_2,
        font=font(12, "bold"),
    )
    options.update(kwargs)
    return ctk.CTkButton(master, **options)


def ghost_button(
    master: Any,
    text: str,
    command: Optional[Callable[[], Any]] = None,
    *,
    height: int = 30,
    **kwargs: Any,
) -> ctk.CTkButton:
    options = dict(
        text=text,
        command=command,
        height=height,
        fg_color="transparent",
        hover_color=INSET,
        text_color=MUTED,
        border_width=0,
        font=font(12),
        corner_radius=12,
    )
    options.update(kwargs)
    return ctk.CTkButton(master, **options)


def hline(master: Any, *, color: str = BORDER_SOFT, height: int = 1) -> tk.Frame:
    return tk.Frame(master, height=height, bg=color, bd=0, highlightthickness=0)


def toggle_pill(
    master: Any,
    text: str,
    command: Optional[Callable[[], Any]] = None,
    *,
    active: bool = False,
    width: int = 70,
    height: int = 34,
    active_color: str = ACCENT,
    **kwargs: Any,
) -> ctk.CTkButton:
    return ctk.CTkButton(
        master,
        text=text,
        command=command,
        width=width,
        height=height,
        corner_radius=14,
        border_width=1,
        fg_color=ACCENT_DIM if active else CARD_ALT,
        hover_color=HOVER if active else INSET,
        border_color=active_color if active else BORDER_SOFT,
        text_color=ACCENT if active else MUTED,
        font=font(12, "bold" if active else "normal"),
        **kwargs,
    )

