"""Theme-aware dropdown used by every :class:`CTkOptionMenu` in the app.

CustomTkinter's option menu pops a native ``tk.Menu``. Two things about it do not
survive a dark palette: the label colour is resolved from the built-in light
theme, so on the 墨青 palette the entries are dark grey on a dark card, and
Windows paints a white hairline around the native popup. Both are visible as
soon as the settings page is opened in dark mode.

The popup here is an ``overrideredirect`` toplevel built from the regular CTk
widgets instead, so the list uses the same card colour, hairline border, hover
fill and selected fill as every other control. ``ThemedOptionMenu`` only swaps
the popup out; the button itself stays a stock ``CTkOptionMenu``.
"""

from __future__ import annotations

import tkinter as tk
from typing import Any, Callable, List, Optional, Sequence

import customtkinter as ctk

from .theme import BORDER_STRONG, CARD, HOVER, SELECT_FILL, SELECT_HOVER, SELECT_TEXT, TEXT, font

_ROW_HEIGHT = 34
_PAD = 6
_MIN_WIDTH = 200


class Dropdown(tk.Toplevel):
    """A small borderless window holding one row per option."""

    def __init__(
        self,
        anchor: tk.Misc,
        values: Sequence[str],
        on_pick: Callable[[str], None],
        current: Optional[str] = None,
    ) -> None:
        super().__init__(anchor.winfo_toplevel())
        self.withdraw()
        self.overrideredirect(True)
        self.configure(bg=CARD)
        try:
            self.attributes("-topmost", True)
        except tk.TclError:
            pass

        self._on_pick = on_pick
        self._done = False

        frame = ctk.CTkFrame(
            self,
            fg_color=CARD,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_STRONG,
        )
        frame.pack(fill="both", expand=True)

        last = len(values) - 1
        for index, value in enumerate(values):
            active = value == current
            row = ctk.CTkButton(
                frame,
                text=value,
                anchor="w",
                height=_ROW_HEIGHT - 6,
                corner_radius=8,
                fg_color=SELECT_FILL if active else "transparent",
                hover_color=SELECT_HOVER if active else HOVER,
                text_color=SELECT_TEXT if active else TEXT,
                font=font(12),
                command=lambda picked=value: self._pick(picked),
            )
            row.pack(
                fill="x",
                padx=_PAD,
                pady=(_PAD if index == 0 else 0, _PAD if index == last else 0),
            )

        width = max(anchor.winfo_width(), _MIN_WIDTH)
        height = _ROW_HEIGHT * len(values) + _PAD * 2
        x = anchor.winfo_rootx()
        y = anchor.winfo_rooty() + anchor.winfo_height() + 4
        # Flip above the button when the list would run off the bottom edge.
        if y + height > self.winfo_screenheight() - 8:
            y = max(4, anchor.winfo_rooty() - height - 4)
        self.geometry(f"{width}x{height}+{x}+{y}")

        self.deiconify()
        self.lift()
        try:
            self.grab_set()
        except tk.TclError:
            pass
        self.bind("<Escape>", lambda _event: self.close())
        self.bind("<Button-1>", self._maybe_dismiss, add="+")
        # No <FocusOut> close: the click that opens the list hands focus back to
        # the main window as the button is released, which would close the popup
        # the instant it appears. Outside clicks are caught through the grab.
        try:
            self.focus_force()
        except tk.TclError:
            pass

    # -- behaviour -----------------------------------------------------------
    def _pick(self, value: str) -> None:
        callback = self._on_pick
        self.close()
        callback(value)

    def close(self) -> None:
        if self._done:
            return
        self._done = True
        try:
            self.grab_release()
        except tk.TclError:
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass

    def _maybe_dismiss(self, event: tk.Event) -> None:
        if self._done:
            return
        try:
            inside = self.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            inside = None
        if inside is None or not str(inside).startswith(str(self)):
            self.close()


class ThemedOptionMenu(ctk.CTkOptionMenu):
    """``CTkOptionMenu`` whose popup is :class:`Dropdown` instead of ``tk.Menu``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._themed_popup: Optional[Dropdown] = None

    def _clicked(self, event: Any = 0) -> None:  # noqa: D401 - CTk hook
        if self._state is tk.DISABLED or not self._values:
            return
        popup = self._themed_popup
        if popup is not None and not popup._done and popup.winfo_exists():
            popup.close()
            return
        self._themed_popup = Dropdown(
            self, list(self._values), self._dropdown_callback, current=self._current_value
        )

    def destroy(self) -> None:
        popup = getattr(self, "_themed_popup", None)
        if popup is not None:
            popup.close()
        super().destroy()