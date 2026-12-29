"""Zoomable image comparison canvas with draggable split line.

Interaction
-----------
* Left-drag moves the plain vertical divider (no handle dot, just the line).
* Mouse wheel or the − / + controls zoom from fit up to 16×.
* Right-drag pans a zoomed image to inspect any corner.
* "适应" resets both zoom and pan.

Large-output handling
---------------------
4× outputs easily reach 100–200 megapixels. The previewer never keeps the
full-resolution bitmap on the canvas: it opens with JPEG draft decoding where
possible, downsamples once to a bounded working bitmap, and caches the two
rendered RGBA layers so dragging the split line or repainting is instant.
"""

from __future__ import annotations

from ..i18n import t

import re
import tkinter as tk
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import customtkinter as ctk
from PIL import Image, ImageOps, ImageTk

from .theme import (
    ACCENT,
    ACCENT_DIM,
    BORDER,
    BORDER_SOFT,
    BORDER_STRONG,
    CANVAS_BG,
    CARD,
    CARD_ALT,
    DIM,
    DIVIDER,
    font,
    FONT_FAMILY,
    HOVER,
    HOVER_2,
    INFO_LINE,
    INSET,
    MUTED,
    SELECT_FILL,
    SELECT_HOVER,
    SELECT_TEXT,
    TEXT,
    TEXT_2,
)
from .widgets import flat, label, primary_button


_PREVIEW_MAX = (4096, 4096)
_ZOOM_LEVELS: Tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Convert any Pillow mode to RGB, compositing transparency onto white."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def _exif_orientation(image: Image.Image) -> int:
    try:
        return int(image.getexif().get(274, 1) or 1)
    except Exception:
        return 1


def load_preview_image(
    path: Path | str, max_size: Tuple[int, int] = _PREVIEW_MAX
) -> Image.Image:
    """Load an image for on-screen preview, bounded to ``max_size``.

    Pillow is allowed to ask JPEG decoders for a reduced DCT scale first, so a
    100MP JPEG never materialises at full resolution. EXIF orientation and a
    transparent-to-white background are applied before the final downsample.
    """
    with Image.open(path) as opened:
        try:
            if opened.format == "JPEG":
                opened.draft("RGB", max_size)
        except Exception:
            pass
        image = ImageOps.exif_transpose(opened)
        image = _flatten_to_rgb(image)
        image.thumbnail(max_size, Image.Resampling.LANCZOS, reducing_gap=2.0)
        return image.copy()


class ComparePreview(ctk.CTkFrame):
    def __init__(self, master, on_pick: Callable[[], None]) -> None:
        super().__init__(master, fg_color="transparent")
        self.on_pick = on_pick
        self.original: Optional[Image.Image] = None
        self.result: Optional[Image.Image] = None
        self._result_label = t("成品")
        self._left_label = t("原图")
        self._mode_texts = {"before": t("原图"), "compare": t("对比"), "after": t("成品")}
        self.mode = "before"
        self.split = 0.5
        self.zoom = 1.0
        self.center_x = 0.5
        self.center_y = 0.5
        self._photo: Optional[ImageTk.PhotoImage] = None
        # Reused canvas image item; updating it in place avoids a full
        # delete-and-recreate repaint on every zoom step (which flickered on
        # Windows Tk and made wheel zooming look like it was shaking).
        self._canvas_image_id: Optional[int] = None
        # Visible image rectangle inside the canvas (x, y, width, height).
        self._image_rect: Optional[Tuple[int, int, int, int]] = None
        self._redraw_job: Optional[str] = None
        self._empty_layer: Optional[ctk.CTkFrame] = None
        self._mode_buttons: dict[str, ctk.CTkButton] = {}
        self._info_text = t("尚未选择图片")
        self._left_dragging = False
        self._panning = False
        self._pan_last: Optional[Tuple[int, int]] = None
        self._zoom_buttons: dict[str, ctk.CTkButton] = {}
        # Rendered RGBA layers keyed by geometry; makes split-line dragging and
        # repeated paints cheap even for very large source images.
        self._layer_cache: Dict[Any, Tuple[Image.Image, Tuple[int, int]]] = {}

        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self._build_topbar()
        self._build_stage()
        self._show_empty()

    # ------------------------------------------------------------------ chrome
    def _build_topbar(self) -> None:
        bar = flat(self, height=42)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        bar.grid_columnconfigure(1, weight=1)
        label(bar, t("超清画布"), size=14, weight="bold", color=TEXT).grid(
            row=0, column=0, sticky="w"
        )
        self.info_label = label(
            bar, t("尚未选择图片"), size=12, color=DIM, anchor="w"
        )
        self.info_label.grid(row=0, column=1, sticky="w", padx=(12, 8))

        # Zoom controls live in the header, so the whole stage below is picture.
        slot = flat(bar)
        slot.grid(row=0, column=2, sticky="e", padx=(0, 12))
        self._zoom_slot = slot
        self._build_zoom_bar(slot)

        modes = flat(bar)
        modes.grid(row=0, column=3, sticky="e")
        for key, text in (
            ("before", self._mode_texts["before"]),
            ("compare", self._mode_texts["compare"]),
            ("after", self._mode_texts["after"]),
        ):
            button = ctk.CTkButton(
                modes,
                text=text,
                width=60,
                height=32,
                corner_radius=12,
                border_width=2,
                fg_color=INSET,
                hover_color=HOVER_2,
                border_color=BORDER_SOFT,
                text_color=MUTED,
                font=font(12, "bold"),
                command=lambda k=key: self.set_mode(k),
            )
            button.pack(side="left", padx=(6, 0))
            self._mode_buttons[key] = button
        self._refresh_mode_buttons()
        # Lock the header's natural height: CustomTkinter's tiny zoom buttons
        # briefly request 2 px less height while their state redraws. Without
        # this lock that transient shrinks/grows the canvas itself on every
        # wheel notch (Configure -> debounce -> image hops by a pixel).
        try:
            bar.update_idletasks()
            natural_height = max(
                [child.winfo_reqheight() for child in bar.winfo_children()]
                + [self.zoom_bar.winfo_reqheight()]
            )
            bar.configure(height=natural_height)
            bar.grid_propagate(False)
        except Exception:
            pass

    def _build_zoom_bar(self, host) -> None:
        zoom_bar = ctk.CTkFrame(
            host,
            fg_color=INSET,
            corner_radius=11,
            border_width=0,
        )
        self.zoom_bar = zoom_bar
        label(zoom_bar, t("滚轮缩放"), size=10, color=DIM).pack(
            side="left", padx=(10, 5)
        )
        self._zoom_buttons["out"] = self._zoom_button(zoom_bar, "−", self.zoom_out, 26, 15)
        self.zoom_label = ctk.CTkLabel(
            zoom_bar, text=t("适应"), font=font(11, "bold"), text_color=TEXT,
            width=42, height=20, fg_color="transparent",
        )
        self.zoom_label.pack(side="left", padx=1)
        self._zoom_buttons["in"] = self._zoom_button(zoom_bar, "+", self.zoom_in, 26, 15)
        self._zoom_buttons["fit"] = self._zoom_button(zoom_bar, t("适应"), self.fit_view, 46, 11)
        self._refresh_zoom_controls()
        zoom_bar.pack_forget()
        # Freeze the bar's own size as well: the tiny buttons below can report
        # a 2 px smaller height for one idle frame when they redraw, which used
        # to make the toolbar visibly twitch with every wheel notch.
        try:
            zoom_bar.update_idletasks()
            req_w = round(zoom_bar._reverse_widget_scaling(zoom_bar.winfo_reqwidth()))
            req_h = round(zoom_bar._reverse_widget_scaling(zoom_bar.winfo_reqheight()))
            zoom_bar.configure(width=req_w, height=req_h)
            zoom_bar.pack_propagate(False)
        except Exception:
            pass

    def _build_stage(self) -> None:
        stage = ctk.CTkFrame(
            self,
            fg_color=CANVAS_BG,
            corner_radius=16,
            border_width=0,
        )
        stage.grid(row=1, column=0, sticky="nsew")
        stage.grid_rowconfigure(0, weight=1)
        stage.grid_columnconfigure(0, weight=1)
        self.stage = stage
        self.canvas = tk.Canvas(
            stage,
            bg=CANVAS_BG,
            highlightthickness=0,
            bd=0,
            cursor="arrow",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<B1-Motion>", self._on_left_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<ButtonPress-3>", self._on_pan_start)
        self.canvas.bind("<B3-Motion>", self._on_pan_motion)
        self.canvas.bind("<ButtonRelease-3>", self._on_pan_end)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)

    @staticmethod
    def _zoom_button(master, text: str, command, width: int, font_size: int) -> ctk.CTkButton:
        button = ctk.CTkButton(
            master,
            text=text,
            command=command,
            width=width,
            height=26,
            corner_radius=10,
            border_width=1,
            fg_color=CARD,
            hover_color=CARD_ALT,
            border_color=BORDER_SOFT,
            text_color=TEXT_2,
            text_color_disabled=DIM,
            font=font(font_size, "bold"),
        )
        button.pack(side="left", padx=2, pady=5)
        return button

    # --------------------------------------------------------------- empty view
    def _show_empty(self) -> None:
        self.zoom_bar.pack_forget()
        if self._empty_layer is not None:
            self._empty_layer.destroy()
        layer = ctk.CTkFrame(self.stage, fg_color=CANVAS_BG, corner_radius=14)
        layer.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._empty_layer = layer
        self.canvas.grid_remove()

        body = flat(layer)
        body.place(relx=0.5, rely=0.5, anchor="center")

        icon_canvas = tk.Canvas(
            body, width=92, height=92, bg=CANVAS_BG, highlightthickness=0
        )
        icon_canvas.pack(pady=(0, 16))
        icon_canvas.create_oval(6, 6, 86, 86, fill=HOVER_2, outline=BORDER_STRONG, width=1)
        icon_canvas.create_polygon(
            46, 24, 68, 48, 57, 48, 57, 67, 35, 67, 35, 48, 24, 48,
            fill=ACCENT, outline="",
        )
        label(body, t("拖入图片，开始超清焕新"), size=20, weight="bold", color=TEXT).pack()
        label(
            body,
            t("支持 JPG / PNG / WebP / BMP / TIFF · 图片只在本机处理"),
            size=12,
            color=MUTED,
        ).pack(pady=(8, 18))
        primary_button(body, t("选择图片"), self.on_pick, width=152, height=44).pack()
        label(body, t("可多选图片批量加入队列 · 拖放到窗口任意位置"), size=11, color=DIM).pack(pady=(10, 0))

        badges = flat(body)
        badges.pack(pady=(22, 0))
        ctk.CTkLabel(
            badges,
            text=t("AI 原生超清重建"),
            height=26,
            width=150,
            corner_radius=13,
            fg_color=INSET,
            text_color=TEXT_2,
            font=font(11, "bold"),
        ).pack(side="left", padx=4)

    def _hide_empty(self) -> None:
        if self._empty_layer is not None:
            self._empty_layer.place_forget()
            self._empty_layer.destroy()
            self._empty_layer = None
        self.canvas.grid()
        self.zoom_bar.pack(side="left")

    # -------------------------------------------------------------------- state
    def _invalidate_preview(self) -> None:
        self._layer_cache.clear()

    def _reset_view(self) -> None:
        self.zoom = 1.0
        self.center_x = 0.5
        self.center_y = 0.5
        self._refresh_zoom_controls()

    def _result_badge_text(self, path: Path | str) -> str:
        path_obj = Path(path)
        name = path_obj.name.lower()
        match = re.search(r"_(\d+)x(?:[._]|$)", name)
        if "_kandinskyint8_" in name:
            model = "Kandinsky INT8"
        elif "_kandinskylite_" in name:
            # Historical 1.7.15/1.7.16 Flash outputs still open in records.
            model = t("Kandinsky 轻量版")
        elif "_kandinskysr2_" in name:
            model = "Kandinsky SR 2.0"
        elif "_realesrgan_" in name:
            model = "Real-ESRGAN"
        elif "_ultrasharpv2_" in name:
            model = "UltraSharp V2"
        elif "_uhdstudio_" in name:
            model = "VOSR2"
        else:
            model = ""
        if model and match:
            return t(f"{model} {match.group(1)}× 成品")
        if model:
            return t(f"{model} 成品")
        return t("超分成品")

    def _set_mode_texts(self, before: str, compare: str, after: str) -> None:
        self._mode_texts = {"before": before, "compare": compare, "after": after}
        for key, text in self._mode_texts.items():
            button = self._mode_buttons.get(key)
            if button is not None:
                button.configure(text=text)

    def _reset_mode_texts(self) -> None:
        self._left_label = t("原图")
        self._set_mode_texts(t("原图"), t("对比"), t("成品"))

    def clear(self) -> None:
        self.original = None
        self.result = None
        self._result_label = t("成品")
        self._left_label = t("原图")
        self._set_mode_texts(t("原图"), t("对比"), t("成品"))
        self._invalidate_preview()
        self._info_text = t("尚未选择图片")
        self.info_label.configure(text=self._info_text)
        self._reset_view()
        self._refresh_mode_buttons()
        self._show_empty()

    def set_original(self, path: Path | str, info: str = "") -> None:
        self.original = load_preview_image(path)
        self.result = None
        self._result_label = t("成品")
        self._reset_mode_texts()
        self._invalidate_preview()
        self.split = 0.5
        self._reset_view()
        self._info_text = info
        self.info_label.configure(text=info)
        self.mode = "before"
        self._hide_empty()
        self._refresh_mode_buttons()
        self._schedule_redraw()

    def set_result(self, path: Path | str) -> None:
        self.result = load_preview_image(path)
        self._result_label = self._result_badge_text(path)
        self._left_label = t("原图")
        self._set_mode_texts(t("原图"), t("对比"), t("成品"))
        self._invalidate_preview()
        if self.original is None:
            self.original = self.result.copy()
        self.mode = "compare"
        self.split = 0.5
        self._reset_view()
        self._refresh_mode_buttons()
        self._schedule_redraw()

    def set_paths(
        self, original: Optional[Path | str], result: Optional[Path | str], info: str = ""
    ) -> None:
        self._invalidate_preview()
        if original and Path(original).is_file():
            self.original = load_preview_image(original)
        elif result and Path(result).is_file():
            self.original = load_preview_image(result)
        else:
            self.clear()
            return
        self.result = None
        self._result_label = t("成品")
        self._reset_mode_texts()
        if result and Path(result).is_file():
            self.result = load_preview_image(result)
            self._result_label = self._result_badge_text(result)
            self.mode = "compare"
        else:
            self.mode = "before"
        self._info_text = info
        self.info_label.configure(text=info)
        self.split = 0.5
        self._reset_view()
        self._hide_empty()
        self._refresh_mode_buttons()
        self._schedule_redraw()

    def set_products(
        self,
        left: Path | str,
        right: Path | str,
        left_label: str = t("左侧成品"),
        right_label: str = t("右侧成品"),
        info: str = "",
    ) -> None:
        """Compare two finished results instead of original vs result."""
        self._invalidate_preview()
        self.original = load_preview_image(left)
        self.result = load_preview_image(right)
        self._left_label = left_label or t("左侧成品")
        self._result_label = right_label or t("右侧成品")
        self._set_mode_texts(t("左侧"), t("对比"), t("右侧"))
        self.mode = "compare"
        self.split = 0.5
        self._reset_view()
        self._info_text = info
        self.info_label.configure(text=info)
        self._hide_empty()
        self._refresh_mode_buttons()
        self._schedule_redraw()

    def set_mode(self, mode: str) -> None:
        if mode in ("compare", "after") and self.result is None:
            return
        if mode in ("compare", "after", "before") and self.original is not None:
            self.mode = mode
            self._refresh_mode_buttons()
            self._schedule_redraw()

    def _refresh_mode_buttons(self) -> None:
        for key, button in self._mode_buttons.items():
            active = key == self.mode and self.original is not None
            if key in ("compare", "after") and self.result is None:
                button.configure(
                    state="disabled",
                    fg_color=INSET,
                    text_color=DIM,
                    border_color=BORDER_SOFT,
                    text_color_disabled=DIM,
                )
                continue
            button.configure(
                state="normal",
                fg_color=SELECT_FILL if active else INSET,
                hover_color=SELECT_HOVER if active else HOVER_2,
                border_width=0 if active else 1,
                border_color=SELECT_FILL if active else BORDER_SOFT,
                text_color=SELECT_TEXT if active else MUTED,
            )
        if self.mode in ("compare", "after") and self.result is None:
            self.mode = "before"

    def _refresh_zoom_controls(self) -> None:
        if not hasattr(self, "zoom_label") or self.original is None:
            return
        self.zoom_label.configure(text=f"{self.zoom:g}×")
        if "out" in self._zoom_buttons:
            self._zoom_buttons["out"].configure(state="disabled" if self.zoom <= 1.001 else "normal")
            self._zoom_buttons["in"].configure(state="disabled" if self.zoom >= _ZOOM_LEVELS[-1] - 0.001 else "normal")
            self._zoom_buttons["fit"].configure(state="disabled" if self.zoom <= 1.001 else "normal")

    # -------------------------------------------------------------------- zoom
    def _viewport_size(self) -> Tuple[int, int]:
        return (
            max(40, self.canvas.winfo_width()),
            max(40, self.canvas.winfo_height()),
        )

    def _fit_size(self, view_w: int, view_h: int) -> Tuple[float, float]:
        ref = self.result if self.result is not None else self.original
        if ref is None:
            return float(view_w), float(view_h)
        iw, ih = ref.size
        box_w = max(40, view_w - 24)
        box_h = max(40, view_h - 20)
        scale = min(box_w / iw, box_h / ih)
        return iw * scale, ih * scale

    def _clamp_view(self) -> None:
        view_w, view_h = self._viewport_size()
        fit_w, fit_h = self._fit_size(view_w, view_h)
        disp_w, disp_h = fit_w * self.zoom, fit_h * self.zoom
        # An axis that is still smaller than the viewport stays where the zoom
        # anchor put it instead of snapping back to 0.5; snapping back mid-zoom
        # is what made the canvas hop on every wheel notch.
        self.center_x = max(0.0, min(1.0, self.center_x))
        self.center_y = max(0.0, min(1.0, self.center_y))
        if disp_w >= view_w:
            margin = view_w / (2.0 * disp_w)
            self.center_x = max(margin, min(1.0 - margin, self.center_x))
        if disp_h >= view_h:
            margin = view_h / (2.0 * disp_h)
            self.center_y = max(margin, min(1.0 - margin, self.center_y))

    def _set_zoom(self, new_zoom: float, anchor: Optional[Tuple[int, int]] = None) -> None:
        if self.original is None:
            return
        new_zoom = max(1.0, min(_ZOOM_LEVELS[-1], float(new_zoom)))
        if new_zoom <= 1.001:
            self._reset_view()
            self.center_x = 0.5
            self.center_y = 0.5
            self._schedule_redraw()
            return
        view_w, view_h = self._viewport_size()
        fit_w, fit_h = self._fit_size(view_w, view_h)
        old_dw, old_dh = fit_w * self.zoom, fit_h * self.zoom
        anchor_x = self.center_x
        anchor_y = self.center_y
        if anchor is not None:
            # Use the pointer as the zoom anchor only when it is over the
            # picture; over a fit margin, zoom about the viewport centre.
            old_left = view_w / 2.0 - self.center_x * old_dw
            old_top = view_h / 2.0 - self.center_y * old_dh
            if not (
                old_left <= anchor[0] <= old_left + old_dw
                and old_top <= anchor[1] <= old_top + old_dh
            ):
                anchor = None
        if anchor is not None:
            # Image-space point below the pointer before zooming.
            anchor_x = self.center_x + (anchor[0] - view_w / 2.0) / max(1.0, old_dw)
            anchor_y = self.center_y + (anchor[1] - view_h / 2.0) / max(1.0, old_dh)
            anchor_x = max(0.0, min(1.0, anchor_x))
            anchor_y = max(0.0, min(1.0, anchor_y))
        self.zoom = new_zoom
        new_dw, new_dh = fit_w * self.zoom, fit_h * self.zoom
        if anchor is not None:
            self.center_x = anchor_x - (anchor[0] - view_w / 2.0) / max(1.0, new_dw)
            self.center_y = anchor_y - (anchor[1] - view_h / 2.0) / max(1.0, new_dh)
        self._clamp_view()
        self._refresh_zoom_controls()
        self._schedule_redraw()

    def zoom_in(self, anchor: Optional[Tuple[int, int]] = None) -> None:
        target = next((z for z in _ZOOM_LEVELS if z > self.zoom + 0.001), _ZOOM_LEVELS[-1])
        self._set_zoom(target, anchor)

    def zoom_out(self, anchor: Optional[Tuple[int, int]] = None) -> None:
        target = _ZOOM_LEVELS[0]
        for level in reversed(_ZOOM_LEVELS):
            if level < self.zoom - 0.001:
                target = level
                break
        self._set_zoom(target, anchor)

    def fit_view(self) -> None:
        self._reset_view()
        self.center_x = 0.5
        self.center_y = 0.5
        self._schedule_redraw()

    def _on_mousewheel(self, event):
        if self.original is None:
            return "break"
        if getattr(event, "delta", 0) > 0:
            self.zoom_in((event.x, event.y))
        elif getattr(event, "delta", 0) < 0:
            self.zoom_out((event.x, event.y))
        return "break"

    # ------------------------------------------------------------------ drawing
    def _schedule_redraw(self) -> None:
        if self._redraw_job is None:
            self._redraw_job = self.after(24, self._do_redraw)

    def _on_canvas_resize(self, _event=None) -> None:
        self._clamp_view()
        # Re-render only after the drag settles: compositing a 2560 px source
        # takes 60-120 ms, and doing it mid-resize starves the paint loop.
        if self._redraw_job is not None:
            try:
                self.after_cancel(self._redraw_job)
            except Exception:
                pass
            self._redraw_job = None
        self._redraw_job = self.after(150, self._do_redraw)

    def _compute_geometry(self, view_w: int, view_h: int):
        """Return reference size, visible destination rect and source crop."""
        ref = self.result if self.result is not None else self.original
        assert ref is not None
        iw, ih = ref.size
        fit_w, fit_h = self._fit_size(view_w, view_h)
        view_scale = (fit_w / iw) * self.zoom
        disp_w, disp_h = fit_w * self.zoom, fit_h * self.zoom
        if disp_w <= view_w + 0.5:
            # Keep the anchored offset instead of forcing the image to the
            # centre when it still fits horizontally.
            img_x = int(round(view_w / 2.0 - self.center_x * disp_w))
            dest_w = max(1, int(round(disp_w)))
            sx, sw = 0.0, float(iw)
        else:
            sw = view_w / view_scale
            sx = max(0.0, min(max(0.0, iw - sw), self.center_x * iw - sw / 2.0))
            self.center_x = (sx + sw / 2.0) / iw
            img_x, dest_w = 0, view_w
        if disp_h <= view_h + 0.5:
            img_y = int(round(view_h / 2.0 - self.center_y * disp_h))
            dest_h = max(1, int(round(disp_h)))
            sy, sh = 0.0, float(ih)
        else:
            sh = view_h / view_scale
            sy = max(0.0, min(max(0.0, ih - sh), self.center_y * ih - sh / 2.0))
            self.center_y = (sy + sh / 2.0) / ih
            img_y, dest_h = 0, view_h
        return ref.size, (img_x, img_y, dest_w, dest_h), (sx, sy, sw, sh)

    @staticmethod
    def _render_layer(
        image: Image.Image, ref_size: Tuple[int, int], dest_rect, src_box
    ) -> Tuple[Image.Image, Tuple[int, int]]:
        img_x, img_y, dest_w, dest_h = dest_rect
        ref_w, ref_h = ref_size
        iw, ih = image.size
        sx, sy, sw, sh = src_box
        # Clamp the normalised source box to [0, 1] before scaling into the
        # working image; out-of-range boxes produce transparent edges/crops.
        x0 = max(0.0, min(1.0, sx / ref_w))
        y0 = max(0.0, min(1.0, sy / ref_h))
        x1 = max(x0, min(1.0, (sx + sw) / ref_w))
        y1 = max(y0, min(1.0, (sy + sh) / ref_h))
        box = (x0 * iw, y0 * ih, x1 * iw, y1 * ih)
        resized = image.resize(
            (dest_w, dest_h), Image.Resampling.LANCZOS, box=box
        ).convert("RGBA")
        return resized, (img_x, img_y)

    def _render_layer_cached(
        self,
        tag: str,
        image: Image.Image,
        ref_size: Tuple[int, int],
        dest_rect,
        src_box,
    ) -> Tuple[Image.Image, Tuple[int, int]]:
        key = (
            tag,
            image.size,
            ref_size,
            dest_rect,
            tuple(round(float(v), 3) for v in src_box),
        )
        cached = self._layer_cache.get(key)
        if cached is not None:
            return cached
        if len(self._layer_cache) >= 6:
            self._layer_cache.clear()
        rendered = self._render_layer(image, ref_size, dest_rect, src_box)
        self._layer_cache[key] = rendered
        return rendered

    def _do_redraw(self) -> None:
        self._redraw_job = None
        if self.original is None or self._empty_layer is not None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 30 or ch < 30:
            return
        view_w, view_h = self._viewport_size()
        self._clamp_view()
        ref_size, dest_rect, src_box = self._compute_geometry(view_w, view_h)
        img_x, img_y, dw, dh = dest_rect
        self._image_rect = dest_rect

        has_result = self.result is not None
        compare = self.mode == "compare" and has_result
        only_result = self.mode == "after" and has_result

        base = Image.new("RGB", (cw, ch), CANVAS_BG)
        cut = img_x + int(round(dw * self.split))
        cut = max(img_x + 1, min(img_x + dw - 1, cut))
        if only_result:
            layer, pos = self._render_layer_cached(
                "result", self.result, ref_size, dest_rect, src_box
            )
            base.paste(layer, pos, layer)
        elif compare:
            orig_layer, opos = self._render_layer_cached(
                "original", self.original, ref_size, dest_rect, src_box
            )
            result_layer, rpos = self._render_layer_cached(
                "result", self.result, ref_size, dest_rect, src_box
            )
            base.paste(orig_layer, opos, orig_layer)
            # Paste only the visible right strip of the result layer, starting
            # at the divider. Cropping in layer coordinates avoids the old
            # off-canvas/oversized crop bug on zoomed or ultra-wide previews.
            offset_x = cut - rpos[0]
            if offset_x < result_layer.width:
                right = result_layer.crop((offset_x, 0, result_layer.width, result_layer.height))
                base.paste(right, (cut, rpos[1]), right)
        else:
            layer, pos = self._render_layer_cached(
                "original", self.original, ref_size, dest_rect, src_box
            )
            base.paste(layer, pos, layer)

        self.canvas.delete("overlay")
        self._photo = ImageTk.PhotoImage(base)
        try:
            image_item_alive = (
                self._canvas_image_id is not None
                and self.canvas.type(self._canvas_image_id) == "image"
            )
        except Exception:
            image_item_alive = False
        if image_item_alive:
            # Update the existing canvas image in place: no delete("all") /
            # recreate flicker during rapid wheel zooming.
            self.canvas.itemconfigure(self._canvas_image_id, image=self._photo)
            self.canvas.coords(self._canvas_image_id, 0, 0)
        else:
            self._canvas_image_id = self.canvas.create_image(
                0, 0, image=self._photo, anchor="nw"
            )
        self.canvas.tag_lower(self._canvas_image_id)

        def badge(px: int, py: int, text: str, *, active: bool = False, right: bool = False) -> None:
            text_width = max(42, len(text) * 11 + 20)
            if right:
                px -= text_width
            self.canvas.create_rectangle(
                px, py, px + text_width, py + 24,
                fill=CARD_ALT, outline=BORDER_STRONG if not active else INFO_LINE,
                tags="overlay",
            )
            self.canvas.create_text(
                px + text_width / 2, py + 12, text=text,
                fill=ACCENT if active else TEXT_2,
                font=(FONT_FAMILY, 10, "bold"),
                tags="overlay",
            )

        if compare:
            badge(img_x + 10, img_y + 10, self._left_label)
            badge(img_x + dw - 10, img_y + 10, self._result_label, active=True, right=True)
            # Just the vertical line: no circular handle, no grip dot.
            self.canvas.create_line(
                cut, img_y, cut, img_y + dh,
                fill=DIVIDER, width=2, tags="overlay",
            )
            self.canvas.configure(cursor="fleur" if self._panning else "sb_h_double_arrow")
        elif only_result:
            badge(img_x + 10, img_y + 10, self._result_label, active=True)
            self.canvas.configure(cursor="fleur" if self._panning else "arrow")
        else:
            badge(img_x + 10, img_y + 10, self._left_label)
            self.canvas.configure(cursor="fleur" if self._panning else "arrow")

    # ------------------------------------------------------------------ pointer
    def _update_split_from_event(self, event) -> None:
        if self._image_rect is None or self.mode != "compare" or self.result is None:
            return
        img_x, _img_y, dw, _dh = self._image_rect
        self.split = max(0.02, min(0.98, (event.x - img_x) / max(1, dw)))
        self._schedule_redraw()

    def _on_click(self, event) -> None:
        if self.mode == "compare" and self.result is not None:
            self._left_dragging = True
            self._update_split_from_event(event)

    def _on_left_motion(self, event) -> None:
        if self._left_dragging:
            self._update_split_from_event(event)

    def _on_left_release(self, _event) -> None:
        self._left_dragging = False

    def _on_pan_start(self, event) -> None:
        if self.original is None or self.zoom <= 1.001:
            return
        self._panning = True
        self._pan_last = (event.x, event.y)
        self.canvas.configure(cursor="fleur")

    def _on_pan_motion(self, event) -> None:
        if not self._panning or self._pan_last is None:
            return
        dx, dy = event.x - self._pan_last[0], event.y - self._pan_last[1]
        self._pan_last = (event.x, event.y)
        view_w, view_h = self._viewport_size()
        fit_w, fit_h = self._fit_size(view_w, view_h)
        disp_w, disp_h = max(1.0, fit_w * self.zoom), max(1.0, fit_h * self.zoom)
        self.center_x -= dx / disp_w
        self.center_y -= dy / disp_h
        self._clamp_view()
        self._schedule_redraw()

    def _on_pan_end(self, _event) -> None:
        self._panning = False
        self._pan_last = None
        self._schedule_redraw()