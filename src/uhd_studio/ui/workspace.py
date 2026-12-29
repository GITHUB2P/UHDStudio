"""Main image workspace: upload, compare, scale controls and inference progress."""

from __future__ import annotations

from ..i18n import get_language, t

import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import customtkinter as ctk
from PIL import Image

from ..registry import (
    MODEL_ORDER,
    MODELS,
    NATIVE_SCALE,
    default_scale_for,
    human_bytes,
    human_eta,
    human_speed,
    normalise_scale,
    scales_for,
)
from .preview import ComparePreview
from .theme import (
    ACCENT,
    ACCENT_ALT,
    ACCENT_DARK,
    ACCENT_DIM,
    ACCENT_HOVER,
    BG,
    BORDER,
    BORDER_SOFT,
    CARD,
    CARD_ALT,
    DANGER,
    DANGER_DIM,
    DANGER_LINE,
    DANGER_SOFT,
    DIM,
    font,
    HOVER,
    HOVER_2,
    INDIGO,
    INFO_LINE,
    INFO_SOFT,
    INSET,
    MUTED,
    SELECT_FILL,
    SELECT_HOVER,
    SELECT_TEXT,
    SUCCESS,
    SUCCESS_LINE,
    SUCCESS_SOFT,
    TEXT,
    TEXT_2,
    truncate,
    WARNING,
    WARNING_LINE,
    WARNING_SOFT,
)
from .widgets import (
    card,
    flat,
    ghost_button,
    hline,
    label,
    pill,
    primary_button,
    secondary_button,
    toggle_pill,
)


def short_name(spec: Any) -> str:
    """Compact model label for the narrow info card."""
    name = t(str(getattr(spec, "name", "")))
    if get_language() != "en" and name.startswith("VOSR2 "):
        name = name[len("VOSR2 "):]
    return name.replace("Kandinsky ImageSR 2.0", "Kandinsky SR 2.0")


def _relative_time(timestamp: float) -> str:
    delta = max(0, time.time() - float(timestamp or 0))
    if delta < 60:
        return t("刚刚")
    if delta < 3600:
        return t(f"{int(delta // 60)} 分钟前")
    if delta < 86400:
        return t(f"{int(delta // 3600)} 小时前")
    return time.strftime("%m-%d %H:%M", time.localtime(timestamp))


class WorkspacePage(ctk.CTkFrame):
    def __init__(self, master, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        # Each model has its own selectable scale levels; remember the chosen
        # level per model so switching back restores the previous selection.
        config = app.store.config
        initial_precision = config.precision if config.precision in MODELS else "int4"
        saved_scales = getattr(config, "scale_by_model", {}) or {}
        initial_scale = normalise_scale(
            initial_precision,
            saved_scales.get(initial_precision, getattr(config, "default_scale", 4)),
        )
        self._scale_memory: Dict[str, int] = {initial_precision: initial_scale}
        self._scale_options_precision: Optional[str] = None
        self.scale = initial_scale
        self.scale_buttons: Dict[int, ctk.CTkButton] = {}
        self.input_size: Optional[Tuple[int, int]] = None
        self._recent_records: List[Dict[str, Any]] = []
        self._recent_images: List[Any] = []
        self._recent_slots: List[Dict[str, Any]] = []
        self._recent_hint: Optional[Any] = None
        self._progress_event: Dict[str, Any] = {}
        self._last_percent = 0
        self._dots = 0
        self._control_width = 308

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        # The old title band now lives in the sidebar, so the comparison canvas
        # starts at the top of the page and gets that height back.
        self.status_btn = getattr(self.app, "side_status", None)
        self._build_main()
        self.bind("<Configure>", self._on_workspace_resize, add="+")
        self.refresh(full=True)

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        """Kept as a no-op for callers that still poke the old header."""
        return

    # -------------------------------------------------------------------- main
    def _build_main(self) -> None:
        main = flat(self)
        main.grid(row=0, column=0, sticky="nsew")
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)

        # Seamless surface: the canvas and the settings panel are borderless
        # white panels that touch each other - only their inner padding shows.
        preview_card = card(main, border_width=0)
        preview_card.grid(row=0, column=0, sticky="nsew")
        preview_card.grid_rowconfigure(0, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)
        self.preview = ComparePreview(preview_card, self.app.select_image)
        self.preview.grid(row=0, column=0, sticky="nsew", padx=(20, 18), pady=(12, 14))

        self.control_card = card(main, width=self._control_width, border_width=0)
        self.control_card.grid(row=0, column=1, sticky="nsew")
        self.control_card.grid_propagate(False)
        self.control_card.grid_columnconfigure(0, weight=1)
        self.control_card.grid_rowconfigure(0, weight=1)
        self._build_settings_body()
        self._build_progress_body()
        self.settings_body.tkraise()

    def _on_workspace_resize(self, event: Any) -> None:
        """Scale the settings column with the window (28 % of the width)."""
        width = int(getattr(event, "width", 0) or 0)
        if width < 320:
            return
        target = int(round(min(460.0, max(302.0, width * 0.28))))
        if abs(target - self._control_width) < 6:
            return
        self._control_width = target
        try:
            self.control_card.configure(width=target)
        except Exception:
            pass

    def _build_settings_body(self) -> None:
        body = flat(self.control_card)
        body.grid(row=0, column=0, sticky="nsew", padx=20, pady=18)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(9, weight=1)
        self.settings_body = body

        title_row = flat(body)
        title_row.grid(row=0, column=0, sticky="ew")
        label(title_row, t("输出设置"), size=17, weight="bold", color=TEXT).pack(side="left")
        self.model_pill = pill(title_row, t("多模型超分"), fg_color=INFO_SOFT, text_color=INDIGO, size=10, height=24, width=118)
        self.model_pill.pack(side="right")

        scale_header = flat(body)
        scale_header.grid(row=1, column=0, sticky="ew", pady=(12, 7))
        label(scale_header, t("放大倍数"), size=12, color=MUTED).pack(side="left")
        self.scale_count_label = label(scale_header, t("1 档可选"), size=11, color=DIM)
        self.scale_count_label.pack(side="right")
        self.scales_row = flat(body)
        self.scales_row.grid(row=2, column=0, sticky="ew")
        self.dim_label = label(body, t("选择图片后显示输出尺寸"), size=12, color=TEXT_2)
        self.dim_label.grid(row=3, column=0, sticky="w", pady=(9, 2))
        self.scale_note = label(
            body, t("VOSR2 原生 4× 一步生成式重建"), size=11, color=DIM,
            justify="left", anchor="w", wraplength=250,
        )
        self.scale_note.grid(row=4, column=0, sticky="ew")

        hline(body).grid(row=5, column=0, sticky="ew", pady=10)

        model_header = flat(body)
        model_header.grid(row=6, column=0, sticky="ew", pady=(0, 7))
        label(model_header, t("超分模型"), size=12, color=MUTED).pack(side="left")
        self.model_hint = label(model_header, "", size=11, color=DIM)
        self.model_hint.pack(side="right")
        models_row = flat(body)
        models_row.grid(row=7, column=0, sticky="ew")
        models_row.grid_columnconfigure((0, 1), weight=1)
        self.model_buttons: Dict[str, ctk.CTkButton] = {}
        button_labels = {
            "int4": t("轻量 · INT4"),
            "int8": t("标准 · INT8"),
            "realesrgan": "Real-ESRGAN",
            "ultrasharp": "UltraSharp V2",
            "kandinsky": "Kandinsky 2.0",
            "kandinsky_int8": "Kandinsky INT8",
        }
        for index, precision in enumerate(MODEL_ORDER):
            row_index, column = divmod(index, 2)
            text = button_labels.get(precision, t(MODELS[precision].name))
            button = ctk.CTkButton(
                models_row,
                text=text,
                height=34,
                corner_radius=12,
                border_width=2,
                fg_color=INSET,
                hover_color=HOVER,
                border_color=BORDER_SOFT,
                text_color=MUTED,
                font=font(11, "bold"),
                command=lambda p=precision: self.app.select_precision(p),
            )
            button.grid(
                row=row_index, column=column, sticky="ew",
                padx=(0 if column == 0 else 4, 0 if column == 1 else 4),
                pady=(0 if row_index == 0 else 5, 0),
            )
            self.model_buttons[precision] = button

        seed_row = flat(body)
        seed_row.grid(row=8, column=0, sticky="ew", pady=(11, 0))
        self.seed_row = seed_row
        label(seed_row, t("细节种子"), size=12, color=MUTED).pack(side="left")
        self.seed_var = ctk.StringVar(value=str(self.app.store.config.seed))
        self.seed_entry = ctk.CTkEntry(
            seed_row,
            textvariable=self.seed_var,
            width=84,
            height=30,
            corner_radius=12,
            border_width=1,
            fg_color=INSET,
            border_color=BORDER_SOFT,
            text_color=TEXT_2,
            font=font(12),
            justify="center",
        )
        self.seed_entry.pack(side="left", padx=(10, 6))
        self.seed_random_btn = ghost_button(seed_row, t("随机"), self._randomize_seed, width=48, height=30)
        self.seed_random_btn.pack(side="right")

        # Diffusion models ignore the detail seed; the same slot instead hosts
        # the "rebuild strength" slider (Kandinsky creativity 0-8).
        creativity_row = flat(body)
        creativity_row.grid(row=8, column=0, sticky="ew", pady=(11, 0))
        creativity_row.grid_columnconfigure(1, weight=1)
        self.creativity_row = creativity_row
        label(creativity_row, t("重建强度"), size=12, color=MUTED).grid(row=0, column=0, sticky="w")
        current_creativity = int(getattr(self.app.store.config, "kandinsky_creativity", 4))
        self.creativity_var = ctk.IntVar(value=current_creativity)
        self.creativity_slider = ctk.CTkSlider(
            creativity_row,
            from_=0,
            to=8,
            number_of_steps=8,
            width=104,
            height=16,
            corner_radius=8,
            border_width=0,
            fg_color=INSET,
            progress_color=ACCENT,
            button_color=ACCENT,
            button_hover_color=ACCENT_HOVER,
            command=self._on_creativity_slide,
        )
        self.creativity_slider.grid(row=0, column=1, sticky="ew", padx=(10, 8))
        self.creativity_value = ctk.CTkLabel(
            creativity_row,
            text=self._creativity_text(current_creativity),
            width=66,
            anchor="e",
            font=font(11),
            text_color=TEXT_2,
        )
        self.creativity_value.grid(row=0, column=2, sticky="e")
        self._creativity_save_job: Optional[str] = None
        creativity_row.grid_remove()

        # 最近成品 used to sit in a full-width band under the canvas; it now
        # lives at the bottom of the settings column, above the action buttons,
        # so the comparison canvas gets that height back. The list is vertical
        # and shows as many rows as the column height allows.
        self._build_recent(body)

        action_row = flat(body)
        action_row.grid_columnconfigure(0, weight=1)
        action_row.grid(row=10, column=0, sticky="ew")
        self.action_btn = primary_button(
            action_row,
            t("请先选择图片"),
            self._primary_action,
            height=48,
            width=170,
            state="disabled",
            text_color_disabled=MUTED,
            fg_color=ACCENT,
        )
        self.action_btn.grid(row=0, column=0, sticky="ew", pady=(10, 8))
        self.queue_btn = secondary_button(
            action_row,
            t("加入队列"),
            self._queue_action,
            height=48,
            width=82,
        )
        self.queue_btn.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=(10, 8))
        self.output_btn = secondary_button(
            body,
            t("打开输出文件夹"),
            self._open_output_folder,
            height=34,
            width=250,
        )
        self.output_btn.grid(row=11, column=0, sticky="ew")
        self.reset_btn = secondary_button(
            body,
            t("重置画布"),
            self._reset_canvas,
            height=32,
            width=250,
        )
        self.reset_btn.grid(row=12, column=0, sticky="ew", pady=(8, 0))

    def _build_progress_body(self) -> None:
        # The outer surface covers the ENTIRE settings card (including its
        # padding) so no controls from the idle layout can peek through.
        surface = ctk.CTkFrame(self.control_card, fg_color=CARD, corner_radius=18)
        surface.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        surface.grid_columnconfigure(0, weight=1)
        surface.grid_rowconfigure(0, weight=1)
        self.progress_body = surface
        body = flat(surface)
        body.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(4, weight=1)

        pill(body, t("● 正在本机处理"), fg_color=ACCENT_DIM, text_color=ACCENT, size=11, height=28).grid(
            row=0, column=0, sticky="w"
        )
        self.processing_title = label(body, t("VOSR2 正在重建细节"), size=19, weight="bold", color=TEXT, justify="left", anchor="w", wraplength=246)
        self.processing_title.grid(row=1, column=0, sticky="ew", pady=(16, 6))
        self.processing_stage = label(body, t("正在准备模型…"), size=12, color=TEXT_2, justify="left", anchor="w", wraplength=246)
        self.processing_stage.grid(row=2, column=0, sticky="ew")

        self.progress_bar = ctk.CTkProgressBar(
            body,
            height=10,
            corner_radius=5,
            fg_color=INSET,
            progress_color=ACCENT,
            border_width=0,
        )
        self.progress_bar.grid(row=3, column=0, sticky="ew", pady=(20, 8))
        self.progress_bar.set(0.02)
        numbers = flat(body)
        numbers.grid(row=4, column=0, sticky="new")
        numbers.grid_columnconfigure(1, weight=1)
        self.progress_percent = label(numbers, "0%", size=26, weight="bold", color=ACCENT)
        self.progress_percent.grid(row=0, column=0, sticky="w")
        self.progress_eta = label(numbers, t("正在估算剩余时间"), size=11, color=MUTED, anchor="e")
        self.progress_eta.grid(row=0, column=1, sticky="e")
        self.progress_detail = label(body, t("首次运行需要加载约 1.4 GB 模型，请稍候。"), size=11, color=DIM, justify="left", anchor="nw", wraplength=246)
        self.progress_detail.grid(row=5, column=0, sticky="ew", pady=(8, 0))

        self.cancel_btn = ctk.CTkButton(
            body,
            text=t("取消本次处理"),
            height=40,
            corner_radius=14,
            border_width=1,
            fg_color=DANGER_DIM,
            hover_color=DANGER_SOFT,
            border_color=DANGER_LINE,
            text_color=DANGER,
            font=font(12, "bold"),
            command=self.app.cancel_processing,
        )
        self.cancel_btn.grid(row=6, column=0, sticky="ew", pady=(18, 8))
        label(body, t("取消只会中断当前任务，原图与模型不受影响。"), size=11, color=DIM, justify="left", anchor="w", wraplength=246).grid(row=7, column=0, sticky="ew")

    # ------------------------------------------------------------------ recent
    _RECENT_ROW_HEIGHT = 70
    _RECENT_MAX = 6

    def _build_recent(self, body: Any) -> None:
        section = flat(body)
        section.grid(row=9, column=0, sticky="nsew", pady=(12, 0))
        section.grid_columnconfigure(0, weight=1)
        section.grid_rowconfigure(1, weight=1)
        self.recent_section = section
        header = flat(section)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        label(header, t("最近成品"), size=12, color=MUTED).pack(side="left")
        ghost_button(header, t("查看全部 ›"), lambda: self.app.navigate("history"), height=24).pack(side="right")
        self.recent_list = flat(section)
        self.recent_list.grid(row=1, column=0, sticky="nsew")
        self.recent_list.grid_columnconfigure(0, weight=1)
        self._recent_rows = 3
        self._recent_hint: Optional[Any] = None
        self.recent_list.bind("<Configure>", self._on_recent_resize, add="+")

    def _on_recent_resize(self, event: Any) -> None:
        height = int(getattr(event, "height", 0) or 0)
        if height <= 1:
            return
        rows = max(1, min(self._RECENT_MAX, height // self._RECENT_ROW_HEIGHT))
        if rows == self._recent_rows:
            return
        self._recent_rows = rows
        self._apply_recent_rows()

    def _apply_recent_rows(self) -> None:
        """Show only the rows that fit the current column height."""
        slots = getattr(self, "_recent_slots", [])
        visible = min(len(self._recent_records), self._recent_rows)
        for index, slot in enumerate(slots):
            frame = slot["frame"]
            if index < visible:
                if not frame.winfo_ismapped():
                    frame.grid()
            else:
                frame.grid_remove()

    def _refresh_recent(self) -> None:
        records = self.app.store.load_history()[: self._RECENT_MAX]
        self._recent_records = records
        if not records:
            for slot in self._recent_slots:
                slot["frame"].grid_remove()
            if self._recent_hint is None:
                self._recent_hint = label(
                    self.recent_list,
                    t("完成第一次超清放大后\n成品会出现在这里。"),
                    size=11,
                    color=DIM,
                    justify="left",
                )
            self._recent_hint.grid(row=0, column=0, sticky="w", padx=2, pady=8)
            return
        if self._recent_hint is not None:
            self._recent_hint.grid_remove()
        while len(self._recent_slots) < self._RECENT_MAX:
            self._recent_slots.append(self._create_recent_slot(len(self._recent_slots)))
        for index, record in enumerate(records):
            self._update_recent_slot(self._recent_slots[index], record)
        for index in range(len(records), len(self._recent_slots)):
            self._recent_slots[index]["frame"].grid_remove()
        self._apply_recent_rows()

    def _create_recent_slot(self, row: int) -> Dict[str, Any]:
        item = ctk.CTkFrame(
            self.recent_list,
            fg_color=CARD_ALT,
            corner_radius=10,
            border_width=0,
            height=self._RECENT_ROW_HEIGHT - 6,
        )
        item.grid(row=row, column=0, sticky="ew", pady=(0, 6))
        item.grid_propagate(False)
        item.grid_columnconfigure(1, weight=1)
        item.grid_rowconfigure(0, weight=1)
        holder: Dict[str, Any] = {"frame": item, "record": None, "thumb_key": None}
        thumb = ctk.CTkButton(
            item,
            text="",
            width=68,
            height=44,
            corner_radius=9,
            fg_color=INSET,
            hover_color=INSET,
            border_width=0,
            command=lambda: self._open_recent(holder),
        )
        thumb.grid(row=0, column=0, sticky="w", padx=(8, 9), pady=8)
        holder["thumb"] = thumb
        info = flat(item)
        info.grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=7)
        info.grid_columnconfigure(0, weight=1)
        name = label(info, "", size=11, weight="bold", color=TEXT, anchor="w")
        name.grid(row=0, column=0, sticky="ew")
        meta = label(info, "", size=10, color=MUTED, anchor="w")
        meta.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        holder.update({"info": info, "name": name, "meta": meta})
        for widget in (info, name, meta):
            widget.bind("<Button-1>", lambda _e: self._open_recent(holder), add="+")
        return holder

    def _open_recent(self, holder: Dict[str, Any]) -> None:
        record = holder.get("record")
        if record:
            self.app.open_record(record)

    def _update_recent_slot(self, holder: Dict[str, Any], record: Dict[str, Any]) -> None:
        holder["record"] = record
        frame = holder["frame"]
        if not frame.winfo_ismapped():
            frame.grid()
        thumb_path = record.get("thumbnail")
        key = str(thumb_path) if thumb_path and Path(str(thumb_path)).is_file() else ""
        thumb = holder["thumb"]
        if key and key != holder["thumb_key"]:
            try:
                with Image.open(str(thumb_path)) as opened:
                    thumb_image = opened.convert("RGB").resize((68, 44), Image.Resampling.LANCZOS)
                ctk_image = ctk.CTkImage(light_image=thumb_image, dark_image=thumb_image, size=(68, 44))
                self._recent_images.append(ctk_image)
                thumb.configure(image=ctk_image, text="")
                holder["thumb_key"] = key
            except Exception:
                key = ""
        if not key and holder["thumb_key"] != "placeholder":
            badge = MODELS.get(str(record.get("precision", "int4")), MODELS["int4"]).badge
            thumb.configure(image=None, text=badge, text_color=DIM, font=font(10, "bold"))
            holder["thumb_key"] = "placeholder"
        name = str(record.get("input_name") or Path(record.get("input_path", "")).name or t("图片"))
        holder["name"].configure(text=truncate(name, 12))
        holder["meta"].configure(
            text=(
                f"{record.get('scale', 4)}× · {record.get('width', '?')}×{record.get('height', '?')}"
                f" · {_relative_time(record.get('timestamp', 0))}"
            )
        )

    # ------------------------------------------------------------------ actions
    @staticmethod
    def _creativity_text(value: int) -> str:
        names = (
            t("最保守"), t("保守"), t("偏保守"), t("略保守"), t("标准"),
            t("略强"), t("偏强"), t("强"), t("最强"),
        )
        return f"{value} · {names[value]}"

    def _on_creativity_slide(self, raw: Any) -> None:
        value = max(0, min(8, int(round(float(raw)))))
        self.creativity_var.set(value)
        self.creativity_value.configure(text=self._creativity_text(value))
        if self._creativity_save_job is not None:
            try:
                self.after_cancel(self._creativity_save_job)
            except Exception:
                pass
        self._creativity_save_job = self.after(
            320, lambda v=value: self._persist_creativity(v)
        )

    def _persist_creativity(self, value: int) -> None:
        self._creativity_save_job = None
        if int(getattr(self.app.store.config, "kandinsky_creativity", 4)) != value:
            self.app.store.set(kandinsky_creativity=int(value))

    def get_creativity(self) -> int:
        try:
            return max(0, min(8, int(self.creativity_var.get())))
        except (TypeError, ValueError):
            return 4

    def _randomize_seed(self) -> None:
        value = random.randint(1, 2147483000)
        self.seed_var.set(str(value))

    def get_seed(self) -> int:
        try:
            value = int(str(self.seed_var.get()).strip())
            if value < 0:
                raise ValueError
            return value & 0xFFFFFFFF
        except (TypeError, ValueError):
            self.seed_var.set("42")
            self.app.show_toast(t("随机种子需为非负整数，已恢复为 42"), kind="warning")
            return 42

    def _primary_action(self) -> None:
        precision = self.app.store.config.precision
        if self.app._workspace_busy():
            return
        if not self.app.input_path:
            self.app.select_image()
            return
        if self.app.download_state is not None:
            self.app.navigate("models")
            return
        if not self.app.is_model_installed(precision):
            self.app.navigate("models")
            self.app.start_download(precision, return_to_workspace=True)
            return
        self.app.start_processing()

    def _queue_action(self) -> None:
        if self.app._workspace_busy():
            return
        if self.app.download_state is not None:
            self.app.navigate("models")
            return
        if not self.app.input_path:
            self.app.select_image()
            return
        precision = self.app.store.config.precision
        if not self.app.is_model_installed(precision):
            self.app.navigate("models")
            self.app.start_download(precision, return_to_workspace=True)
            return
        self.app.enqueue_current_to_queue()

    def _rebuild_scale_options(self, spec: Any) -> None:
        for child in self.scales_row.winfo_children():
            child.destroy()
        self.scale_buttons = {}
        scales = scales_for(spec.key)
        for column in range(len(scales)):
            self.scales_row.grid_columnconfigure(column, weight=1, uniform="scale")
        for column, value in enumerate(scales):
            button = ctk.CTkButton(
                self.scales_row,
                text=f"{value}×",
                height=44,
                corner_radius=16,
                border_width=2,
                fg_color=INSET,
                hover_color=HOVER,
                border_color=BORDER_SOFT,
                text_color=TEXT_2,
                font=font(15, "bold"),
                command=lambda v=value: self._select_scale(v),
            )
            button.grid(
                row=0, column=column, sticky="ew",
                padx=(
                    0 if column == 0 else 4,
                    0 if column == len(scales) - 1 else 4,
                ),
            )
            self.scale_buttons[value] = button
        self._scale_options_precision = spec.key

    def _select_scale(self, value: int) -> None:
        precision = self.app.store.config.precision
        if precision not in MODELS or value not in scales_for(precision):
            return
        self.scale = int(value)
        self._scale_memory[precision] = self.scale
        self.app.set_workspace_scale(self.scale)
        self.refresh(full=False)

    def _scale_note_text(self, spec: Any, scale: int) -> str:
        levels = " / ".join(f"{value}×" for value in scales_for(spec.key))
        count = len(scales_for(spec.key))
        if spec.family == "vosr":
            return t(f"VOSR2 原生 4× 一步生成式重建 · 仅支持 4×（共 {count} 档）")
        if spec.family == "kandinsky":
            return t(f"{t(short_name(spec))} 扩散式重建 · 支持 {levels}（共 {count} 档，需 AI 运行时）")
        if scale == NATIVE_SCALE:
            return t(f"{t(spec.name)} 支持 {levels}（共 {count} 档）· 4× 为原生输出")
        return t(f"{t(spec.name)} 支持 {levels}（共 {count} 档）· {scale}× 由 4× 成品 Lanczos 缩放")

    # ------------------------------------------------------------------ refresh
    def refresh(self, full: bool = False) -> None:
        app = self.app
        config = app.store.config
        precision = config.precision
        spec = MODELS[precision]
        installed = app.is_model_installed(precision)

        self.model_pill.configure(text=truncate(short_name(spec), 16))
        scales = scales_for(precision)
        if self._scale_options_precision != precision or not self.scale_buttons:
            self._rebuild_scale_options(spec)
        remembered = self._scale_memory.get(precision)
        if remembered not in scales:
            saved = getattr(config, "scale_by_model", {}) or {}
            remembered = normalise_scale(
                precision, saved.get(precision, getattr(config, "default_scale", 4))
            )
        if remembered not in scales:
            remembered = default_scale_for(precision)
        self.scale = int(remembered)
        self._scale_memory[precision] = self.scale
        self.scale_count_label.configure(text=t(f"{len(scales)} 档可选"))
        for value, button in self.scale_buttons.items():
            active = value == self.scale
            button.configure(
                fg_color=SELECT_FILL if active else INSET,
                hover_color=SELECT_HOVER if active else HOVER,
                border_width=0 if active else 1,
                border_color=SELECT_FILL if active else BORDER_SOFT,
                text_color=SELECT_TEXT if active else TEXT_2,
            )

        # Model status pill (lives in the sidebar card now).
        status = self.status_btn
        if status is None:
            status = getattr(app, "side_status", None)
            self.status_btn = status
        if status is not None:
            if app.download_state is not None and app.download_state.get("precision") == precision:
                progress = float(app.download_progress.fraction if app.download_progress else 0.0)
                status.configure(
                    text=t(f"↓ 正在下载 {int(progress * 100)}%"),
                    fg_color=INFO_SOFT,
                    border_color=INFO_LINE,
                    text_color=ACCENT_ALT,
                )
            elif installed:
                status.configure(
                    text=t(f"● {short_name(spec)} 已就绪"),
                    fg_color=SUCCESS_SOFT,
                    border_color=SUCCESS_LINE,
                    text_color=ACCENT,
                )
            elif app.download_state is not None:
                status.configure(
                    text=t("↓ 正在下载其他模型"),
                    fg_color=INFO_SOFT,
                    border_color=INFO_LINE,
                    text_color=ACCENT_ALT,
                )
            else:
                status.configure(
                    text=t(f"○ {short_name(spec)} 未下载"),
                    fg_color=WARNING_SOFT,
                    border_color=WARNING_LINE,
                    text_color=WARNING,
                )

        if self.input_size:
            width, height = self.input_size
            self.dim_label.configure(
                text=t(f"输出尺寸  {width * self.scale} × {height * self.scale} px")
            )
            self.scale_note.configure(text=self._scale_note_text(spec, self.scale))
        else:
            self.dim_label.configure(text=t("选择图片后显示输出尺寸"))
            self.scale_note.configure(text=self._scale_note_text(spec, self.scale))

        # Deterministic classic models use the detail seed; the diffusion model
        # reuses that slot for its rebuild-strength slider.
        if spec.family == "vosr":
            self.seed_row.grid()
        else:
            self.seed_row.grid_remove()
        if spec.family == "kandinsky":
            creativity = int(getattr(config, "kandinsky_creativity", 4))
            creativity = max(0, min(8, creativity))
            self.creativity_slider.set(creativity)
            self.creativity_value.configure(text=self._creativity_text(creativity))
            self.creativity_row.grid()
        else:
            self.creativity_row.grid_remove()

        # Model toggle.
        for key, button in self.model_buttons.items():
            active = key == precision
            button.configure(
                fg_color=SELECT_FILL if active else INSET,
                hover_color=SELECT_HOVER if active else HOVER,
                border_width=0 if active else 1,
                border_color=SELECT_FILL if active else BORDER_SOFT,
                text_color=SELECT_TEXT if active else MUTED,
            )
        self.model_hint.configure(text=t("● 已安装") if installed else t("需下载"))
        self.model_hint.configure(text_color=SUCCESS if installed else WARNING)

        # Primary + queue actions.
        queue_ready = False
        if not app.input_path:
            self.action_btn.configure(
                state="disabled", text=t("请先选择图片"),
                fg_color=HOVER_2, text_color_disabled=MUTED,
            )
        elif app.download_state is not None:
            self.action_btn.configure(
                state="normal", text=t("查看模型下载进度"),
                fg_color=INSET, hover_color=HOVER,
                text_color=TEXT_2, border_width=1, border_color=BORDER,
                text_color_disabled=MUTED,
            )
        elif not installed:
            self.action_btn.configure(
                state="normal", text=t(f"下载模型 · {human_bytes(spec.total_bytes)}"),
                fg_color=ACCENT, hover_color=ACCENT_HOVER,
                text_color=ACCENT_DARK, border_width=0,
                text_color_disabled=MUTED,
            )
        else:
            queue_ready = not app._workspace_busy()
            self.action_btn.configure(
                state="normal",
                text=(t(f"优先处理此图  {self.scale}×") if app.processing else t(f"开始超清放大  {self.scale}×")),
                fg_color=ACCENT, hover_color=ACCENT_HOVER,
                text_color=ACCENT_DARK, border_width=0,
                text_color_disabled=MUTED,
            )
        self.queue_btn.configure(
            state="normal" if queue_ready else "disabled",
            fg_color=INSET if queue_ready else CARD_ALT,
            hover_color=HOVER,
            text_color=TEXT_2 if queue_ready else DIM,
            text_color_disabled=DIM,
            border_color=BORDER if queue_ready else BORDER_SOFT,
            text=t("加入队列"),
        )

        self._refresh_output_button()

        if full:
            self._refresh_recent()

    def _reset_canvas(self) -> None:
        self.app.reset_canvas()

    def _open_output_folder(self) -> None:
        from ..config import output_folder_for

        config = self.app.store.config
        if (
            getattr(config, "output_mode", "custom") == "source"
            and self.app.input_path is not None
        ):
            # Source mode: open the folder and highlight the source image itself.
            self.app.reveal_file(self.app.input_path)
            return
        folder = output_folder_for(config, self.app.input_path)
        self.app.open_folder(folder)

    def _refresh_output_button(self) -> None:
        config = self.app.store.config
        use_source = (
            getattr(config, "output_mode", "custom") == "source"
            and self.app.input_path is not None
        )
        self.output_btn.configure(text=t("打开源图片文件夹") if use_source else t("打开输出文件夹"))

    def _active_spec(self) -> Any:
        task = self.app.current_task() if hasattr(self.app, "current_task") else None
        precision = str((task or {}).get("precision") or self.app.store.config.precision)
        return MODELS.get(precision, MODELS["int4"])

    def set_processing(self, active: bool) -> None:
        if active:
            self.progress_body.tkraise()
            self._dots = 0
            self._progress_event = {}
            spec = self._active_spec()
            self.processing_title.configure(text=t(f"正在加载 {t(spec.name)} 模型…"))
            self.processing_stage.configure(
                text=(
                    t("首次加载 UltraSharp 权重可能约需 20 秒，请稍候。")
                    if spec.family != "vosr"
                    else t("首次启动需要把模型载入内存，请稍候。")
                )
            )
            self.progress_percent.configure(text="0%")
            self.progress_eta.configure(text=t("正在估算剩余时间"))
            self.progress_detail.configure(text=self._detail_text())
            self.progress_bar.set(0.015)
            self._animate_progress()
        else:
            self.settings_body.tkraise()
            self.refresh(full=True)

    def _detail_text(self, event: Optional[Dict[str, Any]] = None) -> str:
        event = event or self._progress_event
        if event.get("stage") == "resample":
            return t("正在将原生 4× 超清结果缩放到目标倍率")
        if event.get("tiles"):
            return t(f"AI 图块  {event.get('tile', 1)} / {event.get('tiles', 1)}  ·  边缘羽化融合")
        if event.get("stage") == "loaded":
            return t(f"推理设备：{t(str(event.get('provider') or 'CPU 本地推理'))}")
        return t("模型会按图块逐步处理，单个图块可能需要一些时间。")

    def _animate_progress(self) -> None:
        if not self.app.processing:
            return
        percent = int(round(float(self._progress_event.get("fraction", 0.0)) * 100))
        if percent == self._last_percent:
            self._dots = (self._dots + 1) % 4
            base = self.processing_stage.cget("text").rstrip(".…")
            if self._progress_event.get("stage") in ("loading", "prepare", "status"):
                self.processing_stage.configure(text=base + "." * max(1, self._dots))
        self.after(650, self._animate_progress)

    def update_progress(self, event: Dict[str, Any]) -> None:
        self._progress_event = event
        fraction = max(0.015, min(1.0, float(event.get("fraction", 0.0))))
        self.progress_bar.set(fraction)
        self._last_percent = int(round(fraction * 100))
        self.progress_percent.configure(text=f"{self._last_percent}%")
        stage = event.get("stage", "")
        message = str(event.get("message", ""))
        spec = self._active_spec()
        if stage in ("loading", "prepare"):
            self.processing_title.configure(text=t(f"正在唤醒 {t(spec.name)} 引擎…"))
        elif stage == "loaded":
            self.processing_title.configure(text=t(f"{t(spec.name)} 正在重建细节"))
        elif stage == "restore":
            self.processing_title.configure(text=t(f"{t(spec.name)} 正在重建细节"))
        elif stage == "color":
            self.processing_title.configure(text=t("正在校正色彩与细节"))
        elif stage == "resample":
            self.processing_title.configure(text=t("正在适配输出尺寸"))
        elif stage == "export":
            self.processing_title.configure(text=t("正在写入成品"))
        if message:
            self.processing_stage.configure(text=message)
        self.progress_detail.configure(text=self._detail_text(event))
        eta = event.get("eta_seconds")
        if fraction >= 0.995:
            self.progress_eta.configure(text=t("即将完成"))
        elif eta is not None:
            self.progress_eta.configure(text=t(f"预计还需 {human_eta(eta)}"))
        else:
            self.progress_eta.configure(text=t("正在估算剩余时间"))

    def set_processing_finished_preview(self, original: Optional[Path], result: Path, info: str) -> None:
        self.preview.set_paths(original, result, info)
        self.preview.set_mode("compare")
