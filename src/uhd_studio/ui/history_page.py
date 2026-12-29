"""Finished images: a thumbnail history stored entirely on this computer."""

from __future__ import annotations

from ..i18n import t

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import customtkinter as ctk
from PIL import Image

from ..registry import LEGACY_MODEL_NAMES, MODELS
from .theme import (
    ACCENT,
    ACCENT_DARK,
    ACCENT_DIM,
    BORDER,
    BORDER_SOFT,
    CARD,
    CARD_ALT,
    DANGER,
    DANGER_DIM,
    DIM,
    EMPTY_ICON,
    font,
    INDIGO,
    INSET,
    MUTED,
    SCROLL,
    SCROLL_HOVER,
    SUCCESS,
    TEXT,
    TEXT_2,
    truncate,
    WARNING,
    WARNING_SOFT,
)
from .widgets import (
    card,
    flat,
    ghost_button,
    label,
    pill,
    primary_button,
    secondary_button,
)


def _fmt_timestamp(value: Any) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(value)))
    except (TypeError, ValueError, OSError):
        return "—"


def _fmt_elapsed(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "—"
    if seconds < 60:
        return t(f"{seconds:.1f} 秒")
    return t(f"{int(seconds // 60)} 分 {int(seconds % 60):02d} 秒")


class HistoryPage(ctk.CTkFrame):
    def __init__(self, master, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._images: List[Any] = []
        self._rows: List[Dict[str, Any]] = []
        self._empty: Optional[Dict[str, Any]] = None
        self._signature: Tuple[Any, ...] = ()
        self._fill_job: Optional[str] = None
        self._pending: List[Dict[str, Any]] = []
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_list_container()
        self.refresh()

    def _build_header(self) -> None:
        header = flat(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        header.grid_columnconfigure(0, weight=1)
        left = flat(header)
        left.grid(row=0, column=0, sticky="w")
        label(left, t("处理记录"), size=26, weight="bold", color=TEXT).pack(anchor="w")
        label(
            left,
            t("所有成品都保存在本机输出目录。点击缩略图可回到画布查看原图与成品对比。"),
            size=12,
            color=MUTED,
        ).pack(anchor="w", pady=(6, 0))
        self.count_label = label(header, "", size=12, color=MUTED)
        self.count_label.grid(row=0, column=1, sticky="e", padx=(0, 12))
        self.clear_btn = secondary_button(header, t("清空记录"), self._clear_history, width=96, height=34)
        self.clear_btn.grid(row=0, column=2, sticky="e")

    def _build_list_container(self) -> None:
        self.list_card = card(self, corner_radius=17)
        self.list_card.grid(row=1, column=0, sticky="nsew")
        self.list_card.grid_columnconfigure(0, weight=1)
        self.list_card.grid_rowconfigure(0, weight=1)
        self.scroll = ctk.CTkScrollableFrame(
            self.list_card,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=SCROLL,
            scrollbar_button_hover_color=SCROLL_HOVER,
        )
        self.scroll.grid(row=0, column=0, sticky="nsew", padx=8, pady=10)
        self.scroll.grid_columnconfigure(0, weight=1)

    def _clear_history(self) -> None:
        if not self.app.store.load_history():
            return
        if self.app.confirm(
            t("清空处理记录"),
            t("只清空软件里的记录列表，不会删除输出文件夹中的图片。\n\n确定要继续吗？"),
        ):
            self.app.store.save_history([])
            self.refresh()
            self.app.workspace.refresh(full=True)
            self.app.show_toast(t("处理记录已清空，成品文件仍然保留"), kind="success")

    def _remove_record(self, record: Dict[str, Any]) -> None:
        items = [
            item for item in self.app.store.load_history()
            if item.get("id") != record.get("id")
        ]
        self.app.store.save_history(items)
        self.refresh()
        self.app.show_toast(t("已从记录中移除，成品文件仍然保留"), kind="success")

    def refresh(self, force: bool = False) -> None:
        records = self.app.store.load_history()
        base_id = str(getattr(self.app, "_compare_base_id", "") or "")
        if base_id and not any(str(record.get("id")) == base_id for record in records):
            self.app._compare_base_id = None
            base_id = ""
        signature = (
            base_id,
            tuple(
                (
                    str(record.get("id")),
                    str(record.get("thumbnail") or ""),
                    str(record.get("output_path") or ""),
                    str(record.get("scale")),
                )
                for record in records
            ),
        )
        self.count_label.configure(text=t(f"共 {len(records)} 个成品"))
        self.clear_btn.configure(state="normal" if records else "disabled")
        if not force and signature == self._signature:
            return
        self._signature = signature
        self._cancel_fill()
        self._show_empty_state(not records)
        if not records:
            for row in self._rows:
                row["frame"].grid_remove()
            return
        # Reuse existing rows; only the rows we have never built are created,
        # and those are created in small batches so the window stays alive.
        for index, record in enumerate(records):
            if index < len(self._rows):
                self._update_row(self._rows[index], record)
        self._pending = records[len(self._rows):]
        self._fill_rows()
        for index in range(len(records), len(self._rows)):
            self._rows[index]["frame"].grid_remove()

    def _cancel_fill(self) -> None:
        if self._fill_job is not None:
            try:
                self.after_cancel(self._fill_job)
            except Exception:
                pass
            self._fill_job = None

    def _fill_rows(self) -> None:
        self._fill_job = None
        batch = 6
        while self._pending and batch > 0:
            record = self._pending.pop(0)
            index = len(self._rows)
            row = self._create_row(index)
            self._update_row(row, record)
            self._rows.append(row)
            batch -= 1
        if self._pending:
            self._fill_job = self.after(16, self._fill_rows)

    def _show_empty_state(self, visible: bool) -> None:
        if visible and self._empty is None:
            empty = flat(self.scroll)
            empty.grid(row=0, column=0, sticky="nsew", pady=110)
            label(empty, "▧", size=42, color=EMPTY_ICON).pack()
            label(empty, t("还没有处理记录"), size=17, weight="bold", color=TEXT_2).pack(pady=(12, 5))
            label(
                empty,
                t("回到「图像超分」，选择一张图片并开始第一次超清放大。"),
                size=12,
                color=DIM,
            ).pack()
            primary_button(
                empty, t("去放大第一张图片"), lambda: self.app.navigate("workspace"), width=190, height=40
            ).pack(pady=(18, 0))
            self._empty = {"frame": empty}
        if self._empty is not None:
            if visible:
                self._empty["frame"].grid()
            else:
                self._empty["frame"].grid_remove()

    def _create_row(self, row_index: int) -> Dict[str, Any]:
        row = ctk.CTkFrame(
            self.scroll,
            fg_color=CARD_ALT,
            corner_radius=13,
            border_width=1,
            border_color=BORDER_SOFT,
            height=150,
        )
        row.grid(row=row_index, column=0, sticky="ew", padx=8, pady=5)
        row.grid_propagate(False)
        row.grid_columnconfigure(1, weight=1)
        row.grid_rowconfigure(0, weight=1)

        holder: Dict[str, Any] = {"index": row_index, "frame": row, "record": None, "thumb_key": None}

        thumb = ctk.CTkButton(
            row, text="", width=184, height=104, corner_radius=16,
            fg_color=INSET, hover_color=INSET, border_width=0,
            command=lambda: self._open_row(holder),
        )
        thumb.grid(row=0, column=0, sticky="w", padx=14, pady=14)
        holder["thumb"] = thumb

        center = flat(row)
        center.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=12)
        center.grid_columnconfigure(0, weight=1)
        top = flat(center)
        top.grid(row=0, column=0, sticky="ew")
        name = label(top, "", size=14, weight="bold", color=TEXT)
        name.pack(side="left")
        scale_pill = pill(top, "", fg_color=ACCENT_DIM, text_color=ACCENT, size=10, height=23)
        scale_pill.pack(side="left", padx=(9, 0))
        missing_pill = pill(top, t("文件已移动或删除"), fg_color=WARNING_SOFT, text_color=WARNING, size=10, height=23)
        detail = label(center, "", size=11, color=TEXT_2, anchor="w")
        detail.grid(row=1, column=0, sticky="ew", pady=(7, 0))
        meta = label(center, "", size=10, color=DIM, anchor="w")
        meta.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        holder.update({"top": top, "name": name, "scale_pill": scale_pill, "missing_pill": missing_pill, "detail": detail, "meta": meta})

        actions = flat(row)
        actions.grid(row=0, column=2, sticky="e", padx=(0, 14), pady=12)
        view_btn = secondary_button(actions, t("原图对比"), lambda: self._open_row(holder), width=82, height=32)
        view_btn.pack(side="top", anchor="e", pady=(0, 5))
        compare_btn = ghost_button(
            actions, t("成品对比"), lambda: self._compare_action(holder),
            width=82, height=28,
        )
        compare_btn.pack(side="top", anchor="e")
        holder["compare_btn"] = compare_btn
        file_btn = ghost_button(
            actions, t("打开成品"), lambda: self.app.open_file((holder.get("record") or {}).get("output_path")),
            width=82, height=28,
        )
        file_btn.pack(side="top", anchor="e")
        remove_btn = ghost_button(
            actions, t("移除记录"), lambda: self._remove_record(holder.get("record") or {}),
            width=82, height=28, text_color=DIM,
        )
        remove_btn.pack(side="top", anchor="e")
        return holder

    def _open_row(self, holder: Dict[str, Any]) -> None:
        record = holder.get("record")
        if record:
            self.app.open_record(record)

    def _compare_action(self, holder: Dict[str, Any]) -> None:
        record = holder.get("record") or {}
        record_id = str(record.get("id") or "")
        if not record_id:
            return
        base_id = str(getattr(self.app, "_compare_base_id", "") or "")
        if base_id != record_id:
            output = Path(str(record.get("output_path") or ""))
            if not output.is_file():
                self.app.show_toast(t("成品文件已被移动或删除，无法对比"), kind="warning")
                return
        if base_id and base_id != record_id:
            base = self.app.compare_base_record()
            if base is None:
                self.app._compare_base_id = None
                self.refresh(force=True)
                return
            if self.app.open_product_compare(base, record):
                # Once the comparison canvas opens the selection served its
                # purpose; clear it so returning to history starts fresh.
                self.app._compare_base_id = None
                self.refresh(force=True)
            return
        if base_id == record_id:
            self.app._compare_base_id = None
            self.refresh(force=True)
            self.app.show_toast(t("已取消对比基准"), kind="info", duration=2400)
            return
        self.app._compare_base_id = record_id
        self.refresh(force=True)
        self.app.show_toast(
            t("已选为对比基准，去另一条成品点「去对比」"),
            kind="info",
            duration=4200,
        )

    def _update_compare_button(self, holder: Dict[str, Any], record: Dict[str, Any]) -> None:
        button = holder.get("compare_btn")
        if button is None:
            return
        base_id = str(getattr(self.app, "_compare_base_id", "") or "")
        record_id = str(record.get("id") or "")
        frame = holder.get("frame")
        if frame is not None:
            frame.configure(border_color=ACCENT if base_id == record_id else BORDER_SOFT)
        if base_id and base_id == record_id:
            button.configure(text=t("取消选择"), text_color=ACCENT)
        elif base_id:
            button.configure(text=t("去对比"), text_color=TEXT_2)
        else:
            button.configure(text=t("成品对比"), text_color=TEXT_2)

    def _update_row(self, holder: Dict[str, Any], record: Dict[str, Any]) -> None:
        holder["record"] = record
        frame = holder["frame"]
        if not frame.winfo_ismapped():
            frame.grid()
        output_path = Path(str(record.get("output_path", "")))
        exists = output_path.is_file()

        thumb_path = record.get("thumbnail")
        key = str(thumb_path) if thumb_path and Path(str(thumb_path)).is_file() else ""
        thumb = holder["thumb"]
        if key and key != holder["thumb_key"]:
            try:
                with Image.open(str(thumb_path)) as opened:
                    thumb_image = opened.convert("RGB").resize((184, 104), Image.Resampling.LANCZOS)
                ctk_image = ctk.CTkImage(light_image=thumb_image, dark_image=thumb_image, size=(184, 104))
                self._images.append(ctk_image)
                thumb.configure(image=ctk_image, text="")
                holder["thumb_key"] = key
            except Exception:
                key = ""
        if not key and holder["thumb_key"] != "placeholder":
            precision_key = str(record.get("precision", "int4"))
            if precision_key in LEGACY_MODEL_NAMES:
                badge_text = "Flash"
            else:
                badge_text = MODELS.get(precision_key, MODELS["int4"]).badge
            thumb.configure(image=None, text=badge_text, text_color=DIM, font=font(14, "bold"))
            holder["thumb_key"] = "placeholder"

        name = str(record.get("input_name") or Path(str(record.get("input_path", ""))).name or t("图片"))
        holder["name"].configure(text=truncate(name, 38))
        holder["scale_pill"].configure(text=t(f"{record.get('scale', 4)}×  成品"))
        if exists:
            holder["missing_pill"].pack_forget()
        elif not holder["missing_pill"].winfo_ismapped():
            holder["missing_pill"].pack(side="left", padx=(7, 0))

        precision = str(record.get("precision", "int4"))
        precision_name = t(LEGACY_MODEL_NAMES.get(precision) or MODELS.get(precision, MODELS["int4"]).name)
        holder["detail"].configure(
            text=(
                f"{record.get('width', '?')} × {record.get('height', '?')} px    ·    "
                f"{precision_name}    ·    {_fmt_elapsed(record.get('elapsed_s'))}    ·    "
                f"{truncate(str(output_path.name), 42)}"
            )
        )
        provider = f"   ·   {record.get('provider')}" if record.get("provider") else ""
        holder["meta"].configure(
            text=(
                t(f"完成于 {_fmt_timestamp(record.get('timestamp'))}{provider}"
                f"   ·   原图 {truncate(str(record.get('input_name', '—')), 28)}")
            )
        )
        self._update_compare_button(holder, record)

