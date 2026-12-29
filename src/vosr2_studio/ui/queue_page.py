"""Persistent multi-task queue dashboard."""

from __future__ import annotations

from ..i18n import t

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import customtkinter as ctk
from PIL import Image

from ..registry import MODELS, human_eta
from .theme import (
    ACCENT,
    ACCENT_DARK,
    ACCENT_DIM,
    ACCENT_HOVER,
    BORDER,
    BORDER_SOFT,
    CARD,
    CARD_ALT,
    DANGER,
    DANGER_DIM,
    DANGER_LINE,
    DANGER_SOFT,
    DIM,
    EMPTY_ICON,
    font,
    HOVER,
    HOVER_2,
    INDIGO,
    INSET,
    MUTED,
    ROW_RUNNING,
    SCROLL,
    SCROLL_HOVER,
    SUCCESS,
    SUCCESS_SOFT,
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


_STATUS_TEXT = {
    "queued": "排队中",
    "running": "处理中",
    "done": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}


def _fmt_duration(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "—"
    if seconds < 60:
        return t(f"{seconds:.1f} 秒")
    return t(f"{int(seconds // 60)} 分 {int(seconds % 60):02d} 秒")


class QueuePage(ctk.CTkFrame):
    def __init__(self, master, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._signature: Any = None
        self._rows: Dict[str, Dict[str, Any]] = {}
        self._row_state: Dict[str, Dict[str, Any]] = {}
        self._empty_state: Optional[Dict[str, Any]] = None
        self._images: List[Any] = []
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self._build_header()
        self._build_banner()
        self._build_list()
        self.refresh()

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        header = flat(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        header.grid_columnconfigure(0, weight=1)
        left = flat(header)
        left.grid(row=0, column=0, sticky="w")
        label(left, t("任务队列"), size=26, weight="bold", color=TEXT).pack(anchor="w")
        label(
            left,
            t("多张图片排队处理，模型只加载一次；关闭软件后排队任务仍会保留。"),
            size=12,
            color=MUTED,
        ).pack(anchor="w", pady=(6, 0))
        self.clear_done_btn = secondary_button(
            header, t("清理已结束"), self.app.clear_finished_tasks, width=104, height=36
        )
        self.clear_done_btn.grid(row=0, column=1, sticky="e", padx=(0, 9))
        self.add_btn = primary_button(
            header, t("＋ 添加图片"), self.app.choose_files_for_queue, width=124, height=36
        )
        self.add_btn.grid(row=0, column=2, sticky="e")

    # ------------------------------------------------------------------ banner
    def _build_banner(self) -> None:
        banner = card(self, height=108, corner_radius=16)
        banner.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        banner.grid_propagate(False)
        banner.grid_columnconfigure(0, weight=0, minsize=304)
        banner.grid_columnconfigure(1, weight=1)
        self.banner = banner

        left = flat(banner)
        left.grid(row=0, column=0, sticky="nsew", padx=(18, 8), pady=13)
        self.banner_pill = pill(left, t("● 队列空闲"), fg_color=INSET, text_color=MUTED, size=10, height=24)
        self.banner_pill.pack(anchor="w")
        self.banner_title = label(left, t("队列空闲"), size=15, weight="bold", color=TEXT, anchor="w")
        self.banner_title.pack(anchor="w", pady=(6, 0))
        self.banner_sub = label(left, "", size=10, color=DIM, anchor="w", wraplength=286, justify="left")
        self.banner_sub.pack(anchor="w", pady=(2, 0))

        center = flat(banner)
        center.grid(row=0, column=1, sticky="ew", padx=(8, 10), pady=15)
        center.grid_columnconfigure(0, weight=1)
        top = flat(center)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(1, weight=1)
        label(top, t("当前任务进度"), size=10, color=MUTED).grid(row=0, column=0, sticky="w")
        self.banner_percent = label(top, "0%", size=12, weight="bold", color=ACCENT, anchor="e")
        self.banner_percent.grid(row=0, column=1, sticky="e")
        self.banner_bar = ctk.CTkProgressBar(
            center, height=9, corner_radius=5, fg_color=INSET, progress_color=ACCENT
        )
        self.banner_bar.grid(row=1, column=0, sticky="ew", pady=(8, 7))
        self.banner_bar.set(0.0)
        self.banner_meta = label(center, "", size=10, color=DIM, anchor="w")
        self.banner_meta.grid(row=2, column=0, sticky="w")

        right = flat(banner)
        right.grid(row=0, column=2, sticky="e", padx=(6, 16), pady=15)
        self.toggle_btn = primary_button(
            right, t("开始队列"), self.app.toggle_queue, width=102, height=36
        )
        self.toggle_btn.pack(side="left")
        self.cancel_btn = ctk.CTkButton(
            right,
            text=t("取消当前"),
            command=self.app.cancel_current_task,
            width=82,
            height=36,
            corner_radius=14,
            border_width=1,
            fg_color=DANGER_DIM,
            hover_color=DANGER_SOFT,
            border_color=DANGER_LINE,
            text_color=DANGER,
            font=font(11, "bold"),
        )
        self.cancel_btn.pack(side="left", padx=(7, 0))

    # -------------------------------------------------------------------- list
    def _build_list(self) -> None:
        self.list_card = card(self, corner_radius=17)
        self.list_card.grid(row=2, column=0, sticky="nsew")
        self.list_card.grid_columnconfigure(0, weight=1)
        self.list_card.grid_rowconfigure(0, weight=1)
        self.scroll = ctk.CTkScrollableFrame(
            self.list_card,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=SCROLL,
            scrollbar_button_hover_color=SCROLL_HOVER,
        )
        self.scroll.grid(row=0, column=0, sticky="nsew", padx=6, pady=8)
        self.scroll.grid_columnconfigure(0, weight=1)

    # -------------------------------------------------------------- empty state
    def _build_empty_state(self) -> None:
        empty = flat(self.scroll)
        empty.grid(row=0, column=0, sticky="nsew", pady=72)
        self._empty_state = {"frame": empty}
        label(empty, "≡", size=44, color=EMPTY_ICON).pack()
        label(empty, t("队列是空的"), size=18, weight="bold", color=TEXT_2).pack(pady=(10, 5))
        label(
            empty,
            t("一次选择多张图片，按顺序自动排队处理；期间可以继续浏览和添加任务。"),
            size=12,
            color=DIM,
        ).pack()
        row = flat(empty)
        row.pack(pady=(18, 0))
        primary_button(row, t("＋ 添加图片"), self.app.choose_files_for_queue, width=142, height=40).pack(side="left", padx=(0, 8))
        secondary_button(row, t("去图像超分页"), lambda: self.app.navigate("workspace"), width=132, height=40).pack(side="left")

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        tasks = self.app.tasks
        counts = {key: 0 for key in ("queued", "running", "done", "failed", "cancelled")}
        for task in tasks:
            counts[task.get("status", "queued")] = counts.get(task.get("status", "queued"), 0) + 1
        current = self.app.current_task()
        queued = counts["queued"]
        processing = self.app.processing

        signature = (
            tuple((t.get("id"), t.get("status"), t.get("thumbnail", ""), t.get("record_id", "")) for t in tasks),
            bool(self.app.queue_running),
            bool(self.app.queue_paused),
            self.app.current_task_id,
            bool(self.app._proc_cancelling) if processing else False,
        )
        if signature != self._signature:
            self._signature = signature
            self._sync_rows(tasks)

        # Update header/banner dynamic state.
        self.add_btn.configure(state="disabled" if self.app.download_state is not None else "normal")
        self.clear_done_btn.configure(state="normal" if (counts["done"] + counts["failed"] + counts["cancelled"]) > 0 else "disabled")

        if processing and current is not None:
            if self.app._proc_cancelling:
                self.banner_pill.configure(text=t("● 正在取消当前任务"), fg_color=DANGER_DIM, text_color=DANGER)
                self.banner_title.configure(text=t("正在安全停止推理进程…"))
            elif self.app.queue_paused:
                self.banner_pill.configure(text=t("● 正在暂停队列"), fg_color=WARNING_SOFT, text_color=WARNING)
                self.banner_title.configure(text=t("当前任务完成后暂停"))
            else:
                self.banner_pill.configure(text=t("● 正在处理"), fg_color=ACCENT_DIM, text_color=ACCENT)
                self.banner_title.configure(text=t(f"正在处理 · {truncate(str(current.get('input_name') or t('图片')), 24)}"))
            self.banner_sub.configure(text=truncate(t(str(current.get("stage_message") or t("正在准备…"))), 46))
            self.toggle_btn.configure(
                state="normal",
                text=t("继续队列") if self.app.queue_paused else t("暂停队列"),
                fg_color=INSET if self.app.queue_paused else ACCENT,
                hover_color=HOVER if self.app.queue_paused else ACCENT_HOVER,
                text_color=TEXT_2 if self.app.queue_paused else ACCENT_DARK,
                border_width=1 if self.app.queue_paused else 0,
                border_color=BORDER,
            )
            self.cancel_btn.pack(side="left", padx=(7, 0))
            self.cancel_btn.configure(
                state="disabled" if self.app._proc_cancelling else "normal",
                text=t("正在取消…") if self.app._proc_cancelling else t("取消当前"),
            )
            progress = max(0.0, min(1.0, float(current.get("progress", 0.0) or 0.0)))
            self.banner_bar.set(progress)
            self.banner_percent.configure(text=f"{int(progress * 100)}%")
            eta = current.get("eta_seconds")
            eta_text = t(f" · 当前任务预计还需 {human_eta(eta)}") if eta else ""
            self.banner_meta.configure(
                text=t(f"当前 {int(progress * 100)}%{eta_text}   ·   等待 {queued} 个")
            )
        elif queued > 0:
            self.cancel_btn.pack_forget()
            paused = bool(self.app.queue_paused)
            self.banner_pill.configure(
                text=t("Ⅱ 队列已暂停") if paused else t("● 等待开始"),
                fg_color=WARNING_SOFT if paused else INSET,
                text_color=WARNING if paused else TEXT_2,
            )
            self.banner_title.configure(text=t(f"队列已暂停 · {queued} 个任务等待") if paused else t(f"{queued} 个任务等待处理"))
            self.banner_sub.configure(
                text=t("点击「继续队列」从暂停处继续。") if paused else t("点击「开始队列」，模型只加载一次并按顺序处理。")
            )
            self.toggle_btn.configure(
                state="normal", text=t("继续队列") if paused else t("开始队列"),
                fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=ACCENT_DARK,
                border_width=0, border_color=BORDER,
            )
            self.banner_bar.set(0.0)
            self.banner_percent.configure(text=t("等待"))
            self.banner_meta.configure(text=t(f"等待 {queued} 个任务 · 已完成 {counts['done']} 个"))
        else:
            self.cancel_btn.pack_forget()
            self.banner_pill.configure(text=t("● 队列空闲"), fg_color=INSET, text_color=MUTED)
            self.banner_title.configure(text=t("队列已处理完毕") if tasks else t("还没有排队任务"))
            self.banner_sub.configure(
                text=t("可继续添加图片，或在上方查看已完成的结果。") if tasks else t("点击「添加图片」，或在图像超分页把图片加入队列。")
            )
            self.toggle_btn.configure(
                state="disabled", text=t("开始队列"),
                fg_color=HOVER_2, hover_color=HOVER_2, text_color_disabled=DIM,
                border_width=0, border_color=BORDER,
            )
            self.banner_bar.set(0.0)
            self.banner_percent.configure(text=t("空闲"))
            self.banner_meta.configure(
                text=t(f"已完成 {counts['done']} 个 · 失败 {counts['failed']} 个 · 已取消 {counts['cancelled']} 个")
            )

        self._update_dynamic_rows(tasks)

    # -------------------------------------------------------------------- rows
    def _rebuild_rows(self, tasks: List[Dict[str, Any]]) -> None:
        for child in self.scroll.winfo_children():
            child.destroy()
        self._rows.clear()
        self._row_state.clear()
        self._images.clear()
        if not tasks:
            self._build_empty_state()
            return
        for row_index, task in enumerate(tasks):
            self._build_row(row_index, task)

    def _sync_rows(self, tasks: List[Dict[str, Any]]) -> None:
        """Keep one row per task and only rebuild the rows that really changed.

        Rebuilding the whole list on every status change meant a batch queue
        paid the full widget cost on each finished image.
        """
        if not tasks:
            for state in self._row_state.values():
                try:
                    state["row"].destroy()
                except Exception:
                    pass
            self._row_state.clear()
            self._rows.clear()
            if self._empty_state is None or not self._empty_state.get("frame"):
                self._build_empty_state()
            else:
                self._empty_state["frame"].grid()
            return
        if self._empty_state is not None and self._empty_state.get("frame") is not None:
            self._empty_state["frame"].grid_remove()
        seen: set[str] = set()
        for index, task in enumerate(tasks):
            task_id = str(task.get("id"))
            seen.add(task_id)
            state_key = (str(task.get("status")), str(task.get("thumbnail") or ""), str(task.get("record_id") or ""))
            state = self._row_state.get(task_id)
            if state is None or state["key"] != state_key:
                if state is not None:
                    try:
                        state["row"].destroy()
                    except Exception:
                        pass
                    self._rows.pop(task_id, None)
                self._build_row(index, task)
                widgets = self._rows.get(task_id)
                if widgets is not None:
                    self._row_state[task_id] = {"key": state_key, "row": widgets["row"], "index": index}
            else:
                widgets = self._rows.get(task_id)
                if widgets is not None:
                    widgets["task"] = task
                    if state["index"] != index:
                        widgets["row"].grid(row=index, column=0, sticky="ew", padx=8, pady=4)
                        state["index"] = index
        for task_id in list(self._row_state):
            if task_id not in seen:
                try:
                    self._row_state[task_id]["row"].destroy()
                except Exception:
                    pass
                self._row_state.pop(task_id, None)
                self._rows.pop(task_id, None)

    def _status_colors(self, status: str):
        if status == "running":
            return ACCENT_DIM, ACCENT
        if status == "done":
            return SUCCESS_SOFT, SUCCESS
        if status == "failed":
            return DANGER_SOFT, DANGER
        if status == "cancelled":
            return WARNING_SOFT, WARNING
        return INSET, MUTED

    def _build_row(self, row_index: int, task: Dict[str, Any]) -> None:
        task_id = str(task["id"])
        status = str(task.get("status", "queued"))
        row = ctk.CTkFrame(
            self.scroll,
            fg_color=CARD_ALT,
            corner_radius=13,
            border_width=1,
            border_color=(ROW_RUNNING if status == "running" else BORDER_SOFT),
            height=106,
        )
        row.grid(row=row_index, column=0, sticky="ew", padx=8, pady=4)
        row.grid_propagate(False)
        row.grid_columnconfigure(1, weight=1)
        row.grid_rowconfigure(0, weight=1)

        # Thumbnail.
        thumb_widget = None
        thumb_path = task.get("thumbnail")
        if thumb_path and Path(str(thumb_path)).is_file():
            try:
                with Image.open(thumb_path) as opened:
                    thumb = opened.convert("RGB").resize((102, 68), Image.Resampling.LANCZOS)
                ctk_image = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=(102, 68))
                self._images.append(ctk_image)
                thumb_widget = ctk.CTkButton(
                    row, text="", image=ctk_image, width=102, height=68, corner_radius=16,
                    fg_color=INSET, hover_color=INSET, border_width=0,
                    command=lambda t=task.copy(): self._thumb_action(t),
                )
            except Exception:
                thumb_widget = None
        if thumb_widget is None:
            badge_text = MODELS.get(
                str(task.get("precision", "int4")), MODELS["int4"]
            ).badge
            thumb_widget = ctk.CTkButton(
                row, text=badge_text, width=102, height=68, corner_radius=16,
                fg_color=INSET, hover_color=INSET, border_width=0,
                text_color=DIM, font=font(11, "bold"),
                command=lambda t=task.copy(): self._thumb_action(t),
            )
        thumb_widget.grid(row=0, column=0, sticky="w", padx=(12, 12), pady=12)

        # Centre information column.
        center = flat(row)
        center.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=9)
        center.grid_columnconfigure(0, weight=1)
        top = flat(center)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(1, weight=1)
        name_box = flat(top)
        name_box.grid(row=0, column=0, sticky="w")
        label(name_box, truncate(str(task.get("input_name", t("图片"))), 34), size=13, weight="bold", color=TEXT, height=22).pack(side="left")
        pill(name_box, f"{task.get('scale', 4)}×", fg_color=ACCENT_DIM, text_color=ACCENT, size=10, height=22).pack(side="left", padx=(7, 0))
        fg, color = self._status_colors(status)
        pill(top, t(_STATUS_TEXT.get(status, status)), fg_color=fg, text_color=color, size=10, height=22, width=70).grid(row=0, column=2, sticky="e")

        precision = str(task.get("precision", "int4"))
        spec = MODELS.get(precision, MODELS["int4"])
        iw, ih = int(task.get("input_width") or 0), int(task.get("input_height") or 0)
        scale = int(task.get("scale", 4))
        out_w = task.get("output_width") or iw * scale
        out_h = task.get("output_height") or ih * scale
        seed_text = t(f"   ·   种子 {task.get('seed', 42)}") if spec.family == "vosr" else ""
        meta = (
            f"{iw}×{ih} → {out_w}×{out_h} px   ·   {t(spec.name)}{seed_text}"
            if iw and ih
            else f"{t(spec.name)}{seed_text}"
        )
        label(center, meta, size=10, color=MUTED, anchor="w", height=16).grid(row=1, column=0, sticky="ew", pady=(4, 3))

        detail = flat(center)
        detail.grid(row=2, column=0, sticky="ew")
        detail.grid_columnconfigure(0, weight=1)
        row_widgets: Dict[str, Any] = {"task": task, "row": row, "pill": None}
        if status == "running":
            self._rows[task_id] = row_widgets
            bar = ctk.CTkProgressBar(detail, height=5, corner_radius=3, fg_color=INSET, progress_color=ACCENT)
            bar.grid(row=0, column=0, sticky="ew", pady=(3, 4))
            bar.set(float(task.get("progress", 0) or 0))
            msg_row = flat(detail)
            msg_row.grid(row=1, column=0, sticky="ew")
            msg_row.grid_columnconfigure(0, weight=1)
            msg = label(msg_row, t(str(task.get("stage_message") or t("处理中…"))), size=10, color=TEXT_2, anchor="w", height=16)
            msg.grid(row=0, column=0, sticky="w")
            percent = label(msg_row, f"{int(float(task.get('progress', 0) or 0) * 100)}%", size=10, weight="bold", color=ACCENT, anchor="e", height=16)
            percent.grid(row=0, column=1, sticky="e")
            row_widgets.update({"bar": bar, "message": msg, "percent": percent})
        elif status == "failed":
            label(detail, truncate(str(task.get("error") or t("处理失败")), 68), size=10, color=DANGER, anchor="w", height=18).grid(row=0, column=0, sticky="w")
            self._rows[task_id] = row_widgets
        elif status == "done":
            done_text = (
                t(f"完成 · {_fmt_duration(task.get('duration_s'))} · {task.get('tiles') or '—'} 个图块"
                f" · {truncate(t(str(task.get('provider_label') or '本地推理')), 28)}")
            )
            label(detail, done_text, size=10, color=SUCCESS, anchor="w", height=18).grid(row=0, column=0, sticky="w")
            self._rows[task_id] = row_widgets
        elif status == "cancelled":
            label(detail, t("已取消，未生成成品"), size=10, color=WARNING, anchor="w", height=18).grid(row=0, column=0, sticky="w")
            self._rows[task_id] = row_widgets
        else:
            self._rows[task_id] = row_widgets

        # Action buttons.
        actions = flat(row)
        actions.grid(row=0, column=2, sticky="e", padx=(0, 10), pady=10)
        if status == "queued":
            ghost_button(actions, t("移除"), lambda t=task_id: self.app.remove_task(t), width=58, height=30).pack(side="right")
        elif status == "running":
            cancel = ctk.CTkButton(
                actions, text=t("取消当前"), command=self.app.cancel_current_task,
                width=76, height=32, corner_radius=12, border_width=1,
                fg_color=DANGER_DIM, hover_color=DANGER_SOFT, border_color=DANGER_LINE,
                text_color=DANGER, font=font(11, "bold"),
            )
            cancel.pack(side="right")
            row_widgets["cancel_btn"] = cancel
        elif status == "done":
            view_btn = secondary_button(actions, t("查看对比"), lambda t=task.copy(): self.app.open_task_result(t), width=74, height=30)
            view_btn.pack(side="right", padx=(5, 0))
            ghost_button(actions, t("打开文件"), lambda t=task.copy(): self.app.open_file(t.get("output_path")), width=64, height=30).pack(side="right")
        else:
            primary_button(actions, t("重试"), lambda t=task_id: self.app.retry_task(t), width=62, height=32).pack(side="right", padx=(5, 0))
            ghost_button(actions, t("移除"), lambda t=task_id: self.app.remove_task(t), width=52, height=30).pack(side="right")

    def _thumb_action(self, task: Dict[str, Any]) -> None:
        if task.get("status") == "done" and task.get("output_path"):
            self.app.open_task_result(task)
        else:
            input_path = task.get("input_path")
            if input_path and Path(str(input_path)).is_file():
                self.app.select_image(input_path)
            else:
                self.app.show_toast(t("原图文件已被移动或删除"), kind="warning")

    def _update_dynamic_rows(self, tasks: List[Dict[str, Any]]) -> None:
        for task in tasks:
            if task.get("status") != "running":
                continue
            widgets = self._rows.get(str(task["id"]))
            if not widgets or "bar" not in widgets:
                continue
            progress = max(0.0, min(1.0, float(task.get("progress", 0.0) or 0.0)))
            try:
                widgets["bar"].set(progress)
                widgets["percent"].configure(text=f"{int(progress * 100)}%")
                eta = task.get("eta_seconds")
                msg = t(str(task.get("stage_message") or t("处理中…")))
                widgets["message"].configure(text=truncate(msg, 54))
                widgets["row"].configure(border_color=ROW_RUNNING)
            except Exception:
                pass
