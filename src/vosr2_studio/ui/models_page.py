"""Model center: model cards and the high-speed download dashboard."""

from __future__ import annotations

from ..i18n import t

import time
import webbrowser
from pathlib import Path
from typing import Any, Dict

import customtkinter as ctk

from ..cuda_downloader import cuda_work_bytes, total_download_bytes
from ..cuda_runtime import cuda_ready, has_nvidia_driver, is_cuda_runtime_installed
from ..downloader import DownloadProgress, DownloadCancelled
from ..ai_runtime import AIRuntime, runtime_root
from ..ai_runtime import ESTIMATED_BYTES as RUNTIME_BYTES
from ..registry import (
    MIRRORS,
    MODEL_ORDER,
    MODELS,
    SOURCE_URL,
    human_bytes,
    human_eta,
    human_speed,
    scales_for,
)
from .dropdown import ThemedOptionMenu
from .theme import (
    ACCENT,
    ACCENT_ALT,
    ACCENT_DARK,
    ACCENT_DIM,
    ACCENT_HOVER,
    AMBER_TEXT,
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
    HOVER_STRONG,
    INDIGO,
    INFO_SOFT,
    INSET,
    MAGENTA_TEXT,
    MUTED,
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
    hline,
    label,
    pill,
    primary_button,
    secondary_button,
)


MIRROR_LABEL_TO_KEY = {
    "智能加速（推荐）": "auto",
    "国内加速 · 线路 A": "hf-mirror.net",
    "国内加速 · 线路 B": "hf-mirror.com",
    "Hugging Face 官方源": "huggingface.co",
}
MIRROR_KEY_TO_LABEL = {v: k for k, v in MIRROR_LABEL_TO_KEY.items()}


def mirror_label(key: str) -> str:
    return t(MIRROR_KEY_TO_LABEL.get(key, "智能加速（推荐）"))


def mirror_key_from_label(label_value: str) -> str:
    if label_value in MIRROR_LABEL_TO_KEY:
        return MIRROR_LABEL_TO_KEY[label_value]
    for key, source in MIRROR_LABEL_TO_KEY.items():
        if t(source) == label_value:
            return key
    return "auto"


class ModelCenterPage(ctk.CTkFrame):
    def __init__(self, master, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._model_widgets: Dict[str, Dict[str, Any]] = {}
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self._build_header()
        self._build_hero()
        self._build_cards()
        self._build_download_panel()
        self.refresh()

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        header = flat(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        header.grid_columnconfigure(0, weight=1)
        left = flat(header)
        left.grid(row=0, column=0, sticky="w")
        label(left, t("模型中心"), size=26, weight="bold", color=TEXT).pack(anchor="w")
        label(
            left,
            t("VOSR 2.0 一步生成 + Real-ESRGAN / UltraSharp V2 / Kandinsky ImageSR 2.0（含 INT8 ConvRot） · 各模型独立倍率档位 · 软件内直接下载与校验"),
            size=12,
            color=MUTED,
        ).pack(anchor="w", pady=(6, 0))
        secondary_button(header, t("打开模型目录"), self._open_model_dir, width=126, height=34).grid(
            row=0, column=1, sticky="e"
        )

    # -------------------------------------------------------------------- hero
    def _build_hero(self) -> None:
        hero = card(self, height=94, corner_radius=16)
        hero.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        hero.grid_propagate(False)
        hero.grid_columnconfigure((0, 1, 2), weight=1)
        items = [
            (t("1–3 档"), t("各模型独立倍率档位"), "VOSR2 4× · Ultra 2/3/4× · Kandinsky 1/2/4×"),
            ("1.4B", t("VOSR 视觉生成模型"), "DINOv2 + Qwen VAE + LightningDiT"),
        ]
        for column, (value, title, sub) in enumerate(items):
            box = flat(hero)
            box.grid(row=0, column=column, sticky="nsew", padx=(16 if column == 0 else 16, 8), pady=13)
            box.grid_columnconfigure(1, weight=1)
            label(box, value, size=22, weight="bold", color=ACCENT if column == 0 else ACCENT_ALT).grid(
                row=0, column=0, rowspan=2, sticky="w", padx=(0, 12)
            )
            label(box, title, size=12, weight="bold", color=TEXT).grid(row=0, column=1, sticky="w")
            label(box, sub, size=10, color=DIM).grid(row=1, column=1, sticky="w", pady=(2, 0))
            ctk.CTkFrame(hero, width=1, fg_color=BORDER_SOFT).grid(
                row=0, column=column, sticky="e", pady=14
            )
        # Third slot is an interactive CUDA accelerator module. CUDA cannot be
        # chosen from the provider dropdown; it activates automatically in
        # "自动" mode once this optional component is installed.
        box = flat(hero)
        box.grid(row=0, column=2, sticky="nsew", padx=(16, 14), pady=10)
        box.grid_columnconfigure(1, weight=1)
        self.cuda_big_label = label(box, "CUDA", size=18, weight="bold", color=ACCENT_ALT)
        self.cuda_big_label.grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 10))
        title_row = flat(box)
        title_row.grid(row=0, column=1, sticky="ew")
        title_row.grid_columnconfigure(0, weight=1)
        self.cuda_title_label = label(
            title_row, t("CUDA 加速组件"), size=12, weight="bold", color=TEXT, anchor="w"
        )
        self.cuda_title_label.grid(row=0, column=0, sticky="w")
        self.cuda_action_btn = ctk.CTkButton(
            title_row,
            text=t("下载"),
            command=self._on_cuda_action,
            width=62,
            height=24,
            corner_radius=9,
            border_width=0,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            text_color=ACCENT_DARK,
            text_color_disabled=MUTED,
            font=font(10, "bold"),
        )
        self.cuda_action_btn.grid(row=0, column=1, sticky="e", padx=(6, 0))
        self.cuda_status_label = label(
            box, "", size=10, color=DIM, anchor="w"
        )
        self.cuda_status_label.grid(row=1, column=1, columnspan=2, sticky="w", pady=(2, 0))
        self.cuda_progress_bar = ctk.CTkProgressBar(
            box, height=4, corner_radius=2, fg_color=INSET, progress_color=ACCENT_ALT
        )
        self.cuda_progress_bar.grid(row=2, column=1, columnspan=2, sticky="ew", pady=(4, 0))
        self.cuda_progress_bar.set(0.0)
        self.cuda_progress_bar.grid_remove()

    def _on_cuda_action(self) -> None:
        if self.app.cuda_state is not None:
            if not self.app.cuda_state.get("cancelling"):
                self.app.cancel_cuda_download()
            return
        if is_cuda_runtime_installed():
            self.app.remove_cuda_runtime()
        else:
            self.app.start_cuda_download()

    def _refresh_cuda_module(self) -> None:
        app = self.app
        state = app.cuda_state
        p = app.cuda_progress
        installed = is_cuda_runtime_installed()
        if state is not None:
            fraction = p.fraction if p is not None else 0.0
            pct = int(max(0.0, min(1.0, fraction)) * 100)
            stage_text = {
                "probing": t("测速中"),
                "downloading": t(f"下载 {pct}%"),
                "verifying": t(f"校验 {pct}%"),
                "extracting": t(f"安装 {pct}%"),
            }.get(p.stage if p else "", f"{pct}%")
            self.cuda_big_label.configure(text="CUDA", text_color=ACCENT_ALT)
            self.cuda_title_label.configure(text=t(f"CUDA 加速组件 · {stage_text}"))
            if p is not None:
                if p.stage == "downloading":
                    status = (
                        f"{human_bytes(p.done_bytes)} / {human_bytes(p.total_bytes)}"
                        f" · {human_speed(p.speed_bps)}"
                    )
                else:
                    status = p.message or t("正在处理…")
                if p.mirror_label and p.stage == "downloading":
                    status += f" · {p.mirror_label}"
            else:
                status = t("正在准备下载…")
            self.cuda_status_label.configure(text=truncate(status, 40), text_color=ACCENT_ALT)
            self.cuda_progress_bar.grid()
            self.cuda_progress_bar.configure(progress_color=ACCENT_ALT)
            self.cuda_progress_bar.set(max(0.0, min(1.0, fraction)))
            if state.get("cancelling"):
                self.cuda_action_btn.configure(
                    state="disabled", text=t("暂停中"), fg_color=INSET, text_color_disabled=MUTED
                )
            else:
                self.cuda_action_btn.configure(
                    state="normal",
                    text=t("暂停"),
                    fg_color=INSET,
                    hover_color=HOVER,
                    text_color=TEXT_2,
                    border_width=1,
                    border_color=BORDER,
                )
            return
        self.cuda_progress_bar.grid_remove()
        driver = has_nvidia_driver()
        if installed:
            self.cuda_big_label.configure(text="CUDA", text_color=SUCCESS)
            self.cuda_title_label.configure(text=t("CUDA 加速组件已安装"))
            if driver:
                status = t("自动模式将优先使用 CUDA GPU")
                color = SUCCESS
            else:
                status = t("未检测到 NVIDIA 驱动，当前将回退")
                color = WARNING
            self.cuda_status_label.configure(text=status, text_color=color)
            self.cuda_action_btn.configure(
                state="normal",
                text=t("移除"),
                fg_color=INSET,
                hover_color=INFO_SOFT,
                text_color=MUTED,
                border_width=1,
                border_color=BORDER_SOFT,
            )
            return
        cached, total = cuda_work_bytes()
        self.cuda_big_label.configure(text="CUDA", text_color=ACCENT_ALT)
        if cached > 0:
            self.cuda_title_label.configure(text=t("CUDA 加速组件（可继续）"))
            self.cuda_status_label.configure(
                text=truncate(t(f"已缓存 {human_bytes(cached)} / {human_bytes(total)}"), 22),
                text_color=WARNING,
            )
            button_text = t("继续")
        else:
            self.cuda_title_label.configure(text=t("CUDA 加速组件（可选）"))
            note = t(f"约 {human_bytes(total)} · 让本地超分模型都用 GPU")
            if not driver:
                note = t(f"约 {human_bytes(total)} · 未检测到 NVIDIA 驱动")
            self.cuda_status_label.configure(text=truncate(note, 22), text_color=DIM)
            button_text = t("下载")
        self.cuda_action_btn.configure(
            state="normal",
            text=button_text,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            text_color=ACCENT_DARK,
            border_width=0,
        )

    # ------------------------------------------------------------------- cards
    def _build_cards(self) -> None:
        row = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=SCROLL,
            scrollbar_button_hover_color=SCROLL_HOVER,
        )
        row.grid(row=2, column=0, sticky="nsew", pady=(0, 12))
        self.cards_frame = row
        row.grid_columnconfigure((0, 1), weight=1, uniform="model")
        badge_styles = {
            "int4": (SUCCESS_SOFT, ACCENT),
            "int8": (INFO_SOFT, ACCENT_ALT),
            "realesrgan": (WARNING_SOFT, AMBER_TEXT),
            "ultrasharp": (DANGER_SOFT, MAGENTA_TEXT),
            "kandinsky": (INFO_SOFT, ACCENT_ALT),
            "kandinsky_int8": (SUCCESS_SOFT, SUCCESS),
        }
        for index, key in enumerate(MODEL_ORDER):
            spec = MODELS[key]
            accent = spec.accent
            model_row, column = divmod(index, 2)
            model_card = card(row, corner_radius=17)
            model_card.grid(
                row=model_row, column=column, sticky="nsew",
                padx=(0 if column == 0 else 7, 0 if column == 1 else 7),
                pady=(0, 14),
            )
            model_card.grid_columnconfigure(0, weight=1)
            inner = flat(model_card)
            inner.grid(row=0, column=0, sticky="nsew", padx=18, pady=14)
            inner.grid_columnconfigure(0, weight=1)
            inner.grid_rowconfigure(5, weight=1)

            top = flat(inner)
            top.grid(row=0, column=0, sticky="ew")
            top.grid_columnconfigure(0, weight=1)
            title_box = flat(top)
            title_box.grid(row=0, column=0, sticky="w")
            label(title_box, t(spec.name), size=18, weight="bold", color=TEXT).pack(side="left")
            badge_fg, badge_text = badge_styles.get(key, (INFO_SOFT, ACCENT_ALT))
            pill(
                title_box,
                spec.badge,
                fg_color=badge_fg,
                text_color=badge_text,
                size=10,
                height=23,
                width=78,
            ).pack(side="left", padx=(9, 0))
            status = pill(top, t("未下载"), fg_color=INSET, text_color=MUTED, size=11, height=26, width=106)
            status.grid(row=0, column=1, sticky="e")

            label(inner, t(spec.tagline), size=12, weight="bold", color=accent).grid(
                row=1, column=0, sticky="w", pady=(8, 5)
            )
            label(
                inner, t(spec.description), size=11, color=TEXT_2,
                justify="left", anchor="w", wraplength=390
            ).grid(row=2, column=0, sticky="ew")

            metrics = ctk.CTkFrame(inner, fg_color=CARD_ALT, corner_radius=11, border_width=1, border_color=BORDER_SOFT)
            metrics.grid(row=3, column=0, sticky="ew", pady=(10, 0))
            metrics.grid_columnconfigure(1, weight=1)
            file_unit = t("个 ONNX 图") if spec.family == "vosr" else t("个模型文件")
            metric_rows = [
                (t("模型体积"), f"{human_bytes(spec.total_bytes)} · {len(spec.files)} {file_unit}"),
                (
                    t("支持倍率"),
                    t(f"{' / '.join(f'{value}×' for value in scales_for(key))}（{len(scales_for(key))} 档可选）"),
                ),
                (t("显存建议"), t(spec.vram_hint)),
                (t("画质特点"), t(spec.quality_hint)),
            ]
            last_metric = len(metric_rows) - 1
            for r, (k, v) in enumerate(metric_rows):
                top_pad = 7 if r == 0 else 2
                bottom_pad = 7 if r == last_metric else 2
                label(metrics, k, size=10, color=DIM).grid(
                    row=r, column=0, sticky="w", padx=(12, 16), pady=(top_pad, bottom_pad)
                )
                label(metrics, v, size=10, color=TEXT_2).grid(
                    row=r, column=1, sticky="w", padx=(0, 10), pady=(top_pad, bottom_pad)
                )

            spacer = flat(inner, height=6)
            spacer.grid(row=4, column=0)
            footer = flat(inner)
            footer.grid(row=5, column=0, sticky="sew", pady=(14, 0))
            footer.grid_columnconfigure(0, weight=1)
            action = primary_button(footer, t("下载模型"), lambda k=key: self._start_or_select(k), height=38, width=180)
            action.grid(row=0, column=0, sticky="ew", padx=(0, 8))
            remove = ghost_button(footer, t("移除"), lambda k=key: self.app.delete_model(k), height=34, width=52, text_color=DIM)
            remove.grid(row=0, column=1, sticky="e")
            self._model_widgets[key] = {
                "card": model_card,
                "status": status,
                "action": action,
                "remove": remove,
            }

    # ---------------------------------------------------------- download engine
    def _build_download_panel(self) -> None:
        panel = card(self, height=184, corner_radius=16)
        panel.grid(row=3, column=0, sticky="ew")
        panel.grid_propagate(False)
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(1, weight=1)
        self.download_panel = panel

        header = flat(panel)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(14, 2))
        header.grid_columnconfigure(1, weight=1)
        label(header, t("极速下载引擎"), size=14, weight="bold", color=TEXT).grid(row=0, column=0, sticky="w")
        chips = flat(header)
        chips.grid(row=0, column=2, sticky="e")
        self.chip_threads = pill(chips, t("16 线程分片"), fg_color=SUCCESS_SOFT, text_color=ACCENT, size=10, height=25, width=92)
        self.chip_threads.pack(side="left", padx=4)
        for text in (t("断点续传"), t("SHA-256 校验")):
            pill(chips, text, fg_color=INSET, text_color=MUTED, size=10, height=25, width=90).pack(side="left", padx=4)

        self.panel_body = flat(panel)
        self.panel_body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(2, 12))
        self.panel_body.grid_columnconfigure(0, weight=1)
        self.panel_body.grid_rowconfigure(0, weight=1)
        self._build_panel_idle()
        self._build_panel_active()
        self.idle_panel.tkraise()

    def _build_panel_idle(self) -> None:
        idle = flat(self.panel_body)
        idle.grid(row=0, column=0, sticky="nsew")
        idle.grid_columnconfigure(0, weight=1)
        self.idle_panel = idle

        controls = flat(idle)
        controls.grid(row=0, column=0, sticky="ew", pady=(5, 3))
        label(controls, t("下载线路"), size=11, color=MUTED).pack(side="left")
        self.mirror_var = ctk.StringVar(value=mirror_label(self.app.store.config.mirror))
        self.mirror_menu = ThemedOptionMenu(
            controls,
            variable=self.mirror_var,
            values=[t(v) for v in MIRROR_LABEL_TO_KEY.keys()],
            width=190,
            height=33,
            corner_radius=12,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_mirror_change,
        )
        self.mirror_menu.pack(side="left", padx=(8, 20))
        label(controls, t("并行连接"), size=11, color=MUTED).pack(side="left")
        self.thread_var = ctk.StringVar(value=t(f"{self.app.store.config.connections} 线程"))
        self.thread_menu = ThemedOptionMenu(
            controls,
            variable=self.thread_var,
            values=[t(f"{n} 线程") for n in (8, 12, 16, 24)],
            width=100,
            height=33,
            corner_radius=12,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_threads_change,
        )
        self.thread_menu.pack(side="left", padx=(8, 0))
        self.mirror_note = label(idle, t("智能加速会同时测试全部线路，自动选择最快的可用镜像。"), size=11, color=DIM, anchor="w")
        self.mirror_note.grid(row=1, column=0, sticky="ew", pady=(3, 6))

        path_row = flat(idle)
        path_row.grid(row=2, column=0, sticky="ew", pady=(2, 0))
        path_row.grid_columnconfigure(0, weight=1)
        self.model_dir_label = label(path_row, "", size=11, color=MUTED, anchor="w")
        self.model_dir_label.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ghost_button(path_row, t("打开目录"), self._open_model_dir, width=70, height=28).grid(row=0, column=1, sticky="e")

    def _build_panel_active(self) -> None:
        active = flat(self.panel_body)
        active.grid(row=0, column=0, sticky="nsew")
        active.grid_columnconfigure(0, weight=1)
        self.active_panel = active

        head = flat(active)
        head.grid(row=0, column=0, sticky="ew", pady=(2, 5))
        head.grid_columnconfigure(0, weight=1)
        self.download_title = label(head, t("正在下载模型…"), size=13, weight="bold", color=TEXT)
        self.download_title.grid(row=0, column=0, sticky="w")
        self.download_speed = label(head, "0 KB/s", size=14, weight="bold", color=ACCENT)
        self.download_speed.grid(row=0, column=1, sticky="e")

        self.download_bar = ctk.CTkProgressBar(
            active, height=9, corner_radius=5, fg_color=INSET, progress_color=ACCENT
        )
        self.download_bar.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self.download_bar.set(0.0)
        info = flat(active)
        info.grid(row=2, column=0, sticky="ew")
        info.grid_columnconfigure(1, weight=1)
        self.download_percent = label(info, "0%", size=19, weight="bold", color=ACCENT)
        self.download_percent.grid(row=0, column=0, sticky="w")
        self.download_bytes = label(info, "", size=11, color=MUTED)
        self.download_bytes.grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.download_eta = label(info, "", size=11, color=MUTED, anchor="e")
        self.download_eta.grid(row=0, column=2, sticky="e")
        foot = flat(active)
        foot.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        foot.grid_columnconfigure(0, weight=1)
        self.download_message = label(foot, "", size=11, color=DIM, anchor="w")
        self.download_message.grid(row=0, column=0, sticky="w")
        self.download_cancel = ctk.CTkButton(
            foot, text=t("暂停下载"), command=self._cancel_download, width=84, height=30,
            corner_radius=12, border_width=1, fg_color=DANGER_DIM, hover_color=DANGER_SOFT,
            border_color=DANGER_LINE, text_color=DANGER, font=font(11, "bold"),
        )
        self.download_cancel.grid(row=0, column=1, sticky="e")

    # ----------------------------------------------------------------- events
    def _on_mirror_change(self, label_value: str) -> None:
        key = mirror_key_from_label(label_value)
        self.app.update_setting("mirror", key, refresh=False)
        self._refresh_notes()

    def _on_threads_change(self, value: str) -> None:
        try:
            count = int(value.split()[0])
        except ValueError:
            count = 16
        self.app.update_setting("connections", count, refresh=False)
        self.chip_threads.configure(text=t(f"{count} 线程分片"))
        self._refresh_notes()

    def _refresh_notes(self) -> None:
        config = self.app.store.config
        notes = {
            "auto": t("智能加速会同时测试全部线路，自动选择最快的可用镜像。"),
            "hf-mirror.net": t("优先使用国内加速线路 A；不可用时自动切换备用线路。"),
            "hf-mirror.com": t("优先使用国内加速线路 B；不可用时自动切换备用线路。"),
            "huggingface.co": t("优先使用官方源，适合海外网络或已配置代理的环境。"),
        }
        self.mirror_note.configure(text=notes.get(config.mirror, notes["auto"]))
        self.chip_threads.configure(text=t(f"{config.connections} 线程分片"))
        self.model_dir_label.configure(
            text=t(f"模型根目录  {truncate(str(Path(config.model_dir)), 54)}")
        )

    def _start_or_select(self, key: str) -> None:
        if self.app.is_model_installed(key):
            self.app.select_precision(key)
        else:
            self.app.start_download(key, return_to_workspace=False)

    def _cancel_download(self) -> None:
        self.download_cancel.configure(state="disabled", text=t("正在暂停…"))
        self.app.cancel_download()

    def _open_model_dir(self) -> None:
        self.app.open_folder(self.app.store.config.model_dir)

    # ---------------------------------------------------------------- refresh
    def refresh(self) -> None:
        app = self.app
        config = app.store.config
        state = app.download_state
        progress = app.download_progress
        self._refresh_cuda_module()

        self.mirror_var.set(mirror_label(config.mirror))
        self.thread_var.set(t(f"{config.connections} 线程"))
        self._refresh_notes()
        runtime_label = f"{RUNTIME_BYTES / 1024 ** 3:.1f} GB"

        for key, w in self._model_widgets.items():
            spec = MODELS[key]
            installed = app.is_model_installed(key)
            runtime_ready = True
            if spec.needs_runtime:
                try:
                    runtime_ready = AIRuntime(runtime_root(config.model_dir)).installed()
                except Exception:
                    runtime_ready = False
            current = config.precision == key
            downloading = state is not None and state.get("precision") == key
            present = app.model_bytes_present(key)
            status = w["status"]
            action = w["action"]
            remove = w["remove"]
            if downloading:
                pct = int((progress.fraction if progress else 0) * 100)
                status.configure(text=t(f"↓ 下载中 {pct}%"), fg_color=INFO_SOFT, text_color=ACCENT_ALT)
                action.configure(state="disabled", text=t("正在高速下载…"), fg_color=INSET, text_color_disabled=MUTED)
                remove.configure(state="disabled")
            elif installed and not runtime_ready:
                status.configure(text=t("缺 AI 运行时"), fg_color=WARNING_SOFT, text_color=WARNING)
                if state is not None:
                    action.configure(state="disabled", text=t("请先完成当前下载"), fg_color=INSET, hover_color=INSET, text_color_disabled=MUTED)
                else:
                    action.configure(
                        state="normal", text=t(f"补装 AI 运行时 · {runtime_label}"),
                        fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=ACCENT_DARK,
                        text_color_disabled=MUTED,
                        command=lambda k=key: self._start_or_select(k),
                    )
                remove.configure(state="normal")
            elif installed:
                status.configure(text=t("● 已安装"), fg_color=SUCCESS_SOFT, text_color=SUCCESS)
                if current:
                    action.configure(
                        state="normal", text=t("当前使用中"), fg_color=ACCENT_DIM,
                        hover_color=ACCENT_DIM, text_color=ACCENT, command=lambda: None
                    )
                else:
                    action.configure(
                        state="normal", text=t("设为当前模型"), fg_color=ACCENT, hover_color=ACCENT_HOVER,
                        text_color=ACCENT_DARK, text_color_disabled=MUTED,
                        command=lambda k=key: self.app.select_precision(k)
                    )
                remove.configure(state="normal")
            else:
                if present > 0:
                    pct = int(present / spec.total_bytes * 100)
                    status.configure(text=t(f"已暂停 {pct}%"), fg_color=WARNING_SOFT, text_color=WARNING)
                    text = t(f"继续下载 · 已缓存 {human_bytes(present)}")
                else:
                    status.configure(text=t("未下载"), fg_color=INSET, text_color=MUTED)
                    text = t(f"下载模型 · {human_bytes(spec.total_bytes)}")
                    if spec.needs_runtime and not runtime_ready:
                        text += t(f" + 运行时 {runtime_label}")
                if state is not None:
                    action.configure(state="disabled", text=t("请先完成当前下载"), fg_color=INSET, hover_color=INSET, text_color_disabled=MUTED)
                else:
                    action.configure(
                        state="normal", text=text, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                        text_color=ACCENT_DARK, text_color_disabled=MUTED,
                        command=lambda k=key: self._start_or_select(k)
                    )
                remove.configure(state="disabled")

        if state is not None:
            self.active_panel.tkraise()
            precision = state.get("precision", config.precision)
            spec = MODELS[precision]
            p = progress
            fraction = p.fraction if p else 0.0
            self.download_bar.set(max(0.0, min(1.0, fraction)))
            self.download_percent.configure(text=f"{int(fraction * 100)}%")
            self.download_speed.configure(text=human_speed(p.speed_bps if p else 0))
            if p is not None:
                if p.stage == "runtime":
                    self.download_title.configure(text=t("正在安装 AI 运行时 · PyTorch CUDA 12.8"))
                else:
                    self.download_title.configure(text=t(f"正在下载 {t(spec.name)} · {t(p.current_label) if p.current_label else t('准备中')}"))
                self.download_bytes.configure(
                    text=f"{human_bytes(p.done_bytes)} / {human_bytes(p.total_bytes)}"
                )
                self.download_eta.configure(
                    text=t(f"剩余 {human_eta(p.eta_seconds)}") if p.eta_seconds else t("计算剩余时间…")
                )
                message = p.message or t("正在准备下载…")
                if p.mirror_label:
                    message += f"   ·   {p.mirror_label}"
                self.download_message.configure(text=truncate(message, 74))
            else:
                self.download_title.configure(text=t(f"正在准备下载 {t(spec.name)}…"))
                self.download_bytes.configure(text="")
                self.download_eta.configure(text="")
                self.download_message.configure(text=t("正在初始化极速下载引擎…"))
            if state.get("cancelling"):
                self.download_cancel.configure(state="disabled", text=t("正在暂停…"))
                self.download_speed.configure(text=t("正在保存分片"))
            else:
                self.download_cancel.configure(state="normal", text=t("暂停下载"))
        else:
            self.idle_panel.tkraise()
