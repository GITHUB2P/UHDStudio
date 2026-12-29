"""Settings and about pages."""

from __future__ import annotations

from ..i18n import t

import random
import webbrowser
from pathlib import Path
from typing import Any, Dict

import customtkinter as ctk
from PIL import Image

from .. import __version__
from ..i18n import LANGUAGE_LABELS, get_language
from ..cuda_downloader import total_download_bytes
from ..cuda_runtime import cuda_ready, has_nvidia_driver, is_cuda_runtime_installed
from ..config import KANDINSKY_OVERLAPS, KANDINSKY_TILE_SIZES
from ..registry import MODELS, SOURCE_URL, human_bytes, scales_for
from .models_page import mirror_label, mirror_key_from_label
from .dropdown import ThemedOptionMenu
from .theme import (
    ACCENT,
    ACCENT_ALT,
    ACCENT_DARK,
    ACCENT_DIM,
    ACCENT_HOVER,
    BORDER,
    BORDER_SOFT,
    CARD,
    CARD_ALT,
    DIM,
    font,
    HOVER,
    HOVER_STRONG,
    INDIGO,
    INSET,
    MUTED,
    resource_path,
    SCROLL,
    SCROLL_HOVER,
    SUCCESS,
    TEXT,
    TEXT_2,
    THEME_LABELS,
    THEME_NAME,
    LABEL_TO_THEME,
    truncate,
    WARNING,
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


OUTPUT_MODE_LABELS = {
    "custom": "自定义输出文件夹",
    "source": "与源图片同目录",
}
OUTPUT_MODE_BY_LABEL = {v: k for k, v in OUTPUT_MODE_LABELS.items()}
OUTPUT_FORMAT_LABELS = {
    "png": "PNG · 无损",
    "jpg": "JPG · 高质量",
}
OUTPUT_FORMAT_BY_LABEL = {v: k for k, v in OUTPUT_FORMAT_LABELS.items()}


def _label_for_key(labels: Dict[str, str], key: str) -> str:
    return t(labels.get(key, next(iter(labels.values()))))


def _key_for_label(labels: Dict[str, str], value: str, default: str) -> str:
    for key, source in labels.items():
        if value in (source, t(source)):
            return key
    return default


def _theme_label(key: str) -> str:
    return t(THEME_LABELS.get(key, THEME_LABELS["light"]))


def _theme_key(value: str) -> str:
    for key, source in THEME_LABELS.items():
        if value in (source, t(source)):
            return key
    return "light"


class SettingsPage(ctk.CTkFrame):
    def __init__(self, master, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._logo_image = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=SCROLL,
            scrollbar_button_hover_color=SCROLL_HOVER,
        )
        self.scroll.grid(row=1, column=0, sticky="nsew")
        self.scroll.grid_columnconfigure(0, weight=1)
        self._build_storage()
        self._build_download()
        self._build_ai_tuning()
        self._build_appearance()
        self._build_about()
        self.refresh()

    def _build_header(self) -> None:
        header = flat(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        label(header, t("设置"), size=26, weight="bold", color=TEXT).pack(anchor="w")
        label(
            header,
            t("存储路径、输出格式、下载加速与推理选项。所有更改立即保存在本机。"),
            size=12,
            color=MUTED,
        ).pack(anchor="w", pady=(6, 0))

    def _card_title(self, parent, title: str, subtitle: str = "") -> None:
        row = flat(parent)
        row.pack(fill="x", padx=20, pady=(17, 10))
        label(row, title, size=15, weight="bold", color=TEXT).pack(side="left")
        if subtitle:
            label(row, subtitle, size=11, color=DIM).pack(side="right")

    def _build_storage(self) -> None:
        c = card(self.scroll)
        c.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=(0, 14))
        c.grid_columnconfigure(0, weight=1)
        self._card_title(c, t("存储与输出"), t("路径与格式变更后自动生效"))
        body = flat(c)
        body.pack(fill="x", padx=20, pady=(0, 12))
        body.grid_columnconfigure(1, weight=1)
        self.model_path_var = ctk.StringVar()
        self.output_path_var = ctk.StringVar()

        label(body, t("模型目录"), size=12, weight="bold", color=TEXT_2).grid(
            row=0, column=0, sticky="w", padx=(0, 14), pady=(8, 2)
        )
        model_entry = ctk.CTkEntry(
            body,
            textvariable=self.model_path_var,
            height=36,
            corner_radius=14,
            border_width=1,
            fg_color=INSET,
            border_color=BORDER_SOFT,
            text_color=TEXT_2,
            font=font(11),
            state="readonly",
        )
        model_entry.grid(row=0, column=1, sticky="ew", pady=(8, 2))
        model_buttons = flat(body)
        model_buttons.grid(row=0, column=2, sticky="e", padx=(8, 0), pady=(8, 2))
        secondary_button(model_buttons, t("更改"), lambda: self._pick_directory("model"), width=56, height=34).pack(side="left", padx=(0, 5))
        ghost_button(model_buttons, t("打开"), lambda: self._open_directory("model"), width=48, height=34).pack(side="left")
        label(body, t("VOSR2 / GAN 权重与校验文件"), size=10, color=DIM).grid(
            row=1, column=1, columnspan=2, sticky="w", pady=(0, 5)
        )

        label(body, t("输出位置"), size=12, weight="bold", color=TEXT_2).grid(
            row=2, column=0, sticky="w", padx=(0, 14), pady=(8, 2)
        )
        self.output_mode_var = ctk.StringVar()
        self.output_mode_menu = ThemedOptionMenu(
            body,
            variable=self.output_mode_var,
            values=[t(v) for v in OUTPUT_MODE_LABELS.values()],
            width=190,
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_output_mode_change,
        )
        self.output_mode_menu.grid(row=2, column=1, sticky="w", pady=(8, 2))
        self.output_mode_note = label(body, "", size=10, color=DIM, anchor="w")
        self.output_mode_note.grid(row=3, column=1, columnspan=2, sticky="w", pady=(0, 5))

        label(body, t("自定义输出目录"), size=12, weight="bold", color=TEXT_2).grid(
            row=4, column=0, sticky="w", padx=(0, 14), pady=(8, 2)
        )
        self.output_entry = ctk.CTkEntry(
            body,
            textvariable=self.output_path_var,
            height=36,
            corner_radius=14,
            border_width=1,
            fg_color=INSET,
            border_color=BORDER_SOFT,
            text_color=TEXT_2,
            font=font(11),
            state="readonly",
        )
        self.output_entry.grid(row=4, column=1, sticky="ew", pady=(8, 2))
        output_buttons = flat(body)
        output_buttons.grid(row=4, column=2, sticky="e", padx=(8, 0), pady=(8, 2))
        self.output_change_btn = secondary_button(
            output_buttons, t("更改"), lambda: self._pick_directory("output"), width=56, height=34
        )
        self.output_change_btn.pack(side="left", padx=(0, 5))
        ghost_button(output_buttons, t("打开"), lambda: self._open_directory("output"), width=48, height=34).pack(side="left")
        label(body, t("仅在「自定义输出文件夹」模式下使用"), size=10, color=DIM).grid(
            row=5, column=1, columnspan=2, sticky="w", pady=(0, 5)
        )

        label(body, t("输出格式"), size=12, weight="bold", color=TEXT_2).grid(
            row=6, column=0, sticky="w", padx=(0, 14), pady=(8, 2)
        )
        self.output_format_var = ctk.StringVar()
        self.output_format_menu = ThemedOptionMenu(
            body,
            variable=self.output_format_var,
            values=[t(v) for v in OUTPUT_FORMAT_LABELS.values()],
            width=190,
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_output_format_change,
        )
        self.output_format_menu.grid(row=6, column=1, sticky="w", pady=(8, 2))
        self.output_format_note = label(body, "", size=10, color=DIM, anchor="w")
        self.output_format_note.grid(row=7, column=1, columnspan=2, sticky="w", pady=(0, 5))

        label(
            body,
            t("提示：更改模型目录后，新位置需要重新下载（或手动复制已下载的 int4 / int8 / realesrgan / ultrasharp / kandinsky / kandinsky_int8 文件夹）。"),
            size=10,
            color=DIM,
            anchor="w",
            justify="left",
        ).grid(row=8, column=0, columnspan=3, sticky="w", pady=(4, 10))

    def _build_download(self) -> None:
        c = card(self.scroll)
        c.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=(0, 14))
        c.grid_columnconfigure(0, weight=1)
        self._card_title(c, t("下载加速与推理"), t("更改将在下一次任务或下载时生效"))
        body = flat(c)
        body.pack(fill="x", padx=20, pady=(0, 16))
        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(3, weight=1)

        label(body, t("下载线路"), size=12, color=TEXT_2).grid(row=0, column=0, sticky="w", pady=6)
        self.mirror_var = ctk.StringVar()
        self.mirror_menu = ThemedOptionMenu(
            body,
            variable=self.mirror_var,
            values=[t(v) for v in ("智能加速（推荐）", "国内加速 · 线路 A", "国内加速 · 线路 B", "Hugging Face 官方源")],
            height=36,
            corner_radius=14,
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
        self.mirror_menu.grid(row=0, column=1, sticky="ew", padx=(12, 26), pady=6)

        label(body, t("并行连接数"), size=12, color=TEXT_2).grid(row=0, column=2, sticky="w", pady=6)
        self.threads_var = ctk.StringVar()
        self.threads_menu = ThemedOptionMenu(
            body,
            variable=self.threads_var,
            values=[t(f"{n} 线程") for n in (8, 12, 16, 24)],
            height=36,
            corner_radius=14,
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
        self.threads_menu.grid(row=0, column=3, sticky="ew", padx=(12, 0), pady=6)
        self.mirror_note = label(body, "", size=10, color=DIM, anchor="w")
        self.mirror_note.grid(row=1, column=0, columnspan=4, sticky="w", pady=(5, 4))

        hline(body).grid(row=2, column=0, columnspan=4, sticky="ew", pady=12)
        label(body, t("推理设备"), size=12, color=TEXT_2).grid(row=3, column=0, sticky="w", pady=6)
        # Three fixed choices: CUDA is never a separate manual mode. In
        # "自动" the optional CUDA component is preferred when present.
        self._provider_labels: Dict[str, str] = {
            "auto": t("自动（优先使用 GPU）"),
            "cpu": t("仅 CPU 本地推理"),
            "dml": t("DirectML GPU 加速"),
        }
        self.provider_var = ctk.StringVar()
        self.provider_menu = ThemedOptionMenu(
            body,
            variable=self.provider_var,
            values=list(self._provider_labels.values()),
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_provider_change,
        )
        self.provider_menu.grid(row=3, column=1, sticky="ew", padx=(12, 26), pady=6)
        self.runtime_label = label(body, "", size=10, color=DIM)
        self.runtime_label.grid(row=3, column=2, columnspan=2, sticky="w", pady=6)

        label(body, t("当前模型倍率"), size=12, color=TEXT_2).grid(row=4, column=0, sticky="w", pady=6)
        self.scale_desc = label(body, "", size=12, weight="bold", color=ACCENT)
        self.scale_desc.grid(row=4, column=1, columnspan=3, sticky="w", padx=(12, 0), pady=6)
        self.provider_desc = label(
            body, "", size=10, color=DIM, justify="left", anchor="w"
        )
        self.provider_desc.grid(row=5, column=0, columnspan=4, sticky="w", pady=(3, 0))

        label(body, t("CUDA 加速组件"), size=12, color=TEXT_2).grid(row=6, column=0, sticky="w", pady=(12, 6))
        self.cuda_status_label = label(body, "", size=10, color=MUTED, anchor="w")
        self.cuda_status_label.grid(row=6, column=1, columnspan=2, sticky="w", padx=(12, 8), pady=(12, 6))
        self.cuda_button = secondary_button(
            body, t("下载 CUDA 组件"), self._manage_cuda, width=126, height=32
        )
        self.cuda_button.grid(row=6, column=3, sticky="e", pady=(12, 6))

        label(body, t("倍率随模型切换：VOSR2 仅 4×；Real-ESRGAN 可选 2× / 4×；4x-UltraSharp V2 可选 2× / 3× / 4×（2×、3× 由原生 4× 成品 Lanczos 缩放）；Kandinsky 2.0 / INT8 可选 1× / 2× / 4×。"), size=10, color=DIM).grid(
            row=7, column=0, columnspan=4, sticky="w", pady=(8, 0)
        )

    def _build_ai_tuning(self) -> None:
        c = card(self.scroll)
        c.grid(row=2, column=0, sticky="ew", padx=(0, 8), pady=(0, 14))
        c.grid_columnconfigure(0, weight=1)
        self._card_title(c, t("AI 模型高级参数"), t("仅对 Kandinsky 模型（2.0 与 INT8）生效 · 下一个任务起生效"))
        body = flat(c)
        body.pack(fill="x", padx=20, pady=(0, 16))
        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(3, weight=1)

        label(body, t("切块尺寸"), size=12, color=TEXT_2).grid(row=0, column=0, sticky="w", pady=6)
        self.tile_labels = {f"{size} px": size for size in KANDINSKY_TILE_SIZES}
        self.tile_var = ctk.StringVar()
        self.tile_menu = ThemedOptionMenu(
            body,
            variable=self.tile_var,
            values=list(self.tile_labels.keys()),
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_tile_size_change,
        )
        self.tile_menu.grid(row=0, column=1, sticky="ew", padx=(12, 26), pady=6)

        label(body, t("重叠比例"), size=12, color=TEXT_2).grid(row=0, column=2, sticky="w", pady=6)
        self.overlap_labels = {f"{int(round(value * 100))}%": value for value in KANDINSKY_OVERLAPS}
        self.overlap_var = ctk.StringVar()
        self.overlap_menu = ThemedOptionMenu(
            body,
            variable=self.overlap_var,
            values=list(self.overlap_labels.keys()),
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_overlap_change,
        )
        self.overlap_menu.grid(row=0, column=3, sticky="ew", padx=(12, 0), pady=6)

        label(
            body,
            t("重建强度在「工作台 › 输出设置」里调（0–8，默认 4）。切块尺寸：当前 Kandinsky 2.0 / INT8 权重都是 baked 结构、固定 1024 px，"
            "运行时会自动校正并提示，换用非 baked 权重后才会生效；重叠比例可随时改，调大接缝更平滑但更慢，调小更快。"
            "INT8 版使用官方 4B INT8 ConvRot 量化权重与 comfy-kitchen 量化组件，首次推理会自动补装该组件。"),
            size=10,
            color=DIM,
            justify="left",
            anchor="w",
            wraplength=880,
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

    def _on_tile_size_change(self, label_text: str) -> None:
        self.app.store.set(kandinsky_tile_size=int(self.tile_labels.get(label_text, 1024)))

    def _on_overlap_change(self, label_text: str) -> None:
        self.app.store.set(kandinsky_overlap=float(self.overlap_labels.get(label_text, 0.25)))

    def _build_appearance(self) -> None:
        c = card(self.scroll)
        c.grid(row=3, column=0, sticky="ew", padx=(0, 8), pady=(0, 14))
        c.grid_columnconfigure(0, weight=1)
        self._card_title(c, t("界面外观"), t("界面语言与配色，切换后立即重新加载界面"))
        body = flat(c)
        body.pack(fill="x", padx=20, pady=(0, 16))
        body.grid_columnconfigure(1, weight=1)

        label(body, t("界面语言"), size=12, color=TEXT_2).grid(row=0, column=0, sticky="w", pady=6)
        self.language_var = ctk.StringVar(value=LANGUAGE_LABELS.get(self.app.store.config.language, "中文"))
        self.language_menu = ThemedOptionMenu(
            body,
            variable=self.language_var,
            values=[LANGUAGE_LABELS["zh"], LANGUAGE_LABELS["en"]],
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_language_change,
        )
        self.language_menu.grid(row=0, column=1, sticky="w", padx=(12, 12), pady=6)
        self.language_note = label(
            body,
            t("切换语言会立即重新启动软件；正在进行的任务不会被打断。"),
            size=10,
            color=DIM,
            anchor="w",
        )
        self.language_note.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        label(body, t("配色主题"), size=12, color=TEXT_2).grid(row=2, column=0, sticky="w", pady=6)
        self.theme_var = ctk.StringVar(value=_theme_label(THEME_NAME))
        self.theme_menu = ThemedOptionMenu(
            body,
            variable=self.theme_var,
            values=[t(v) for v in THEME_LABELS.values()],
            height=36,
            corner_radius=14,
            fg_color=INSET,
            button_color=HOVER,
            button_hover_color=HOVER_STRONG,
            dropdown_fg_color=CARD,
            dropdown_hover_color=INSET,
            dropdown_text_color=TEXT,
            text_color=TEXT_2,
            font=font(12),
            dropdown_font=font(12),
            command=self._on_theme_change,
        )
        self.theme_menu.grid(row=2, column=1, sticky="w", padx=(12, 12), pady=6)
        self.theme_restart = ghost_button(
            body, t("立即重启"), self._restart_for_theme, width=96, height=34
        )
        self.theme_restart.grid(row=2, column=2, sticky="e", padx=(0, 14), pady=6)
        self.theme_restart.grid_remove()
        self.theme_note = label(
            body,
            t("浅色是默认配色；深色取自这款软件自身的深墨青界面（近黑蓝底 + 薄荷绿强调）。"),
            size=10,
            color=DIM,
            anchor="w",
        )
        self.theme_note.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))

    def _on_language_change(self, label_text: str) -> None:
        key = "en" if label_text == "English" else "zh"
        if key == self.app.store.config.language:
            return
        self.app.store.set(language=key)
        self.app.restart_app()

    def _on_theme_change(self, label_text: str) -> None:
        key = _theme_key(label_text)
        self.app.store.set(theme=key)
        if key == THEME_NAME:
            self.theme_note.configure(text=t("当前正在使用这个主题。"), text_color=DIM)
            self.theme_restart.grid_remove()
            return
        self.theme_note.configure(text=t("已保存，重新打开软件后生效。"), text_color=ACCENT)
        self.theme_restart.grid()

    def _restart_for_theme(self) -> None:
        self.app.restart_app()

    def _build_about(self) -> None:
        c = card(self.scroll)
        c.grid(row=4, column=0, sticky="ew", padx=(0, 8), pady=(0, 4))
        c.grid_columnconfigure(1, weight=1)
        logo_path = resource_path("logo.png")
        try:
            with Image.open(logo_path) as im:
                logo = im.convert("RGBA")
            self._logo_image = ctk.CTkImage(light_image=logo, dark_image=logo, size=(54, 54))
            ctk.CTkLabel(c, text="", image=self._logo_image, width=54, height=54).grid(
                row=0, column=0, sticky="nw", padx=(20, 14), pady=(18, 10)
            )
        except Exception:
            pass
        text = flat(c)
        text.grid(row=0, column=1, sticky="ew", pady=(16, 8), padx=(0, 16))
        label(text, t("超清工坊"), size=17, weight="bold", color=TEXT).pack(anchor="w")
        label(
            text,
            t(f"版本 {__version__}  ·  支持 VOSR 2.0、Real-ESRGAN x4plus、4x-UltraSharp V2、Kandinsky ImageSR 2.0、Kandinsky INT8（4B INT8 ConvRot）"),
            size=11,
            color=MUTED,
            wraplength=820,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))
        label(
            text,
            t("模型权重：VOSR 2.0（轻量版 INT4 / 标准版 INT8）来自 moonbox-dev/VOSR-ONNX，Apache-2.0；"
            "Real-ESRGAN x4plus 为 BSD-3-Clause；4x-UltraSharp V2 为 CC BY-NC-SA 4.0（非商业）；"
            "Kandinsky ImageSR 2.0 与 Kandinsky 4B INT8 ConvRot 均为 MIT（VAE 来自 FLUX.1-schnell，Apache-2.0），量化组件 comfy-kitchen 为 MIT。"),
            size=11,
            color=DIM,
            wraplength=760,
            justify="left",
            anchor="w",
        ).pack(anchor="w", pady=(7, 0))
        pill(
            text,
            t("●  本软件完全免费分享，不收取任何费用"),
            fg_color=ACCENT_DIM,
            text_color=ACCENT,
            size=11,
            height=26,
        ).pack(anchor="w", pady=(9, 0))
        buttons = flat(text)
        buttons.pack(anchor="w", pady=(10, 0))
        secondary_button(
            buttons, t("访问 VOSR 模型主页"), lambda: webbrowser.open(SOURCE_URL), width=132, height=32
        ).pack(side="left", padx=(0, 8))
        secondary_button(
            buttons,
            t("关于与第三方许可"),
            self.app.open_notices,
            width=142,
            height=32,
        ).pack(side="left")

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _available_providers() -> list[str]:
        # Do not import onnxruntime from the UI process: the optional CUDA
        # component must be first resolved in the inference worker process.
        providers = ["DmlExecutionProvider"]
        if cuda_ready():
            providers.append("CUDAExecutionProvider")
        return providers

    def _pick_directory(self, kind: str) -> None:
        self.app.pick_directory(kind)

    def _open_directory(self, kind: str) -> None:
        if kind == "model":
            path = self.app.store.config.model_dir
        else:
            from ..config import output_folder_for

            path = output_folder_for(self.app.store.config, self.app.input_path)
        self.app.open_folder(path)

    def _manage_cuda(self) -> None:
        if self.app.cuda_state is None and not is_cuda_runtime_installed():
            self.app.start_cuda_download()
        self.app.navigate("models")

    def _on_mirror_change(self, value: str) -> None:
        self.app.update_setting("mirror", mirror_key_from_label(value), refresh=False)
        self._refresh_note()

    def _on_threads_change(self, value: str) -> None:
        try:
            count = int(value.split()[0])
        except ValueError:
            count = 16
        self.app.update_setting("connections", count, refresh=False)

    def _on_output_mode_change(self, value: str) -> None:
        key = _key_for_label(OUTPUT_MODE_LABELS, value, "custom")
        self.app.update_setting("output_mode", key, refresh=False)
        self._refresh_storage_notes()
        self.app.workspace.refresh(full=False)
        if key == "source":
            self.app.show_toast(t("输出位置已改为：与源图片同目录"), kind="success", duration=2600)
        else:
            self.app.show_toast(t("输出位置已改为：自定义输出文件夹"), kind="success", duration=2600)

    def _on_output_format_change(self, value: str) -> None:
        key = _key_for_label(OUTPUT_FORMAT_LABELS, value, "png")
        self.app.update_setting("output_format", key, refresh=False)
        self._refresh_storage_notes()
        self.app.show_toast(t(f"输出格式已切换为 {key.upper()}"), kind="success", duration=2400)

    def _on_provider_change(self, value: str) -> None:
        key = next((k for k, v in self._provider_labels.items() if v == value), "auto")
        self.app.update_setting("provider", key, refresh=False)
        self.refresh()
        self.app.models_page.refresh()
        self.app.workspace.refresh()

    def _refresh_note(self) -> None:
        notes = {
            "auto": t("同时测速全部线路并自动选择最快镜像；单个分片失败时也会自动回退。"),
            "hf-mirror.net": t("优先国内加速线路 A，失败时自动切换其他可用线路。"),
            "hf-mirror.com": t("优先国内加速线路 B，失败时自动切换其他可用线路。"),
            "huggingface.co": t("优先官方源，适合海外网络或已配置代理的环境。"),
        }
        self.mirror_note.configure(text=notes.get(self.app.store.config.mirror, notes["auto"]))

    def _refresh_storage_notes(self) -> None:
        config = self.app.store.config
        mode = config.output_mode if config.output_mode in OUTPUT_MODE_LABELS else "custom"
        self.output_mode_var.set(_label_for_key(OUTPUT_MODE_LABELS, mode))
        if mode == "source":
            self.output_mode_note.configure(
                text=t("成品直接保存在每张源图片所在的文件夹，文件名由原图文件名加当前模型与倍率组成。")
            )
            self.output_entry.configure(state="disabled", text_color=DIM)
            self.output_change_btn.configure(state="disabled")
        else:
            self.output_mode_note.configure(
                text=t("所有成品统一保存到下面的自定义输出目录。")
            )
            self.output_entry.configure(state="readonly", text_color=TEXT_2)
            self.output_change_btn.configure(state="normal")
        fmt = config.output_format if config.output_format in OUTPUT_FORMAT_LABELS else "png"
        self.output_format_var.set(_label_for_key(OUTPUT_FORMAT_LABELS, fmt))
        if fmt == "jpg":
            self.output_format_note.configure(
                text=t("JPG：质量 95、4:4:4 无色度抽样，体积明显小于 PNG，适合直接分享。")
            )
        else:
            self.output_format_note.configure(
                text=t("PNG：无损保存，保留全部生成细节，适合收藏或继续后期。")
            )

    def _refresh_runtime_texts(self) -> None:
        config = self.app.store.config
        installed = is_cuda_runtime_installed()
        driver = has_nvidia_driver()
        ready = installed and driver
        if self.app.cuda_state is not None:
            p = self.app.cuda_progress
            pct = int(p.fraction * 100) if p is not None else 0
            runtime_text = t(f"CUDA 组件处理中 {pct}%")
            runtime_color = ACCENT_ALT
        elif ready:
            runtime_text = t("CUDA 加速组件已就绪")
            runtime_color = SUCCESS
        elif installed and not driver:
            runtime_text = t("已安装 CUDA 组件 · 未检测到 NVIDIA 驱动")
            runtime_color = WARNING
        else:
            runtime_text = t("当前运行时：DirectML GPU + CPU")
            runtime_color = DIM
        self.runtime_label.configure(text=runtime_text, text_color=runtime_color)

        provider = config.provider
        if provider == "cuda":
            desc = (
                t("CUDA 模式：VOSR2 的一步重建引擎、VAE 编码器、图像特征编码器与高清解码器全部使用 CUDA GPU；"
                "Real-ESRGAN / 4x-UltraSharp V2 单图模型也使用 CUDA GPU。")
            )
        elif provider == "cpu":
            desc = (
                t("仅 CPU 模式：VOSR2 的四个模型步骤与 Real-ESRGAN / 4x-UltraSharp V2 单图模型都在本地 CPU 运行，不占用显卡。")
            )
        elif provider in ("dml", "directml"):
            desc = (
                t("DirectML 模式：VOSR2 的图像特征编码器与高清解码器使用 DirectML GPU，一步重建引擎与 VAE 编码器在 CPU 运行；"
                "Real-ESRGAN / 4x-UltraSharp V2 使用 DirectML GPU。")
            )
        elif ready:
            desc = (
                t("自动模式：已安装 CUDA 加速组件，VOSR2 的四个步骤与 Real-ESRGAN / 4x-UltraSharp V2 均优先使用 CUDA GPU。")
            )
        elif installed and not driver:
            desc = t("自动模式：已安装 CUDA 组件，但未检测到 NVIDIA 显卡/驱动，将回退到 DirectML / CPU。")
        else:
            desc = (
                t("自动模式：未安装 CUDA 组件时，VOSR2 的图像特征编码器与高清解码器使用 DirectML GPU，一步重建引擎与 VAE 编码器在 CPU 运行；"
                "Real-ESRGAN / 4x-UltraSharp V2 优先使用 DirectML GPU。可在下方或模型中心下载 CUDA 组件以进一步加速。")
            )
        self.provider_desc.configure(text=desc)

        if self.app.cuda_state is not None:
            self.cuda_status_label.configure(text=t(f"正在处理 CUDA 加速组件 · {pct}%"), text_color=ACCENT_ALT)
            self.cuda_button.configure(text=t("查看进度"))
        elif ready:
            self.cuda_status_label.configure(text=t("已安装 · 自动模式将优先使用 CUDA GPU"), text_color=SUCCESS)
            self.cuda_button.configure(text=t("管理 CUDA 组件"))
        elif installed:
            self.cuda_status_label.configure(
                text=t("已安装组件，但此电脑未检测到 NVIDIA 显卡/驱动"), text_color=WARNING
            )
            self.cuda_button.configure(text=t("管理 CUDA 组件"))
        else:
            self.cuda_status_label.configure(
                text=t(f"未安装 · 约 {human_bytes(total_download_bytes())} · 让本地超分模型都用 GPU"),
                text_color=MUTED,
            )
            self.cuda_button.configure(text=t("下载 CUDA 组件"))

    def refresh(self) -> None:
        config = self.app.store.config
        scales = scales_for(config.precision)
        spec = MODELS[config.precision]
        self.scale_desc.configure(
            text=t(f"{t(spec.name)} · {' / '.join(f'{value}×' for value in scales)}（{len(scales)} 档可选）")
        )
        self.model_path_var.set(config.model_dir)
        self.output_path_var.set(config.output_dir)
        self.mirror_var.set(mirror_label(config.mirror))
        self.threads_var.set(t(f"{config.connections} 线程"))
        if config.provider in self._provider_labels:
            self.provider_var.set(self._provider_labels[config.provider])
        else:
            # Legacy "cuda" value: automatic mode prefers CUDA when available.
            self.provider_var.set(self._provider_labels["auto"])
        self.tile_var.set(f"{config.kandinsky_tile_size} px")
        self.language_var.set(LANGUAGE_LABELS.get(config.language, "中文"))
        self.overlap_var.set(f"{int(round(config.kandinsky_overlap * 100))}%")
        self._refresh_note()
        self._refresh_storage_notes()
        self._refresh_runtime_texts()