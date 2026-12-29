"""Main window, navigation and background task orchestration."""

from __future__ import annotations

from ..i18n import set_language, t

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import uuid
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Dict, List, Optional, Tuple

import customtkinter as ctk
from PIL import Image, ImageTk

from .. import APP_NAME, __version__
from ..config import ConfigStore, data_home, output_folder_for
from ..cuda_runtime import (
    cuda_ready,
    default_runtime_dir,
    is_cuda_runtime_installed,
)
from ..cuda_downloader import (
    CudaProgress,
    CudaRuntimeDownloader,
    total_download_bytes,
)
from ..downloader import (
    DownloadCancelled,
    DownloadProgress,
    ModelDownloader,
    existing_bytes,
    model_installed,
)
from ..ai_runtime import (
    ESTIMATED_BYTES as RUNTIME_BYTES,
    AIRuntime,
    RuntimeCancelled,
    RuntimeProgress,
    runtime_root,
)
from ..inference import SUPPORTED_SUFFIXES, load_image_for_upscale
from ..registry import (
    LEGACY_MODEL_NAMES,
    MODEL_ORDER,
    MODELS,
    SOURCE_URL,
    default_scale_for,
    human_bytes,
    normalise_scale,
    output_tag_for,
)
from ..export import output_extension, normalize_output_format
from .history_page import HistoryPage
from .models_page import ModelCenterPage
from .queue_page import QueuePage
from .settings_page import SettingsPage
from ..task_store import TaskStore, new_task_dict, split_finished_tasks
from . import ctk_perf
from .winui import apply_winui_chrome, disable_tk_class_resize_redraw
from .theme import (
    ACCENT,
    ACCENT_DARK,
    ACCENT_DIM,
    BG,
    BORDER,
    BORDER_SOFT,
    BORDER_STRONG,
    CARD,
    CARD_ALT,
    DANGER,
    DANGER_DIM,
    DIM,
    font,
    HOVER,
    HOVER_2,
    INDIGO,
    INSET,
    MUTED,
    NAV_HOVER,
    resource_path,
    SELECT_FILL,
    SELECT_HOVER,
    SELECT_TEXT,
    SIDEBAR,
    SUCCESS,
    SUCCESS_LINE,
    SUCCESS_SOFT,
    TEXT,
    TEXT_2,
    truncate,
    WARNING,
)
from .widgets import flat, label
from .workspace import WorkspacePage, short_name


try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:  # pragma: no cover
    DND_FILES = None
    TkinterDnD = None


NAV_ITEMS: List[Tuple[str, str, str]] = [
    ("workspace", "▦", "图像超分"),
    ("queue", "≡", "任务队列"),
    ("models", "⇩", "模型中心"),
    ("history", "◷", "处理记录"),
    ("settings", "⚙", "设置"),
]

_PERF_T0 = time.perf_counter()
_PERF_ENABLED = os.environ.get("UHDSTUDIO_PERF") == "1"


def perf_mark(label: str) -> None:
    """Opt-in timing trace (set UHDSTUDIO_PERF=1) for diagnosing slow machines."""
    if not _PERF_ENABLED:
        return
    try:
        line = f"{(time.perf_counter() - _PERF_T0) * 1000:8.1f} ms  {label}\n"
        with open(Path(os.environ.get("UHDSTUDIO_PERF_FILE", Path.home() / "uhdstudio_perf.log")), "a", encoding="utf-8") as handle:
            handle.write(line)
    except Exception:
        pass


def oriented_image_size(path: Path | str) -> Tuple[int, int]:
    """Read display dimensions using only the image header and EXIF tag.

    Avoids decoding a 100MP+ file just to learn its size or orientation.
    """
    with Image.open(path) as opened:
        width, height = opened.size
        try:
            orientation = int(opened.getexif().get(274, 1) or 1)
        except Exception:
            orientation = 1
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return int(width), int(height)


class UHDStudio(ctk.CTk, TkinterDnD.DnDWrapper if TkinterDnD is not None else object):
    def __init__(
        self,
        home: Optional[str | Path] = None,
        initial_page: str = "workspace",
    ) -> None:
        ctk.CTk.__init__(self, fg_color=BG)
        disable_tk_class_resize_redraw(self)
        ctk_perf.install()
        ctk.set_appearance_mode("light")
        self.home = data_home(home)
        self.store = ConfigStore(self.home)
        self.config = self.store.config
        set_language(self.config.language)

        # Shared task state (these attributes are read by pages' refresh()).
        self.input_path: Optional[Path] = None
        self.input_size: Optional[Tuple[int, int]] = None
        self.download_state: Optional[Dict[str, Any]] = None
        self.download_progress: Optional[DownloadProgress] = None
        self._download_thread: Optional[threading.Thread] = None
        self._download_cancel: Optional[threading.Event] = None
        # Optional GPU accelerator (CUDA) component download state.
        self.cuda_state: Optional[Dict[str, Any]] = None
        self.cuda_progress: Optional[CudaProgress] = None
        self._cuda_thread: Optional[threading.Thread] = None
        self._cuda_cancel: Optional[threading.Event] = None
        # Persistent multi-task queue + a warm, reusable inference worker.
        self.task_store = TaskStore(self.home)
        self.tasks: List[Dict[str, Any]] = self.task_store.load()
        self.queue_running = False
        self.queue_paused = False
        self.current_task_id: Optional[str] = None
        self._overlay_task_id: Optional[str] = None
        self._run_finished_count = 0
        self._failed_accelerator_precisions: set[str] = set()
        self._last_queue_save = 0.0
        self._restored_pending = sum(1 for t in self.tasks if t.get("status") == "queued")
        self.processing = False
        self.proc: Optional[subprocess.Popen[str]] = None
        self._proc_log_path: Optional[Path] = None
        self._proc_cancelling = False
        self._proc_log_handle: Any = None
        self._worker_pid: Optional[int] = None
        self._worker_stopping = False
        self._worker_stdout_thread: Optional[threading.Thread] = None
        self.ui_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._closing = False
        self._toast_widget: Optional[ctk.CTkFrame] = None
        self._toast_job: Optional[str] = None
        self._workspace_dirty = True
        # History row chosen as the left-hand product for a comparison.
        self._compare_base_id: Optional[str] = None
        self._loading_hint: Optional[Any] = None
        self.current_page = ""
        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        self._page_resize_job: Optional[str] = None
        self._host_w = 0
        self._host_h = 0

        # Window chrome. Tk reports logical pixels here (Windows DPI scaling is
        # applied on top), so use the monitor work area to pick a size that fits
        # comfortably above the taskbar on both 100% and 125%+ displays.
        self.title(APP_NAME)
        work_width, work_height = self._logical_work_area()
        target_width = max(980, min(1320, work_width - 36))
        target_height = max(690, min(840, work_height - 42))
        self._compact_height = target_height < 804
        self.geometry(f"{target_width}x{target_height}")
        self.minsize(min(1180, target_width), min(760, target_height))
        try:
            icon = resource_path("app.ico")
            if icon.exists():
                self.iconbitmap(str(icon))
        except Exception:
            pass
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._install_resize_backfill()
        # WinUI 3 window chrome (rounded corners, hairline border, Mica caption).
        apply_winui_chrome(self)
        self.bind("<Map>", lambda _e: apply_winui_chrome(self), add="+")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_main_host()
        self._init_dnd()
        self._build_pages()
        if self._compact_height:
            # On shorter laptop displays the recent strip can be hidden; the
            # same records are always available under the history page.
            self.workspace.recent_card.grid_remove()
        self._bind_shortcuts()
        self.after(90, self._poll_queue)
        self.navigate(initial_page if initial_page in ("workspace", "queue", "models", "history", "settings") else "workspace")
        self.after(30, self._center_window)
        # Build the remaining pages once the window is actually on screen, so
        # the user sees a responsive window immediately instead of waiting for
        # every page to finish constructing. Warm the light pages first so
        # clicking around right after launch usually swaps pages instantly.
        self._last_user_input = time.monotonic()
        for _sequence in ("<Motion>", "<ButtonPress>", "<KeyPress>", "<MouseWheel>"):
            self.bind(_sequence, self._mark_user_input, add="+")
        self.after(320, self._warm_pages)
        self.after(200, self._post_start)
        self.after(1, lambda: perf_mark("first idle frame"))
        self.after(320, lambda: perf_mark("window interactive"))

    def _logical_work_area(self) -> Tuple[int, int]:
        try:
            import ctypes
            from ctypes import wintypes

            work = wintypes.RECT()
            ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(work), 0)
            if work.right - work.left > 400 and work.bottom - work.top > 300:
                # winfo dimensions are already logical; derive them from the
                # physical work area using the active DPI factor.
                screen_w = ctypes.windll.user32.GetSystemMetrics(0)
                if screen_w > 0:
                    dpi_factor = max(1.0, screen_w / float(self.winfo_screenwidth()))
                else:
                    dpi_factor = 1.0
                width = int((work.right - work.left) / dpi_factor)
                height = int((work.bottom - work.top) / dpi_factor)
                if width > 400 and height > 300:
                    return width, height
        except Exception:
            pass
        return max(800, self.winfo_screenwidth() - 24), max(600, self.winfo_screenheight() - 72)

    def _center_window(self) -> None:
        try:
            import ctypes
            from ctypes import wintypes

            self.update_idletasks()
            hwnd = int(self.wm_frame(), 16)
            rect = wintypes.RECT()
            work = wintypes.RECT()
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
            ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(work), 0)
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if work.right <= work.left or width <= 0 or height <= 0:
                return
            x = work.left + max(0, (work.right - work.left - width) // 2)
            y = work.top + max(0, (work.bottom - work.top - height) // 2)
            # SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE
            ctypes.windll.user32.SetWindowPos(hwnd, 0, x, y, 0, 0, 0x0001 | 0x0004 | 0x0010)
        except Exception:
            pass

    # ------------------------------------------------------------------- shell
    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(self, width=220, fg_color=SIDEBAR, corner_radius=0, border_width=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(2, weight=1)
        self.sidebar = sidebar

        brand = flat(sidebar)
        brand.grid(row=0, column=0, sticky="ew", padx=18, pady=(24, 24))
        try:
            with Image.open(resource_path("logo.png")) as opened:
                logo = opened.convert("RGBA")
            self._logo_image = ctk.CTkImage(light_image=logo, dark_image=logo, size=(46, 46))
            ctk.CTkLabel(brand, text="", image=self._logo_image, width=46, height=46).pack(side="left")
        except Exception:
            self._logo_image = None
        brand_text = flat(brand)
        brand_text.pack(side="left", padx=(11, 0))
        label(brand_text, t("超清工坊"), size=21, weight="bold", color=TEXT).pack(anchor="w")
        label(brand_text, t("本地图像超分"), size=11, color=MUTED).pack(anchor="w", pady=(1, 0))

        label(sidebar, t("工作台"), size=10, weight="bold", color=DIM).grid(
            row=1, column=0, sticky="w", padx=26, pady=(0, 9)
        )
        nav = flat(sidebar)
        nav.grid(row=2, column=0, sticky="new", padx=14)
        nav.grid_columnconfigure(0, weight=1)
        for index, (key, glyph, text) in enumerate(NAV_ITEMS):
            button = ctk.CTkButton(
                nav,
                text=f"  {glyph}    {t(text)}",
                anchor="w",
                height=48,
                corner_radius=16,
                border_width=1,
                border_color=SIDEBAR,
                fg_color="transparent",
                hover_color=NAV_HOVER,
                text_color=MUTED,
                font=font(13, "bold"),
                command=lambda k=key: self.navigate(k),
            )
            button.grid(row=index, column=0, sticky="ew", pady=3)
            self._nav_buttons[key] = button

        short = flat(sidebar)
        short.grid(row=3, column=0, sticky="ew", padx=14, pady=(10, 6))
        # The model status and the app description live here so the workspace
        # page can hand its whole header band over to the comparison canvas.
        hint_card = ctk.CTkFrame(
            short, fg_color=CARD, corner_radius=13, border_width=1, border_color=BORDER_STRONG
        )
        hint_card.pack(fill="x")
        self.side_status = ctk.CTkButton(
            hint_card,
            text=t("○ 模型未下载"),
            height=26,
            corner_radius=10,
            border_width=1,
            fg_color=CARD_ALT,
            hover_color=INSET,
            border_color=BORDER,
            text_color=MUTED,
            font=font(10, "bold"),
            command=lambda: self.navigate("models"),
        )
        self.side_status.pack(fill="x", padx=11, pady=(11, 9))
        label(hint_card, t("●  本地推理"), size=10, weight="bold", color=SUCCESS).pack(
            anchor="w", padx=13, pady=(7, 2)
        )
        label(
            hint_card,
            t("图片不上传云端，模型与成品保存在本机。"),
            size=10,
            color=DIM,
            justify="left",
            wraplength=152,
        ).pack(anchor="w", padx=13, pady=(0, 11))
        label(sidebar, t(f"版本 {__version__}  ·  多模型超分"), size=10, color=DIM).grid(
            row=4, column=0, sticky="w", padx=24, pady=(2, 18)
        )

    def _install_resize_backfill(self) -> None:
        """Give the window class a solid background brush in the page colour.

        While the user drags an edge Windows exposes new client area before
        Tk's paint loop reaches it. Tk registers its window class without a
        background brush, so that strip showed up as a black block. A solid
        brush fills it with the page colour instead, and Tk paints over it a
        frame later.
        """
        self._backfill_brush = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            user32.SetClassLongPtrW.restype = ctypes.c_void_p
            user32.SetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
            red, green, blue = (int(BG[i:i + 2], 16) for i in (1, 3, 5))
            self._backfill_brush = gdi32.CreateSolidBrush((blue << 16) | (green << 8) | red)
            GCLP_HBRBACKGROUND = -10
            for hwnd in (user32.GetParent(self.winfo_id()), self.winfo_id()):
                user32.SetClassLongPtrW(hwnd, GCLP_HBRBACKGROUND, self._backfill_brush)
        except Exception:
            self._backfill_brush = None

    def _build_main_host(self) -> None:
        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=1)
        self.page_host = flat(main)
        # Pages run edge to edge: the workspace is one continuous white pane and
        # each page brings its own inner spacing instead of a grey outer ring.
        self.page_host.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.page_host.grid_columnconfigure(0, weight=1)
        self.page_host.grid_rowconfigure(0, weight=1)
        self.page_host.bind("<Configure>", self._on_host_resize)

    def _on_host_resize(self, event: Any) -> None:
        """Hold the page size while the window is being dragged.

        Tk moves every child window on each resize tick; on machines where one
        native window move costs ~0.5 ms the ~150-widget workspace needs about
        100 ms to reflow, so a live drag smears the content and leaves unpainted
        black strips behind. Freezing the page at its previous size keeps each
        drag frame at the shell-only cost (~20 ms) and reflows once it settles.
        """
        self._host_w, self._host_h = event.width, event.height
        if self._page_resize_job is not None:
            try:
                self.after_cancel(self._page_resize_job)
            except Exception:
                pass
        self._page_resize_job = self.after(90, self._flush_page_size)

    def _flush_page_size(self) -> None:
        self._page_resize_job = None
        pages = getattr(self, "pages", None)
        page = pages.get(self.current_page) if pages else None
        if page is None:
            return
        # Always use the host's live size: a cached Configure value can be a
        # few frames stale, which would leave the page narrower than its frame.
        width = self.page_host.winfo_width() or self._host_w
        height = self.page_host.winfo_height() or self._host_h
        if width <= 1 or height <= 1:
            return
        try:
            self._place_abs(page, width, height, self._page_pad(self.current_page))
        except Exception:
            pass

    # The workspace is the one continuous pane and runs edge to edge; every
    # other page keeps the roomy margin it was designed around.
    _PAGE_PADS: Dict[str, Tuple[int, int, int, int]] = {
        "workspace": (0, 0, 0, 0),
    }
    _DEFAULT_PAGE_PAD = (28, 22, 28, 18)

    @classmethod
    def _page_pad(cls, name: str) -> Tuple[int, int, int, int]:
        return cls._PAGE_PADS.get(name, cls._DEFAULT_PAGE_PAD)

    @staticmethod
    def _place_abs(widget: Any, width: int, height: int,
                   pad: Tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        """place() a CustomTkinter widget at an exact pixel size.

        CTkBaseClass.place() rejects width/height ("pass them to the
        constructor"), so call tkinter's own implementation directly.
        """
        left, top, right, bottom = pad
        tk.Place.place_configure(
            widget,
            x=left,
            y=top,
            width=max(1, width - left - right),
            height=max(1, height - top - bottom),
        )

    def _place_page(self, name: str) -> Any:
        page = self.pages[name]
        w = self.page_host.winfo_width()
        h = self.page_host.winfo_height()
        if w <= 1 or h <= 1:
            w = self._host_w or 980
            h = self._host_h or 700
        self._place_abs(page, w, h, self._page_pad(name))
        page.tkraise()
        return page

    def _build_pages(self) -> None:
        self.page_host.grid_columnconfigure(0, weight=1)
        self.page_host.grid_rowconfigure(0, weight=1)
        self.pages: Dict[str, Any] = {}
        # Only the start page is materialised up-front: constructing all five
        # pages before the first frame is what made the window feel like it took
        # forever to appear on machines where Tk widget creation is slow.
        self._page_for("workspace")

    _PAGE_ATTRS = {
        "workspace": "workspace",
        "queue": "queue_page",
        "models": "models_page",
        "history": "history_page",
        "settings": "settings_page",
    }
    _PAGE_LOADING_NAMES = {
        "workspace": "图像超分",
        "queue": "任务队列",
        "models": "模型中心",
        "history": "处理记录",
        "settings": "设置",
    }

    def _page_for(self, name: str, *, show_hint: bool = True) -> Any:
        page = self.pages.get(name)
        if page is not None:
            return page
        if show_hint:
            self._show_loading_hint(name)
        try:
            factory = {
                "workspace": WorkspacePage,
                "queue": QueuePage,
                "models": ModelCenterPage,
                "history": HistoryPage,
                "settings": SettingsPage,
            }[name]
            page = factory(self.page_host, self)
        finally:
            if show_hint:
                self._hide_loading_hint()
        self._place_abs(page, 1, 1)
        page.place_forget()
        self.pages[name] = page
        return page

    def _show_loading_hint(self, target: str = "") -> None:
        """Show a floating loading pill above the page that is still visible.

        Building a cold page is synchronous, so the old page must stay on
        screen underneath this pill; hiding it first leaves a blank gap that
        reads as a hard page-switch "fault". Once the new page is ready it is
        swapped in on the same idle frame.
        """
        if getattr(self, "_closing", False) or getattr(self, "_loading_hint", None) is not None:
            return
        if not self.pages:
            return  # building the very first page during startup
        try:
            pill = ctk.CTkFrame(
                self.page_host,
                fg_color=CARD_ALT,
                corner_radius=16,
                border_width=1,
                border_color=BORDER_STRONG,
            )
            inner = flat(pill)
            inner.pack(padx=18, pady=12)
            spinner = tk.Canvas(
                inner,
                width=20,
                height=20,
                bg=CARD_ALT,
                highlightthickness=0,
                bd=0,
            )
            spinner.pack(side="left", padx=(0, 10))
            spinner.create_oval(3, 3, 17, 17, outline=BORDER_STRONG, width=2)
            spinner.create_arc(
                3, 3, 17, 17,
                start=90,
                extent=245,
                style="arc",
                outline=ACCENT,
                width=2,
            )
            page_label = t(self._PAGE_LOADING_NAMES.get(target, ""))
            text = t(f"正在准备{page_label}…") if page_label else t("正在准备页面…")
            label(inner, text, size=13, color=TEXT_2).pack(side="left")
            pill.place(relx=0.5, rely=0.5, anchor="center")
            pill.lift()
            self._loading_hint = pill
            # Paint the pill above the current page before the build blocks.
            self.update_idletasks()
        except Exception:
            self._loading_hint = None

    def _hide_loading_hint(self) -> None:
        hint = getattr(self, "_loading_hint", None)
        if hint is not None:
            try:
                hint.destroy()
            except Exception:
                pass
            self._loading_hint = None

    def _mark_user_input(self, _event: Any = None) -> None:
        """Remember when the pointer or keyboard was last used."""
        self._last_user_input = time.monotonic()

    def _warm_pages(self) -> None:
        """Materialise the remaining pages while the app is idle.

        Everything is created on demand too, so clicking a tab early simply
        builds that page immediately instead of failing.
        """
        if getattr(self, "_closing", False):
            return
        if getattr(self, "processing", False) or getattr(self, "download_state", None) is not None:
            # Never compete with inference or a download for the UI thread.
            self.after(1200, self._warm_pages)
            return
        if time.monotonic() - getattr(self, "_last_user_input", 0.0) < 0.25:
            # Build only while the pointer and keyboard are quiet so warming
            # never competes with active interaction.
            self.after(140, self._warm_pages)
            return
        pending = [name for name in ("queue", "history", "settings", "models") if name not in self.pages]
        if not pending:
            perf_mark("all pages built")
            return
        name = pending[0]
        try:
            # Silent prewarm: no loading pill over the page the user is on.
            self._page_for(name, show_hint=False)
            perf_mark(f"page built: {name}")
        except Exception:
            self._closing = getattr(self, "_closing", False)
        self.after(130, self._warm_pages)

    @property
    def workspace(self) -> Any:
        return self._page_for("workspace")

    @property
    def queue_page(self) -> Any:
        return self._page_for("queue")

    @property
    def models_page(self) -> Any:
        return self._page_for("models")

    @property
    def history_page(self) -> Any:
        return self._page_for("history")

    @property
    def settings_page(self) -> Any:
        return self._page_for("settings")

    def _init_dnd(self) -> None:
        self._dnd_ready = False
        if TkinterDnD is None:
            return
        try:
            TkinterDnD._require(self)
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._on_drop)
            self._dnd_ready = True
        except Exception as exc:  # pragma: no cover - optional enhancement
            self._dnd_error = str(exc)

    def _bind_shortcuts(self) -> None:
        self.bind_all("<Control-o>", lambda _e: self.select_image())
        self.bind_all("<Control-O>", lambda _e: self.select_image())

    def _post_start(self) -> None:
        # Refresh relative timestamps and pick up anything changed on disk.
        if not self._closing:
            if "workspace" in self.pages:
                self.workspace.refresh(full=True)
            for name, page in list(self.pages.items()):
                if name in ("models", "queue"):
                    page.refresh()
            self._refresh_queue_badge()
            if self._restored_pending:
                self.show_toast(
                    t(f"已恢复 {self._restored_pending} 个排队任务，可在「任务队列」点击开始队列继续"),
                    kind="info",
                    duration=5000,
                )

    # --------------------------------------------------------------- navigation
    def restart_app(self) -> None:
        """Reopen the app so a palette change takes effect.

        Tk cannot repaint a live widget tree in another palette, so the theme
        picker writes config.json and hands over to a fresh process.
        """
        if self.processing or self.download_state is not None or self.cuda_state is not None:
            self.confirm(
                t("稍后重启"),
                t("当前有下载或图片处理任务正在进行。\n等任务结束后再点「立即重启」，切换主题或语言不会打断当前任务。"),
            )
            return
        env = os.environ.copy()
        if getattr(sys, "frozen", False):
            args = [sys.executable, *sys.argv[1:]]
        else:
            # Running from source (``python -m uhd_studio``): a bare Python
            # executable would open a REPL instead of the app, so relaunch the
            # module with the source tree on PYTHONPATH.
            args = [sys.executable, "-m", "uhd_studio", *sys.argv[1:]]
            src_dir = str(Path(__file__).resolve().parents[2])
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = src_dir + (os.pathsep + existing if existing else "")
        # Hand the restart over to _on_close so the old window is gone before
        # the replacement process tries to acquire the single-instance mutex.
        self._on_close(restart_args=args, restart_env=env)

    def _refresh_page(self, name: str) -> None:
        if name == "workspace":
            # Rebuilding the recent strip is expensive; only do it when the
            # record list actually changed, otherwise a plain state refresh is
            # enough to keep the page correct.
            self.workspace.refresh(full=self._workspace_dirty)
            self._workspace_dirty = False
        elif name == "queue":
            self.queue_page.refresh()
        elif name == "models":
            self.models_page.refresh()
        elif name == "history":
            self.history_page.refresh()
        elif name == "settings":
            self.settings_page.refresh()

    def navigate(self, name: str, **_kwargs: Any) -> None:
        if name not in self._PAGE_ATTRS:
            return
        if getattr(self, "_closing", False):
            return
        previous = self.current_page
        previous_page = self.pages.get(previous) if previous else None
        if name not in self.pages:
            # Cold page: keep the previous page visible under a loading pill
            # while the factory runs. Hiding it first produced a blank area
            # and a visible jump between pages.
            self._show_loading_hint(name)
            try:
                page = self._page_for(name, show_hint=False)
            finally:
                self._hide_loading_hint()
        else:
            page = self.pages[name]

        # Place the incoming page at its final geometry and refresh it while
        # the outgoing page is still raised on top. The swap below then happens
        # in one frame: no blank gap, no half-populated intermediate layout.
        w = self.page_host.winfo_width()
        h = self.page_host.winfo_height()
        if w <= 1 or h <= 1:
            w = self._host_w or 980
            h = self._host_h or 700
        pad = self._page_pad(name)
        self._place_abs(page, w, h, pad)
        if previous_page is not None and previous_page is not page:
            try:
                previous_page.tkraise()
            except Exception:
                pass
        else:
            page.tkraise()
        self.current_page = name
        for key, button in self._nav_buttons.items():
            active = key == name
            button.configure(
                fg_color=SELECT_FILL if active else "transparent",
                hover_color=SELECT_HOVER if active else NAV_HOVER,
                border_width=0 if active else 1,
                border_color=SELECT_FILL if active else SIDEBAR,
                text_color=SELECT_TEXT if active else MUTED,
            )
        self._refresh_page(name)
        # Atomic reveal: raise the fully refreshed page and retire the old one
        # before Tk gets a chance to paint an in-between frame.
        page.tkraise()
        if previous_page is not None and previous_page is not page:
            previous_page.place_forget()

    # ------------------------------------------------------------------ assets
    def resource(self, name: str) -> Path:
        return resource_path(name)

    # ------------------------------------------------------------------- toast
    def show_toast(self, message: str, kind: str = "info", duration: int = 3600) -> None:
        colors = {
            "success": ACCENT,
            "error": DANGER,
            "warning": WARNING,
            "info": INDIGO,
        }
        color = colors.get(kind, INDIGO)
        if self._toast_job is not None:
            try:
                self.after_cancel(self._toast_job)
            except Exception:
                pass
            self._toast_job = None
        toast = self._toast_widget
        if toast is None or not self._toast_alive(toast):
            # One toast container is reused for the whole session; destroying
            # and rebuilding it for every message is pure overhead.
            toast = ctk.CTkFrame(
                self,
                fg_color=HOVER_2,
                corner_radius=12,
                border_width=1,
                border_color=color,
            )
            inner = flat(toast)
            inner.pack(padx=14, pady=10)
            dot = label(inner, "●", size=10, color=color)
            dot.pack(side="left", padx=(0, 8))
            text = label(inner, message, size=12, color=TEXT, wraplength=440, justify="left")
            text.pack(side="left")
            toast._toast_dot = dot  # type: ignore[attr-defined]
            toast._toast_text = text  # type: ignore[attr-defined]
            self._toast_widget = toast
        else:
            try:
                toast.configure(border_color=color)
                toast._toast_dot.configure(text_color=color)  # type: ignore[attr-defined]
                toast._toast_text.configure(text=message)  # type: ignore[attr-defined]
            except Exception:
                pass
        toast.place(relx=1.0, rely=1.0, x=-22, y=-18, anchor="se")
        toast.lift()
        self._toast_job = self.after(duration, self._clear_toast)

    @staticmethod
    def _toast_alive(widget: Any) -> bool:
        try:
            return bool(widget.winfo_exists())
        except Exception:
            return False

    def _clear_toast(self) -> None:
        if self._toast_widget is not None and self._toast_alive(self._toast_widget):
            try:
                self._toast_widget.place_forget()
            except Exception:
                pass
        self._toast_job = None

    def confirm(self, title: str, message: str) -> bool:
        try:
            return bool(messagebox.askyesno(title, message, parent=self))
        except Exception:
            return False

    # ------------------------------------------------------------------ helpers
    def is_model_installed(self, precision: str) -> bool:
        return model_installed(self.store.config.model_dir, precision)

    def model_bytes_present(self, precision: str) -> int:
        try:
            return existing_bytes(self.store.config.model_dir, precision)
        except Exception:
            return 0

    def update_setting(self, key: str, value: Any, refresh: bool = True) -> None:
        try:
            setattr(self.store.config, key, value)
            self.store.config.normalise()
            self.store.save()
        except Exception as exc:
            self.show_toast(t(f"设置保存失败：{exc}"), kind="error")
            return
        if refresh:
            self.models_page.refresh()
            self.settings_page.refresh()
            self.workspace.refresh()
            if "queue" in self.pages:
                self.queue_page.refresh()

    def select_precision(self, precision: str) -> None:
        if precision not in MODELS:
            return
        if self._workspace_busy():
            self.show_toast(t("当前图片正在处理中，请等待完成或取消后再切换模型"), kind="warning")
            return
        config = self.store.config
        mapping = dict(getattr(config, "scale_by_model", {}) or {})
        if precision not in mapping:
            # A newly selected model starts at its own default (4x); its
            # previously remembered choice is restored on later switches.
            mapping[precision] = default_scale_for(precision)
            config.scale_by_model = mapping
        self.update_setting("precision", precision)

    def set_workspace_scale(self, scale: int) -> None:
        """Persist the selected multiplier for the active model."""
        config = self.store.config
        precision = config.precision
        value = normalise_scale(precision, scale)
        mapping = dict(getattr(config, "scale_by_model", {}) or {})
        mapping[precision] = value
        config.scale_by_model = mapping
        self.update_setting("default_scale", value, refresh=False)

    def open_folder(self, folder: str | Path) -> None:
        path = Path(folder)
        try:
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception as exc:
            self.show_toast(t(f"无法打开文件夹：{exc}"), kind="error")

    def open_file(self, path: str | Path) -> None:
        target = Path(str(path))
        if not target.is_file():
            self.show_toast(t("文件已被移动或删除"), kind="warning")
            return
        try:
            os.startfile(str(target))  # type: ignore[attr-defined]
        except Exception as exc:
            self.show_toast(t(f"无法打开文件：{exc}"), kind="error")

    def reveal_file(self, path: str | Path) -> None:
        target = Path(str(path))
        if not target.exists():
            self.show_toast(t("文件已被移动或删除"), kind="warning")
            return
        try:
            if self._reveal_with_shell(target):
                return
            subprocess.Popen(["explorer.exe", f"/select,{target}"])
        except Exception as exc:
            self.show_toast(t(f"无法定位文件：{exc}"), kind="error")

    @staticmethod
    def _reveal_with_shell(target: Path) -> bool:
        """Use the shell API so paths with spaces/CJK are selected correctly."""
        import ctypes
        from ctypes import wintypes

        ole32 = ctypes.windll.ole32
        shell32 = ctypes.windll.shell32
        hr_init = ole32.CoInitializeEx(None, 0x2)  # STA
        try:
            shell32.ILCreateFromPathW.restype = ctypes.c_void_p
            shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
            shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
            shell32.SHOpenFolderAndSelectItems.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
            ]
            shell32.ILFree.argtypes = [ctypes.c_void_p]
            pidl = shell32.ILCreateFromPathW(str(target))
            if not pidl:
                return False
            try:
                result = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
            finally:
                shell32.ILFree(pidl)
            return result == 0
        except Exception:
            return False
        finally:
            if hr_init in (0, 1):
                ole32.CoUninitialize()

    def open_notices(self) -> None:
        for name in ("THIRD_PARTY_NOTICES.md", "README.md"):
            path = resource_path(name)
            if path.is_file():
                self.open_file(path)
                return
        webbrowser.open(SOURCE_URL)

    # -------------------------------------------------------------- image input
    def _on_drop(self, event: Any) -> None:
        try:
            paths = list(self.tk.splitlist(event.data))
        except Exception:
            paths = [str(event.data)]
        image_paths = [str(p) for p in paths if Path(p).suffix.lower() in SUPPORTED_SUFFIXES]
        if not image_paths:
            self.show_toast(t("未找到支持的图片格式：PNG / JPG / WebP / BMP / TIFF"), kind="warning")
            return
        if len(image_paths) == 1:
            self.select_image(image_paths[0])
            return
        if self._workspace_busy():
            self.show_toast(t("当前图片正在处理中，请等待完成或取消后再拖入批量图片"), kind="warning")
            return
        self.select_image(image_paths[0])
        added = self.add_paths_to_queue(image_paths, auto_start=True)
        if added:
            self.navigate("queue")

    def select_image(self, path: Optional[str | Path] = None) -> None:
        if self._workspace_busy():
            self.show_toast(t("当前图片正在处理中，请等待完成或取消"), kind="warning")
            return
        if path is None:
            chosen = filedialog.askopenfilename(
                parent=self,
                title=t("选择需要超清放大的图片"),
                filetypes=[
                    (t("支持的图片"), "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                    (t("PNG 图片"), "*.png"),
                    (t("JPEG 图片"), "*.jpg *.jpeg"),
                    (t("WebP 图片"), "*.webp"),
                    (t("所有文件"), "*.*"),
                ],
            )
            if not chosen:
                return
            path = chosen
        file_path = Path(str(path))
        if not file_path.is_file():
            self.show_toast(t("未找到该图片文件"), kind="error")
            return
        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            self.show_toast(t("不支持的图片格式，请使用 PNG / JPG / WebP / BMP / TIFF"), kind="warning")
            return
        try:
            width, height = oriented_image_size(file_path)
            info = f"{truncate(file_path.name, 34)} · {width}×{height} px · {human_bytes(file_path.stat().st_size)}"
            self.input_path = file_path
            self.input_size = (width, height)
            self.workspace.input_size = self.input_size
            self.workspace.preview.set_original(file_path, info)
            if self.current_page != "workspace":
                self.navigate("workspace")
            else:
                self.workspace.refresh(full=False)
        except Exception as exc:
            self.show_toast(t(f"读取图片失败：{exc}"), kind="error", duration=5200)

    def reset_canvas(self) -> None:
        """Return the workspace canvas to its empty, no-image state."""
        if self._workspace_busy():
            self.show_toast(t("当前图片正在处理中，请等待完成或取消"), kind="warning")
            return
        if self.input_path is None and self.workspace.preview.original is None:
            self.show_toast(t("画布已经是空的"), kind="info", duration=1800)
            return
        self.input_path = None
        self.input_size = None
        self.workspace.input_size = None
        self._compare_base_id = None
        self.workspace.preview.clear()
        self.workspace.refresh(full=False)
        self.show_toast(t("画布已重置，可重新选择图片"), kind="success", duration=2400)

    @staticmethod
    def product_caption(record: Dict[str, Any]) -> str:
        key = str(record.get("precision", "int4"))
        if key in LEGACY_MODEL_NAMES:
            name = t(LEGACY_MODEL_NAMES[key])
        else:
            name = short_name(MODELS.get(key, MODELS["int4"]))
        return f"{name} {record.get('scale', 4)}×"

    def compare_base_record(self) -> Optional[Dict[str, Any]]:
        base_id = getattr(self, "_compare_base_id", None)
        if not base_id:
            return None
        return next(
            (record for record in self.store.load_history() if str(record.get("id")) == str(base_id)),
            None,
        )

    def open_product_compare(
        self, left_record: Dict[str, Any], right_record: Dict[str, Any]
    ) -> bool:
        """Compare two finished results in the workspace canvas."""
        if self._workspace_busy():
            self.show_toast(t("当前任务完成后才能进行成品对比"), kind="warning")
            return False
        left = Path(str(left_record.get("output_path") or ""))
        right = Path(str(right_record.get("output_path") or ""))
        missing = [path.name for path in (left, right) if not path.is_file()]
        if missing:
            self.show_toast(t("成品文件已被移动或删除，无法对比"), kind="warning")
            return False
        left_caption = self.product_caption(left_record)
        right_caption = self.product_caption(right_record)
        info = t(f"{left_caption}  ↔  {right_caption}   ·   拖动竖线查看左右差异")
        self.workspace.preview.set_products(
            left,
            right,
            left_caption,
            right_caption,
            info,
        )
        self.navigate("workspace")
        self.show_toast(t("已进入超清画布对比：拖动竖线查看两侧成品差异"), kind="success", duration=3600)
        return True

    def open_record(self, record: Dict[str, Any]) -> None:
        if self._workspace_busy():
            self.show_toast(t("当前任务完成后才能切换查看其他成品"), kind="warning")
            return
        output = Path(str(record.get("output_path", "")))
        if not output.is_file():
            self.show_toast(t("成品文件已被移动或删除"), kind="warning")
            return
        original = Path(str(record.get("input_path", "")))
        original_ok = original.is_file()
        try:
            self.input_path = original if original_ok else None
            self.input_size = None
            if original_ok:
                try:
                    self.input_size = oriented_image_size(original)
                except Exception:
                    self.input_path = None
                    original_ok = False
            self.workspace.input_size = self.input_size
            info = f"{truncate(output.name, 38)} · {record.get('width', '?')}×{record.get('height', '?')} px"
            self.workspace.preview.set_paths(original if original_ok else None, output, info)
            self.workspace.preview.set_mode("compare" if original_ok else "after")
            if self.current_page != "workspace":
                self.navigate("workspace")
            else:
                self.workspace.refresh(full=False)
        except Exception as exc:
            self.show_toast(t(f"加载成品失败：{exc}"), kind="error")

    # --------------------------------------------------------------- model CRUD
    def start_download(self, precision: str, return_to_workspace: bool = False) -> None:
        if precision not in MODELS:
            return
        if self.processing or self.queue_running:
            self.show_toast(t("任务队列正在运行，请先暂停队列或等待当前任务结束再下载模型"), kind="warning")
            self.navigate("models")
            return
        if self.download_state is not None:
            self.show_toast(t("已有模型正在下载，请先等待完成或暂停当前下载"), kind="warning")
            self.navigate("models")
            return
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在下载或安装，请先等待完成或暂停"), kind="warning")
            self.navigate("models")
            return
        config = self.store.config
        spec = MODELS[precision]
        runtime = AIRuntime(runtime_root(config.model_dir)) if spec.needs_runtime else None
        runtime_ready = runtime.installed() if runtime is not None else True
        if self.is_model_installed(precision) and runtime_ready:
            self.show_toast(t(f"{t(MODELS[precision].name)} 已安装，无需重复下载"), kind="success")
            self.select_precision(precision)
            if return_to_workspace:
                self.navigate("workspace")
            return
        cancel_event = threading.Event()
        self._download_cancel = cancel_event
        self.download_state = {
            "precision": precision,
            "return_to_workspace": bool(return_to_workspace),
            "cancelling": False,
        }
        present = 0
        try:
            present = existing_bytes(config.model_dir, precision)
        except Exception:
            present = 0
        self.download_progress = DownloadProgress(
            stage="probing",
            precision=precision,
            done_bytes=present,
            total_bytes=spec.total_bytes,
            message=t("正在初始化极速下载引擎…"),
        )
        self.navigate("models")
        self.models_page.refresh()
        self.workspace.refresh()
        model_dir = config.model_dir

        def runner() -> None:
            try:
                if runtime is not None and not runtime.installed():

                    def runtime_progress(event: RuntimeProgress) -> None:
                        self.ui_queue.put(
                            (
                                "download_progress",
                                DownloadProgress(
                                    stage="runtime",
                                    precision=precision,
                                    done_bytes=event.done_bytes,
                                    total_bytes=event.total_bytes or RUNTIME_BYTES,
                                    current_component="runtime",
                                    current_label=t("AI 运行时"),
                                    message=event.message,
                                ),
                            )
                        )

                    runtime.install(runtime_progress, cancel_event)
                if not model_installed(model_dir, precision):
                    downloader = ModelDownloader(
                        model_dir,
                        precision,
                        mirror_key=config.mirror,
                        connections=config.connections,
                        progress_cb=lambda p: self.ui_queue.put(("download_progress", p)),
                        cancel_event=cancel_event,
                    )
                    try:
                        downloader.download()
                    finally:
                        downloader.close()
                self.ui_queue.put(("download_done", {"ok": True, "precision": precision}))
            except (DownloadCancelled, RuntimeCancelled) as exc:
                self.ui_queue.put(
                    ("download_done", {"ok": False, "cancelled": True, "message": str(exc), "precision": precision})
                )
            except Exception as exc:  # noqa: BLE001
                self.ui_queue.put(
                    ("download_done", {"ok": False, "cancelled": False, "message": str(exc), "precision": precision})
                )

        thread = threading.Thread(target=runner, name="vosr-model-download", daemon=True)
        self._download_thread = thread
        thread.start()

    def cancel_download(self) -> None:
        if self.download_state is None or self._download_cancel is None:
            return
        self.download_state["cancelling"] = True
        self._download_cancel.set()
        self.models_page.refresh()

    # ---------------------------------------------------------- CUDA accelerator
    def start_cuda_download(self) -> None:
        if self.processing or self.queue_running:
            self.show_toast(t("任务队列正在运行，请先暂停队列或等待当前任务结束再下载 CUDA 组件"), kind="warning")
            self.navigate("models")
            return
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，请先等待完成或暂停当前下载再安装 CUDA 组件"), kind="warning")
            self.navigate("models")
            return
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在处理中，请稍候"), kind="info")
            self.navigate("models")
            return
        if is_cuda_runtime_installed():
            self.show_toast(t("CUDA 加速组件已安装，无需重复下载"), kind="success")
            self.models_page.refresh()
            return
        cancel_event = threading.Event()
        self._cuda_cancel = cancel_event
        self.cuda_state = {"cancelling": False}
        self.cuda_progress = CudaProgress(
            stage="probing",
            fraction=0.0,
            done_bytes=0,
            total_bytes=total_download_bytes(),
            message=t("正在选择下载线路…"),
        )
        self.navigate("models")
        self.models_page.refresh()
        self.settings_page.refresh()

        def runner() -> None:
            downloader = CudaRuntimeDownloader(
                progress_cb=lambda p: self.ui_queue.put(("cuda_progress", p)),
                cancel_event=cancel_event,
            )
            try:
                downloader.download_and_install()
                self.ui_queue.put(("cuda_done", {"ok": True}))
            except DownloadCancelled as exc:
                self.ui_queue.put(
                    ("cuda_done", {"ok": False, "cancelled": True, "message": str(exc)})
                )
            except Exception as exc:  # noqa: BLE001
                self.ui_queue.put(
                    ("cuda_done", {"ok": False, "cancelled": False, "message": str(exc)})
                )
            finally:
                downloader.close()

        thread = threading.Thread(target=runner, name="vosr-cuda-download", daemon=True)
        self._cuda_thread = thread
        thread.start()

    def cancel_cuda_download(self) -> None:
        if self.cuda_state is None or self._cuda_cancel is None:
            return
        self.cuda_state["cancelling"] = True
        self._cuda_cancel.set()
        self.models_page.refresh()

    def _handle_cuda_progress(self, progress: CudaProgress) -> None:
        if self.cuda_state is None:
            return
        self.cuda_progress = progress
        self.models_page.refresh()

    def _handle_cuda_done(self, result: Dict[str, Any]) -> None:
        self.cuda_state = None
        self.cuda_progress = None
        self._cuda_cancel = None
        self._cuda_thread = None
        # A warm worker may already have loaded the old runtime; restart it so
        # the next task picks up (or drops) the CUDA component cleanly.
        self._stop_worker()
        self._failed_accelerator_precisions.clear()
        self.models_page.refresh()
        self.settings_page.refresh()
        self.workspace.refresh(full=False)
        if result.get("ok"):
            from ..cuda_runtime import has_nvidia_driver

            if has_nvidia_driver():
                detail = t("后续任务在“自动（优先使用 GPU）”模式下会优先使用 CUDA GPU，无需重启软件。")
                icon = "info"
            else:
                detail = (
                    t("但当前电脑未检测到 NVIDIA 显卡驱动。CUDA 组件只有搭配 NVIDIA 显卡和驱动才会生效，"
                    "未检测到时会自动回退到 DirectML 或 CPU。")
                )
                icon = "warning"
            self.show_toast(t("CUDA 加速组件安装完成"), kind="success", duration=4600)
            try:
                messagebox.showinfo(
                    t("CUDA 加速组件已安装"),
                    t("CUDA 加速组件已安装并完成校验。\n\n") + detail,
                    parent=self,
                    icon=icon,
                )
            except Exception:
                pass
        elif result.get("cancelled"):
            self.show_toast(
                str(result.get("message") or t("CUDA 组件下载已暂停，可随时继续")),
                kind="warning",
                duration=4200,
            )
        else:
            message = str(result.get("message") or t("未知错误"))
            self.show_toast(t(f"CUDA 组件安装未完成：{message}"), kind="error", duration=6200)
            try:
                messagebox.showerror(
                    t("CUDA 加速组件安装未完成"),
                    message + t("\n\n检查网络和磁盘空间后，再次点击下载可断点续传或重试。"),
                    parent=self,
                )
            except Exception:
                pass

    def remove_cuda_runtime(self) -> None:
        if self.processing or self.queue_running:
            self.show_toast(t("推理任务进行中，暂时不能移除 CUDA 组件"), kind="warning")
            return
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，请稍后再移除 CUDA 组件"), kind="warning")
            return
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 组件正在下载或安装，请先暂停或等待完成"), kind="warning")
            return
        if not is_cuda_runtime_installed():
            self.models_page.refresh()
            return
        if not self.confirm(
            t("移除 CUDA 加速组件"),
            t("将删除本机下载的 CUDA 加速组件（约 2.5 GB）。\n\n"
            "移除后“自动”模式会改用 DirectML 或 CPU；仍可在模型中心重新下载。确定要移除吗？"),
        ):
            return
        self._stop_worker()
        runtime_dir = default_runtime_dir()
        try:
            if runtime_dir.exists():
                shutil.rmtree(runtime_dir)
            work_dir = runtime_dir.parent / ".cuda_download"
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
        except Exception as exc:
            self.show_toast(t(f"移除 CUDA 组件失败：{exc}"), kind="error", duration=5200)
            return
        self._failed_accelerator_precisions.clear()
        self.models_page.refresh()
        self.settings_page.refresh()
        self.workspace.refresh(full=False)
        self.show_toast(t("CUDA 加速组件已移除"), kind="success")

    def _handle_download_progress(self, progress: DownloadProgress) -> None:
        if self.download_state is None:
            return
        self.download_progress = progress
        self.models_page.refresh()
        self.workspace.refresh()

    def _handle_download_done(self, result: Dict[str, Any]) -> None:
        state = self.download_state or {}
        return_to_workspace = bool(state.get("return_to_workspace"))
        precision = result.get("precision") or state.get("precision") or self.store.config.precision
        self.download_state = None
        self.download_progress = None
        self._download_cancel = None
        self._download_thread = None
        self.models_page.refresh()
        self.workspace.refresh(full=False)
        self.settings_page.refresh()
        if "queue" in self.pages:
            self.queue_page.refresh()
        if result.get("ok"):
            spec = MODELS[precision]
            self.show_toast(t(f"{t(spec.name)} 下载并校验完成，可以开始超清放大"), kind="success", duration=4400)
            if return_to_workspace and not self.processing:
                self.navigate("workspace")
        elif result.get("cancelled"):
            self.show_toast(t("下载已暂停，已下载分片保留在本机，可随时继续"), kind="warning", duration=4200)
            self.models_page.refresh()
        else:
            message = str(result.get("message") or t("未知下载错误"))
            self.show_toast(t(f"模型下载未完成：{message}"), kind="error", duration=6200)
            try:
                messagebox.showerror(
                    t("模型下载未完成"),
                    message + t("\n\n已下载的分片会保留。检查网络后再次点击下载即可断点续传。"),
                    parent=self,
                )
            except Exception:
                pass
            self.models_page.refresh()

    def delete_model(self, precision: str) -> None:
        if self.processing:
            self.show_toast(t("推理进行中，暂时不能移除模型，请先完成或取消当前任务"), kind="warning")
            return
        if self.download_state is not None:
            self.show_toast(t("请先等待或暂停当前下载，再移除模型"), kind="warning")
            return
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在下载或安装，完成后再移除模型"), kind="warning")
            return
        queued_using = [
            t for t in self.tasks
            if t.get("status") == "queued" and t.get("precision") == precision
        ]
        if queued_using:
            self.show_toast(
                t(f"队列中还有 {len(queued_using)} 个任务使用该模型，请先移除这些排队任务"),
                kind="warning",
            )
            return
        spec = MODELS[precision]
        if not self.confirm(
            t("移除本地模型"),
            t(f"将删除本地的 {t(spec.name)}（约 {human_bytes(spec.total_bytes)}）。\n\n"
            "之后仍可在模型中心重新下载。确定要移除吗？"),
        ):
            return
        target = Path(self.store.config.model_dir) / precision
        try:
            if target.exists():
                shutil.rmtree(target)
        except Exception as exc:
            self.show_toast(t(f"移除模型失败：{exc}"), kind="error")
            return
        other = next(
            (
                key
                for key in MODEL_ORDER
                if key != precision and self.is_model_installed(key)
            ),
            "",
        )
        if self.store.config.precision == precision and other:
            self.store.config.precision = other
            self.store.save()
        self.models_page.refresh()
        self.workspace.refresh()
        self.settings_page.refresh()
        self.show_toast(t(f"{t(spec.name)} 已从本机移除"), kind="success")

    def pick_directory(self, kind: str) -> None:
        if kind == "model" and (
            self.processing
            or self.download_state is not None
            or self.cuda_state is not None
            or any(t.get("status") == "queued" for t in self.tasks)
        ):
            self.show_toast(t("任务进行中或队列有待处理任务时不能更改模型目录"), kind="warning")
            return
        initial = self.store.config.model_dir if kind == "model" else self.store.config.output_dir
        try:
            chosen = filedialog.askdirectory(parent=self, initialdir=initial, title=t("选择目录"))
        except Exception:
            chosen = ""
        if not chosen:
            return
        chosen_path = Path(chosen)
        if kind == "model" and chosen_path.resolve() == Path(self.store.config.model_dir).resolve():
            return
        if kind == "model":
            self.update_setting("model_dir", str(chosen_path))
            self.workspace.refresh(full=False)
            self.models_page.refresh()
            self.show_toast(t("模型目录已更新；新目录需要下载或复制模型文件"), kind="success", duration=4200)
        else:
            self.update_setting("output_dir", str(chosen_path))
            self.models_page.refresh()
            self.show_toast(t("输出目录已更新"), kind="success")

    # --------------------------------------------------------------- queue core
    def _find_task(self, task_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not task_id:
            return None
        return next((t for t in self.tasks if t.get("id") == task_id), None)

    def current_task(self) -> Optional[Dict[str, Any]]:
        return self._find_task(self.current_task_id)

    def _workspace_busy(self) -> bool:
        return bool(self.processing and self._overlay_task_id is not None)

    def _next_queued_task(self) -> Optional[Dict[str, Any]]:
        return next((t for t in self.tasks if t.get("status") == "queued"), None)

    def _save_tasks(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_queue_save < 0.9:
            return
        self._last_queue_save = now
        self.task_store.save(self.tasks)

    def _refresh_queue_badge(self) -> None:
        button = self._nav_buttons.get("queue")
        if button is None:
            return
        pending = sum(1 for t in self.tasks if t.get("status") in ("queued", "running"))
        button.configure(text=f"  ≡    {t('任务队列')}" + (f"  {pending}" if pending else ""))

    def _refresh_queue_ui(self, full_workspace: bool = False) -> None:
        if "queue" in self.pages:
            self.queue_page.refresh()
        self._refresh_queue_badge()
        if "workspace" in self.pages:
            self.workspace.refresh(full=full_workspace)

    def _probe_image_dims(self, path: Path) -> Tuple[int, int]:
        width, height = oriented_image_size(path)
        if width < 1 or height < 1:
            raise ValueError(t("图片尺寸无效"))
        return width, height

    def _make_task(
        self,
        input_path: Path,
        scale: int,
        precision: str,
        seed: int,
        provider: str,
        *,
        show_in_workspace: bool = False,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Dict[str, Any]:
        # Each model exposes its own supported scale levels; normalise defensively.
        precision = precision if precision in MODELS else "int4"
        scale = normalise_scale(precision, scale)
        if str(provider).lower() == "auto" and precision in self._failed_accelerator_precisions:
            provider = "cpu"
        if width is None or height is None:
            width, height = self._probe_image_dims(input_path)
        task_id = uuid.uuid4().hex[:12]
        thumbnail = ""
        try:
            thumbnail = self.store.make_thumbnail(input_path, f"task_{task_id}") or ""
        except Exception:
            thumbnail = ""
        task = new_task_dict(
            task_id,
            input_path,
            input_path.name,
            width,
            height,
            scale,
            precision,
            seed,
            provider,
            show_in_workspace=show_in_workspace,
            thumbnail=thumbnail,
        )
        self._apply_ai_tuning(task)
        return task

    def _apply_ai_tuning(self, task: Dict[str, Any]) -> None:
        """Stamp the diffusion knobs onto a task so the queue keeps them."""
        precision = str(task.get("precision") or "")
        spec = MODELS.get(precision)
        if spec is None or spec.family != "kandinsky":
            return
        config = self.store.config
        creativity = int(getattr(config, "kandinsky_creativity", 4))
        workspace = getattr(self, "workspace", None)
        if workspace is not None and hasattr(workspace, "get_creativity"):
            # The slider persists on a short debounce; reading it directly keeps
            # a task started right after a drag on the value the user sees.
            creativity = int(workspace.get_creativity())
        task["creativity"] = creativity
        task["tile_size"] = int(getattr(config, "kandinsky_tile_size", 1024))
        task["overlap"] = float(getattr(config, "kandinsky_overlap", 0.25))

    def _insert_task(self, task: Dict[str, Any], *, front: bool = False) -> None:
        if front:
            index = next(
                (i for i, t in enumerate(self.tasks) if t.get("status") == "queued"),
                len(self.tasks),
            )
            self.tasks.insert(index, task)
        else:
            self.tasks.append(task)

    # ------------------------------------------------------------ task creation
    def start_processing(self) -> None:
        if self._workspace_busy():
            return
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在下载或安装，完成后即可开始超清放大"), kind="warning")
            self.navigate("models")
            return
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，完成后即可开始超清放大"), kind="warning")
            self.navigate("models")
            return
        if self.input_path is None or not self.input_path.is_file():
            self.show_toast(t("请先选择一张需要放大的图片"), kind="warning")
            return
        precision = self.store.config.precision
        if not self.is_model_installed(precision):
            self.navigate("models")
            self.start_download(precision, return_to_workspace=True)
            return
        scale = int(self.workspace.scale)
        seed = self.workspace.get_seed()
        for queued in self.tasks:
            if (
                queued.get("status") == "queued"
                and queued.get("show_in_workspace")
                and queued.get("input_path") == str(self.input_path)
                and int(queued.get("scale", 4)) == scale
                and queued.get("precision") == precision
            ):
                self.show_toast(t("这张图片已在优先队列中，前面任务完成后会自动处理"), kind="info")
                return
        try:
            task = self._make_task(
                self.input_path,
                scale,
                precision,
                seed,
                self.store.config.provider,
                show_in_workspace=True,
                width=self.input_size[0] if self.input_size else None,
                height=self.input_size[1] if self.input_size else None,
            )
        except Exception as exc:
            self.show_toast(t(f"创建任务失败：{exc}"), kind="error")
            return
        self._insert_task(task, front=True)
        was_idle = not self.processing and not self.queue_running
        self.queue_paused = False
        self.queue_running = True
        if was_idle:
            self._run_finished_count = 0
        self._save_tasks(force=True)
        if not self.processing:
            self._start_next_task()
        else:
            self._refresh_queue_ui()
            self.show_toast(t("已加入优先队列，当前任务完成后立即处理这张图片"), kind="success", duration=3600)

    def enqueue_current_to_queue(self) -> None:
        if self._workspace_busy():
            return
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在下载或安装，完成后再加入队列"), kind="warning")
            self.navigate("models")
            return
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，完成后再加入队列"), kind="warning")
            self.navigate("models")
            return
        if self.input_path is None or not self.input_path.is_file():
            self.show_toast(t("请先选择一张需要放大的图片"), kind="warning")
            return
        precision = self.store.config.precision
        if not self.is_model_installed(precision):
            self.navigate("models")
            self.start_download(precision, return_to_workspace=True)
            return
        scale = int(self.workspace.scale)
        seed = self.workspace.get_seed()
        try:
            task = self._make_task(
                self.input_path,
                scale,
                precision,
                seed,
                self.store.config.provider,
                show_in_workspace=False,
                width=self.input_size[0] if self.input_size else None,
                height=self.input_size[1] if self.input_size else None,
            )
        except Exception as exc:
            self.show_toast(t(f"创建任务失败：{exc}"), kind="error")
            return
        tasks_ahead = sum(1 for t in self.tasks if t.get("status") in ("queued", "running"))
        self._insert_task(task, front=False)
        self._save_tasks(force=True)
        was_idle = not self.processing and not self.queue_running
        if not self.queue_paused:
            if was_idle:
                self._run_finished_count = 0
            self.queue_running = True
        self._refresh_queue_ui()
        if not self.queue_paused and not self.processing:
            self._start_next_task()
        if self.queue_paused:
            self.show_toast(t("已加入队列（队列已暂停，继续队列后处理）"), kind="info", duration=3200)
        else:
            suffix = t(f" · 前面还有 {tasks_ahead} 个任务") if tasks_ahead else ""
            self.show_toast(t(f"已加入队列：{truncate(task['input_name'], 24)} · {scale}×{suffix}"), kind="success", duration=3300)

    def add_paths_to_queue(
        self, paths: List[str], *, auto_start: bool = True
    ) -> List[Dict[str, Any]]:
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在下载或安装，完成后再添加队列任务"), kind="warning")
            self.navigate("models")
            return []
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，完成后再添加队列任务"), kind="warning")
            self.navigate("models")
            return []
        precision = self.store.config.precision
        if not self.is_model_installed(precision):
            self.show_toast(t("当前所选模型尚未下载，请先到模型中心下载模型"), kind="warning")
            self.navigate("models")
            return []
        scale = int(self.workspace.scale)
        seed = self.workspace.get_seed()
        added: List[Dict[str, Any]] = []
        invalid = 0
        for raw in paths:
            file_path = Path(str(raw))
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
                invalid += 1
                continue
            try:
                width, height = self._probe_image_dims(file_path)
                task = self._make_task(
                    file_path,
                    scale,
                    precision,
                    seed,
                    self.store.config.provider,
                    show_in_workspace=False,
                    width=width,
                    height=height,
                )
            except Exception:
                invalid += 1
                continue
            self.tasks.append(task)
            added.append(task)
        if not added:
            self.show_toast(t("未能添加图片：文件无效或格式不受支持"), kind="warning")
            return []
        self._save_tasks(force=True)
        started_now = False
        if auto_start and not self.queue_paused:
            if not self.processing:
                if not self.queue_running:
                    self._run_finished_count = 0
                self.queue_running = True
                started_now = True
        self._refresh_queue_ui()
        if started_now and not self.processing:
            self._start_next_task()
        message = t(f"已添加 {len(added)} 张图片到队列 · {scale}× · {t(MODELS[precision].name)}")
        if self.queue_paused:
            message += t("（队列已暂停，继续后处理）")
        if invalid:
            message += t(f" · 跳过 {invalid} 个无效文件")
        self.show_toast(message, kind="success", duration=3900)
        return added

    def choose_files_for_queue(self) -> None:
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，请稍候再添加队列任务"), kind="warning")
            return
        precision = self.store.config.precision
        if not self.is_model_installed(precision):
            self.show_toast(t("当前所选模型尚未下载，请先到模型中心下载模型"), kind="warning")
            self.navigate("models")
            return
        chosen = filedialog.askopenfilenames(
            parent=self,
            title=t("选择图片，可多选批量加入队列"),
            filetypes=[
                (t("支持的图片"), "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                (t("PNG 图片"), "*.png"),
                (t("JPEG 图片"), "*.jpg *.jpeg"),
                (t("WebP 图片"), "*.webp"),
                (t("所有文件"), "*.*"),
            ],
        )
        if not chosen:
            return
        added = self.add_paths_to_queue(list(chosen), auto_start=True)
        if added and self.current_page != "queue":
            self.navigate("queue")

    # -------------------------------------------------------------- queue control
    def start_queue(self) -> None:
        if self.cuda_state is not None:
            self.show_toast(t("CUDA 加速组件正在下载或安装，完成后再开始队列"), kind="warning")
            self.navigate("models")
            return
        if self.download_state is not None:
            self.show_toast(t("模型正在下载，请等待下载完成后再开始队列"), kind="warning")
            self.navigate("models")
            return
        if self.processing:
            self.queue_paused = False
            self.queue_running = True
            self._refresh_queue_ui()
            return
        next_task = self._next_queued_task()
        if next_task is None:
            self.queue_paused = False
            self.queue_running = False
            self._refresh_queue_ui()
            return
        if not self.is_model_installed(str(next_task.get("precision", "int4"))):
            self.queue_paused = True
            self.queue_running = False
            self._refresh_queue_ui()
            self.show_toast(t("队列中的任务缺少模型，请先到模型中心下载对应版本"), kind="warning", duration=4400)
            self.navigate("models")
            return
        if not self.queue_running:
            self._run_finished_count = 0
        self.queue_paused = False
        self.queue_running = True
        self._save_tasks(force=False)
        self._refresh_queue_ui()
        self._start_next_task()

    def pause_queue(self) -> None:
        self.queue_paused = True
        if self.processing:
            self.queue_running = False
            self._refresh_queue_ui()
            self.show_toast(t("当前任务完成后，队列将暂停"), kind="info", duration=3000)
            return
        self.queue_running = False
        self._stop_worker()
        self._refresh_queue_ui()
        self.show_toast(t("队列已暂停，未开始的任务会保留"), kind="info", duration=2800)

    def toggle_queue(self) -> None:
        if self.processing and not self.queue_paused:
            self.pause_queue()
        elif self.queue_paused:
            self.start_queue()
        else:
            self.start_queue()

    def retry_task(self, task_id: str) -> None:
        task = self._find_task(task_id)
        if task is None or task.get("status") not in ("failed", "cancelled"):
            return
        task.update(
            {
                "status": "queued",
                "progress": 0.0,
                "stage_message": t("等待重新处理"),
                "eta_seconds": None,
                "tile": 0,
                "tiles": 0,
                "error": "",
                "output_path": "",
                "output_width": None,
                "output_height": None,
                "record_id": "",
                "started_at": None,
                "finished_at": None,
                "duration_s": None,
            }
        )
        if not self.is_model_installed(str(task.get("precision", "int4"))):
            self._refresh_queue_ui()
            self.show_toast(t("该任务需要的模型尚未安装，请先到模型中心下载"), kind="warning")
            self.navigate("models")
            return
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        if self.queue_paused:
            self.show_toast(t("已重新排队；队列已暂停，点击「继续队列」后处理"), kind="info", duration=3000)
            return
        if not self.processing:
            if not self.queue_running:
                self._run_finished_count = 0
            self.queue_running = True
            self._start_next_task()
        else:
            self.queue_running = True
            self.show_toast(t("已重新排队，将在前面的任务之后自动处理"), kind="success", duration=3000)

    def remove_task(self, task_id: str) -> None:
        task = self._find_task(task_id)
        if task is None or task.get("status") == "running":
            return
        try:
            self.tasks.remove(task)
            thumb = Path(str(task.get("thumbnail") or ""))
            if (
                thumb.is_file()
                and thumb.parent == self.store.thumb_dir
                and thumb.name.startswith("task_")
            ):
                thumb.unlink(missing_ok=True)
        except Exception:
            pass
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        self.show_toast(t("已从队列移除；输出目录中的成品不受影响"), kind="info", duration=2800)

    def _discard_finished_tasks(self) -> int:
        """Drop ended queue records and their thumbnails from the task list."""
        keep, finished = split_finished_tasks(self.tasks)
        if not finished:
            return 0
        for task in finished:
            try:
                thumb = Path(str(task.get("thumbnail") or ""))
                if (
                    thumb.is_file()
                    and thumb.parent == self.store.thumb_dir
                    and thumb.name.startswith("task_")
                ):
                    thumb.unlink(missing_ok=True)
            except Exception:
                pass
        self.tasks = keep
        return len(finished)

    def clear_finished_tasks(self) -> None:
        removed = self._discard_finished_tasks()
        if removed <= 0:
            return
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        self.show_toast(t(f"已清理 {removed} 条已结束的队列记录，成品与历史保留"), kind="success", duration=3000)

    def open_task_result(self, task: Dict[str, Any]) -> None:
        output = Path(str(task.get("output_path") or ""))
        if not output.is_file():
            self.show_toast(t("成品文件已被移动或删除"), kind="warning")
            return
        record = None
        record_id = str(task.get("record_id") or "")
        for existing in self.store.load_history():
            if (record_id and existing.get("id") == record_id) or existing.get("output_path") == str(output):
                record = existing
                break
        if record is None:
            record = {
                "id": record_id or str(task.get("id") or ""),
                "input_path": str(task.get("input_path") or ""),
                "input_name": str(task.get("input_name") or t("图片")),
                "output_path": str(output),
                "output_name": output.name,
                "scale": int(task.get("scale", 4)),
                "precision": str(task.get("precision", "int4")),
                "width": task.get("output_width") or task.get("input_width", 0) * int(task.get("scale", 4)),
                "height": task.get("output_height") or task.get("input_height", 0) * int(task.get("scale", 4)),
                "elapsed_s": task.get("duration_s"),
                "provider": task.get("provider_label", ""),
                "timestamp": task.get("finished_at") or time.time(),
            }
        self.open_record(record)

    # ---------------------------------------------------------- persistent worker
    def _worker_loop_command(self) -> List[str]:
        if getattr(sys, "frozen", False):
            return [sys.executable, "--worker-loop"]
        return [sys.executable, "-m", "uhd_studio", "--worker-loop"]

    def _unique_output_path(self, input_path: Path, scale: int, precision: str = "int4") -> Path:
        folder = output_folder_for(self.store.config, input_path)
        folder.mkdir(parents=True, exist_ok=True)
        tag = output_tag_for(precision)
        # Source name + model + multiplier; no date/time stamp.
        stem = input_path.stem or "image"
        base = f"{stem}_{tag}_{scale}x"
        extension = output_extension(self.store.config.output_format)
        candidate = folder / f"{base}{extension}"
        counter = 2
        while candidate.exists():
            candidate = folder / f"{base}_{counter}{extension}"
            counter += 1
        return candidate

    def _detach_worker(self) -> None:
        proc = self.proc
        self.proc = None
        self._worker_pid = None
        self._worker_stopping = False
        self._proc_cancelling = False
        self._worker_stdout_thread = None
        try:
            if self._proc_log_handle is not None:
                self._proc_log_handle.close()
        except Exception:
            pass
        self._proc_log_handle = None
        if proc is not None:
            for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass

    def _ensure_worker(self) -> bool:
        if self.proc is not None:
            if self.proc.poll() is None:
                return True
            self._detach_worker()
        job_dir = self.home / "jobs"
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / f"worker-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5]}.log"
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        if not getattr(sys, "frozen", False):
            src_root = str(Path(__file__).resolve().parents[2])
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = src_root + (os.pathsep + existing if existing else "")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc_log_handle = open(log_path, "wb")
            proc = subprocess.Popen(
                self._worker_loop_command(),
                env=env,
                cwd=str(Path.home()),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._proc_log_handle,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except Exception as exc:
            self._worker_start_error = str(exc)
            try:
                if self._proc_log_handle is not None:
                    self._proc_log_handle.close()
            except Exception:
                pass
            self._proc_log_handle = None
            return False
        self.proc = proc
        self._worker_pid = proc.pid
        self._proc_log_path = log_path
        self._worker_start_error = ""
        self._worker_stopping = False
        self._proc_cancelling = False
        reader = threading.Thread(
            target=self._worker_reader, args=(proc,), name="vosr-worker-reader", daemon=True
        )
        self._worker_stdout_thread = reader
        reader.start()
        return True

    def _worker_reader(self, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    if not line:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    self.ui_queue.put(("worker_event", (proc.pid, event)))
        except Exception:
            pass
        finally:
            self.ui_queue.put(("worker_eof", proc.pid))

    def _send_worker_command(self, command: Dict[str, Any]) -> bool:
        try:
            if self.proc is None or self.proc.stdin is None:
                return False
            self.proc.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            return True
        except Exception:
            return False

    def _stop_worker(self) -> None:
        proc = self.proc
        if proc is None:
            self._detach_worker()
            return
        self._worker_stopping = True
        try:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write('{"cmd":"quit"}\n')
                        proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.45)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.45)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
        finally:
            self._detach_worker()

    def _read_worker_log_tail(self, log_path: Optional[Path]) -> str:
        if log_path is None:
            return ""
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")[-1800:]
        except OSError:
            return ""
        lines = [line.strip().replace("\x00", "") for line in text.splitlines()]
        lines = [line for line in lines if line and not set(line) <= set("* ")]
        return " | ".join(lines[-2:])[:420]

    def _start_next_task(self) -> None:
        if self.processing:
            return
        if not self.queue_running or self.queue_paused:
            return
        task = self._next_queued_task()
        if task is None:
            self._after_task_finished()
            return
        if not self.is_model_installed(str(task.get("precision", "int4"))):
            self.queue_paused = True
            self.queue_running = False
            self._stop_worker()
            self._save_tasks(force=True)
            self._refresh_queue_ui()
            self.show_toast(t("队列中的下一个任务缺少模型，队列已暂停；请先到模型中心下载"), kind="warning", duration=4400)
            return
        self._start_task(task)

    def _start_task(self, task: Dict[str, Any]) -> None:
        if self.processing:
            return
        input_path = Path(str(task.get("input_path", "")))
        precision = str(task.get("precision", "int4"))
        if precision not in MODELS:
            precision = "int4"
            task["precision"] = precision
        scale = normalise_scale(precision, task.get("scale", 4))
        task["scale"] = scale
        provider = str(task.get("provider") or self.store.config.provider)
        if (
            precision in self._failed_accelerator_precisions
            and provider.lower() in ("auto", "dml", "directml")
        ):
            provider = "cpu"
            task["provider"] = "cpu"
        output_path = self._unique_output_path(input_path, scale, precision)
        task.update(
            {
                "status": "running",
                "progress": 0.0,
                "stage_message": t("正在启动本地推理引擎…"),
                "eta_seconds": None,
                "tile": 0,
                "tiles": 0,
                "error": "",
                "output_path": str(output_path),
                "output_width": None,
                "output_height": None,
                "record_id": "",
                "started_at": time.time(),
                "finished_at": None,
                "duration_s": None,
            }
        )
        self.current_task_id = str(task["id"])
        self.processing = True
        self._proc_cancelling = False
        self._overlay_task_id = self.current_task_id if task.get("show_in_workspace") else None
        if self._overlay_task_id:
            self.workspace.set_processing(True)
            self.workspace.update_progress(
                {"stage": "prepare", "fraction": 0.012, "message": t("正在启动本地推理引擎…")}
            )
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        if not self._ensure_worker():
            message = t(f"无法启动本地推理进程：{getattr(self, '_worker_start_error', t('未知错误'))}")
            self._fail_task(self.current_task_id, message, modal=bool(self._overlay_task_id))
            return
        command = {
            "cmd": "run",
            "job_id": self.current_task_id,
            "input_path": str(input_path),
            "output_path": str(output_path),
            "scale": scale,
            "precision": precision,
            "model_dir": str(self.store.config.model_dir),
            "provider": provider,
            "seed": int(task.get("seed", 42)),
            "output_format": normalize_output_format(self.store.config.output_format),
            "plan_cache": str(self.home / "acceleration_plan.json"),
        }
        spec = MODELS.get(precision)
        if spec is not None and spec.family == "kandinsky":
            command["creativity"] = int(
                task.get("creativity", self.store.config.kandinsky_creativity)
            )
            command["tile_size"] = int(
                task.get("tile_size", self.store.config.kandinsky_tile_size)
            )
            command["overlap"] = float(
                task.get("overlap", self.store.config.kandinsky_overlap)
            )
        if not self._send_worker_command(command):
            log_path = self._proc_log_path
            tail = self._read_worker_log_tail(log_path)
            self._stop_worker()
            message = t("无法向推理进程发送任务。")
            if tail:
                message += "\n" + tail
            self._fail_task(self.current_task_id or str(task["id"]), message, modal=bool(self._overlay_task_id))

    def _apply_task_progress(self, task: Dict[str, Any], event: Dict[str, Any]) -> None:
        stage = str(event.get("stage") or "")
        fraction = event.get("fraction")
        if fraction is None:
            if stage == "loading":
                fraction = min(0.028, 0.004 + int(event.get("index", 1) or 1) * 0.0055)
            elif stage == "loaded":
                fraction = 0.034
            elif stage == "prepare":
                fraction = 0.008
            else:
                fraction = float(task.get("progress", 0.0) or 0.0)
        try:
            fraction = float(fraction)
        except (TypeError, ValueError):
            fraction = float(task.get("progress", 0.0) or 0.0)
        fraction = max(float(task.get("progress", 0.0) or 0.0), min(1.0, fraction))
        task["progress"] = fraction
        message = str(event.get("message") or "")
        if message:
            task["stage_message"] = message
        task["eta_seconds"] = event.get("eta_seconds")
        if event.get("tiles"):
            task["tiles"] = int(event.get("tiles") or 0)
            task["tile"] = int(event.get("tile") or 0)
        if event.get("provider"):
            task["provider_label"] = str(event.get("provider"))
        if self._overlay_task_id == task.get("id"):
            enriched = dict(event)
            enriched["fraction"] = fraction
            self.workspace.update_progress(enriched)
        self.queue_page.refresh()
        self._save_tasks(force=False)

    def _handle_worker_event(self, pid: int, event: Dict[str, Any]) -> None:
        if pid != self._worker_pid:
            return
        kind = event.get("type")
        if kind in ("ready", "protocol_error"):
            return
        job_id = str(event.get("job_id") or "")
        if not job_id or job_id != self.current_task_id:
            return
        task = self.current_task()
        if task is None:
            return
        if kind in ("status", "progress"):
            self._apply_task_progress(task, event)
        elif kind == "done":
            self._complete_task(task, event)
        elif kind == "error":
            if self._proc_cancelling:
                return
            if self._queue_cpu_retry(task, str(event.get("message") or t("推理后端错误"))):
                return
            modal = self._overlay_task_id == task.get("id")
            self._fail_task(task["id"], str(event.get("message") or t("超清放大失败")), modal=modal)

    def _complete_task(self, task: Dict[str, Any], event: Dict[str, Any]) -> None:
        metadata = dict(event.get("metadata") or {})
        task_id = str(task["id"])
        input_path = Path(str(task.get("input_path", "")))
        output = Path(str(event.get("output_path") or task.get("output_path") or ""))
        if not output.is_file():
            self._fail_task(task_id, t("推理已经完成，但没有找到生成的成品文件。"), modal=self._overlay_task_id == task_id)
            return
        scale = int(metadata.get("scale", task.get("scale", 4)))
        precision = str(metadata.get("precision", task.get("precision", "int4")))
        record_id = uuid.uuid4().hex[:12]
        thumbnail = None
        try:
            thumbnail = self.store.make_thumbnail(output, record_id)
            record = {
                "id": record_id,
                "timestamp": time.time(),
                "input_path": str(input_path),
                "input_name": input_path.name or str(task.get("input_name") or t("图片")),
                "output_path": str(output),
                "output_name": output.name,
                "scale": scale,
                "precision": precision,
                "width": metadata.get("width"),
                "height": metadata.get("height"),
                "input_width": metadata.get("input_width"),
                "input_height": metadata.get("input_height"),
                "elapsed_s": metadata.get("total_elapsed_s", metadata.get("elapsed_s")),
                "provider": metadata.get("provider"),
                "tiles": metadata.get("tiles"),
                "pipeline_used": metadata.get("pipeline_used"),
                "seed": metadata.get("seed"),
                "thumbnail": thumbnail,
            }
            self.store.add_history(record)
            self._workspace_dirty = True
        except Exception as exc:
            self.show_toast(t(f"成品已生成，但保存处理记录失败：{exc}"), kind="warning", duration=4200)
        task.update(
            {
                "status": "done",
                "progress": 1.0,
                "eta_seconds": None,
                "stage_message": t("已完成"),
                "finished_at": time.time(),
                "duration_s": metadata.get("total_elapsed_s", metadata.get("elapsed_s")),
                "output_path": str(output),
                "output_width": metadata.get("width"),
                "output_height": metadata.get("height"),
                "record_id": record_id,
                "provider_label": str(metadata.get("provider") or task.get("provider_label") or ""),
                "tile": int(metadata.get("tiles") or task.get("tiles") or 0),
                "tiles": int(metadata.get("tiles") or task.get("tiles") or 0),
            }
        )
        if thumbnail:
            task["thumbnail"] = thumbnail
        was_overlay = self._overlay_task_id == task_id
        self._run_finished_count += 1
        self.current_task_id = None
        self.processing = False
        self._proc_cancelling = False
        self._overlay_task_id = None
        info = (
            f"{truncate(output.name, 36)} · {metadata.get('width', '?')}×{metadata.get('height', '?')} px"
        )
        if was_overlay:
            try:
                if input_path.is_file():
                    self.workspace.preview.set_paths(input_path, output, info)
                    self.workspace.preview.set_mode("compare")
                else:
                    self.workspace.preview.set_paths(None, output, info)
                    self.workspace.preview.set_mode("after")
            except Exception as exc:
                self.show_toast(t(f"成品已生成，但预览加载失败：{exc}"), kind="warning")
            self.workspace.set_processing(False)
        else:
            self.workspace.refresh(full=True)
        self.history_page.refresh()
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        if was_overlay:
            try:
                self.bell()
            except Exception:
                pass
            self.show_toast(
                t(f"{scale}× 超清成品已生成 · {metadata.get('width', '?')}×{metadata.get('height', '?')} px"),
                kind="success",
                duration=4600,
            )
        else:
            self.show_toast(
                t(f"队列完成：{truncate(str(task.get('input_name') or t('图片')), 22)} · {scale}× · "
                f"{metadata.get('width', '?')}×{metadata.get('height', '?')} px"),
                kind="success",
                duration=3400,
            )
        self._after_task_finished()

    def _queue_cpu_retry(self, task: Dict[str, Any], reason: str = "") -> bool:
        """Retry the current task once on CPU after an accelerator failure.

        DirectML driver problems can surface either as a normal worker error
        event or as a native crash of the isolated worker process. In both
        cases the queue recovers automatically on CPU instead of leaving the
        user with a failed task and a raw ONNX Runtime stack trace.
        """
        task_id = str(task.get("id") or "")
        if self.current_task_id != task_id or not self.processing:
            return False
        if task.get("cpu_fallback_tried"):
            return False
        provider = str(task.get("provider") or "auto").lower()
        if provider not in ("auto", "dml", "directml"):
            return False
        precision = str(task.get("precision", "int4"))
        self._failed_accelerator_precisions.add(precision)
        output_value = str(task.get("output_path") or "")
        if output_value:
            output = Path(output_value)
            for candidate in (output, output.with_name(output.name + ".writing")):
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
        was_overlay = self._overlay_task_id == task_id
        self.current_task_id = None
        self.processing = False
        self._proc_cancelling = False
        self._overlay_task_id = None
        task.update(
            {
                "status": "queued",
                "progress": 0.0,
                "stage_message": t("GPU 后端异常，正在切换 CPU 重试…"),
                "eta_seconds": None,
                "tile": 0,
                "tiles": 0,
                "error": "",
                "output_path": "",
                "output_width": None,
                "output_height": None,
                "record_id": "",
                "started_at": None,
                "finished_at": None,
                "duration_s": None,
                "provider": "cpu",
                "cpu_fallback_tried": True,
            }
        )
        if was_overlay:
            self.workspace.set_processing(False)
        else:
            self.workspace.refresh(full=True)
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        self.show_toast(
            t("GPU 后端初始化异常，当前任务已自动切换 CPU 重试；"
            "后续任务也会优先使用 CPU。"),
            kind="warning",
            duration=5400,
        )
        if not self.queue_paused:
            self.queue_running = True
            self._after_task_finished()
        return True

    def _fail_task(self, task_id: Optional[str], message: str, *, modal: bool = False) -> None:
        task = self._find_task(task_id)
        if task is None:
            return
        task_id = str(task["id"])
        was_overlay = self._overlay_task_id == task_id
        was_current = self.current_task_id == task_id
        if was_current:
            self._run_finished_count += 1
            self.current_task_id = None
            self.processing = False
            self._proc_cancelling = False
            self._overlay_task_id = None
        started = float(task.get("started_at") or time.time())
        task.update(
            {
                "status": "failed",
                "error": message,
                "stage_message": t("处理失败"),
                "eta_seconds": None,
                "finished_at": time.time(),
                "duration_s": round(max(0.0, time.time() - started), 2),
            }
        )
        if was_overlay:
            self.workspace.set_processing(False)
        else:
            self.workspace.refresh(full=True)
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        if modal:
            self._show_error_dialog(t("超清放大失败"), message)
        else:
            self.show_toast(
                t(f"队列任务失败：{truncate(str(task.get('input_name') or t('图片')), 20)} · {truncate(t(message), 80)}"),
                kind="error",
                duration=5400,
            )
        if was_current:
            self._after_task_finished()

    def _finish_cancelled_task(self) -> None:
        task = self.current_task()
        if task is None:
            self.current_task_id = None
            self.processing = False
            self._proc_cancelling = False
            self._overlay_task_id = None
            self._after_task_finished()
            return
        task_id = str(task["id"])
        was_overlay = self._overlay_task_id == task_id
        output_value = str(task.get("output_path") or "")
        if output_value:
            output = Path(output_value)
            for candidate in (output, output.with_name(output.name + ".writing")):
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
        started = float(task.get("started_at") or time.time())
        task.update(
            {
                "status": "cancelled",
                "stage_message": t("已取消"),
                "eta_seconds": None,
                "error": t("已由用户取消"),
                "finished_at": time.time(),
                "duration_s": round(max(0.0, time.time() - started), 2),
            }
        )
        self._run_finished_count += 1
        self.current_task_id = None
        self.processing = False
        self._proc_cancelling = False
        self._overlay_task_id = None
        if was_overlay:
            self.workspace.set_processing(False)
        else:
            self.workspace.refresh(full=True)
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        self.show_toast(
            t("已取消当前任务") if was_overlay else t(f"已取消队列任务：{truncate(str(task.get('input_name') or t('图片')), 22)}"),
            kind="info",
            duration=2800,
        )
        self._after_task_finished()

    def _handle_worker_eof(self, pid: int) -> None:
        if pid != self._worker_pid:
            return
        log_path = self._proc_log_path
        was_cancelling = self._proc_cancelling
        try:
            proc = self.proc
            if proc is not None:
                try:
                    proc.wait(timeout=0.35)
                except Exception:
                    pass
            returncode = proc.poll() if proc is not None else None
        except Exception:
            returncode = None
        self._detach_worker()
        if was_cancelling and self.processing and self.current_task_id:
            self._finish_cancelled_task()
            return
        if self.processing and self.current_task_id:
            task = self.current_task()
            if task is not None and self._queue_cpu_retry(task):
                return
            tail = self._read_worker_log_tail(log_path)
            message = t(f"推理进程意外退出（退出码 {returncode if returncode is not None else t('未知')}）。")
            if tail:
                message += "\n" + tail
            self._fail_task(self.current_task_id, message, modal=bool(self._overlay_task_id))

    def _after_task_finished(self) -> None:
        if self.processing or self.current_task_id is not None:
            return
        if self.queue_running and not self.queue_paused:
            nxt = self._next_queued_task()
            if nxt is not None:
                if not self.is_model_installed(str(nxt.get("precision", "int4"))):
                    self.queue_paused = True
                    self.queue_running = False
                    self._stop_worker()
                    self._save_tasks(force=True)
                    self._refresh_queue_ui()
                    self.show_toast(t("队列中的下一个任务缺少模型，队列已暂停；请先到模型中心下载"), kind="warning", duration=4400)
                    return
                self._start_task(nxt)
                return
            self.queue_running = False
            finished = self._run_finished_count
            self._run_finished_count = 0
            self._stop_worker()
            self._save_tasks(force=True)
            self._refresh_queue_ui()
            if finished > 1:
                self.show_toast(t(f"队列已处理完毕 · 本轮共 {finished} 个任务"), kind="success", duration=4200)
            return
        self.queue_running = False
        queued = sum(1 for t in self.tasks if t.get("status") == "queued")
        self._stop_worker()
        self._save_tasks(force=True)
        self._refresh_queue_ui()
        if self.queue_paused and queued:
            self.show_toast(t(f"队列已暂停 · 还有 {queued} 个任务等待继续"), kind="info", duration=3200)

    def cancel_current_task(self) -> None:
        if not self.processing or self.current_task_id is None or self._proc_cancelling:
            return
        self._proc_cancelling = True
        task = self.current_task()
        if task is not None:
            task["stage_message"] = t("正在取消当前任务…")
        if self._overlay_task_id is not None:
            try:
                self.workspace.cancel_btn.configure(state="disabled", text=t("正在取消…"))
                self.workspace.processing_stage.configure(text=t("正在安全停止推理进程…"))
            except Exception:
                pass
        self.queue_page.refresh()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            self.after(1600, self._force_kill_worker)
        else:
            self._detach_worker()
            self._finish_cancelled_task()

    def cancel_processing(self) -> None:
        self.cancel_current_task()

    def _force_kill_worker(self) -> None:
        if self.processing and self._proc_cancelling and self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass

    def _show_error_dialog(self, title: str, message: str) -> None:
        self.show_toast(message.splitlines()[0], kind="error", duration=5200)
        try:
            messagebox.showerror(title, message, parent=self)
        except Exception:
            pass

    # ---------------------------------------------------------------- queue loop
    def _poll_queue(self) -> None:
        if self._closing:
            return
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                try:
                    if kind == "download_progress":
                        self._handle_download_progress(payload)
                    elif kind == "download_done":
                        self._handle_download_done(payload)
                    elif kind == "cuda_progress":
                        self._handle_cuda_progress(payload)
                    elif kind == "cuda_done":
                        self._handle_cuda_done(payload)
                    elif kind == "worker_event":
                        pid, event = payload
                        self._handle_worker_event(pid, event)
                    elif kind == "worker_eof":
                        self._handle_worker_eof(payload)
                except tk.TclError:
                    return
                except Exception as exc:  # noqa: BLE001
                    try:
                        self.show_toast(t(f"后台事件处理异常：{exc}"), kind="error", duration=4400)
                    except Exception:
                        pass
        except queue.Empty:
            pass
        except tk.TclError:
            return
        if not self._closing:
            self.after(80, self._poll_queue)

    def _on_close(
        self,
        restart_args: Optional[List[str]] = None,
        restart_env: Optional[Dict[str, str]] = None,
    ) -> None:
        if restart_args is None:
            busy = (
                self.processing
                or self.download_state is not None
                or self.cuda_state is not None
            )
            if busy:
                message = (
                    t("当前有下载或图片处理任务正在进行。\n"
                    "退出会中断当前正在进行的任务；排队中尚未开始的图片会保留，"
                    "下次打开后可在任务队列继续。\n\n确定要退出吗？")
                )
            else:
                message = t("确定要关闭超清工坊吗？")
            if not self.confirm(t("关闭超清工坊"), message):
                return
        self._closing = True
        if self._download_cancel is not None:
            self._download_cancel.set()
        if self._cuda_cancel is not None:
            self._cuda_cancel.set()
        if restart_args is None:
            # Finished queue entries only live for the current session: drop
            # them on every real exit so the task list is clean next launch.
            self._discard_finished_tasks()
        self._save_tasks(force=True)
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._detach_worker()
        try:
            from ..single_instance import release_single_instance

            release_single_instance()
        except Exception:
            pass
        self.destroy()
        if restart_args is not None:
            try:
                subprocess.Popen(restart_args, close_fds=True, env=restart_env)
            except Exception:
                pass

def run_app(home: Optional[str | Path] = None, initial_page: str = "workspace") -> int:
    try:
        app = UHDStudio(home=home, initial_page=initial_page)
    except Exception as exc:  # pragma: no cover - startup guard
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(t("超清工坊启动失败"), t(f"{exc}\n\n请检查程序文件是否完整。"))
            root.destroy()
        except Exception:
            pass
        raise
    app.mainloop()
    return 0
