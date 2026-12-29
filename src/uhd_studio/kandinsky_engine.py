"""Bridge to the optional PyTorch runtime that runs Kandinsky ImageSR models.

The GUI process never imports torch.  A private CPython (see ``ai_runtime``)
loads ``kandinsky_image_sr`` once and keeps the transformer resident;
this engine only shuttles JSON commands and PNG files to it.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PIL import Image

from .ai_runtime import AIRuntime, runtime_root
from .registry import MODELS


class RuntimeMissingError(RuntimeError):
    """The optional PyTorch runtime has not been installed yet."""


class InferenceCancelled(RuntimeError):
    """Raised when the caller cancelled the job."""


class KandinskyEngine:
    def __init__(
        self,
        model_dir: Path | str,
        precision: str = "kandinsky",
        *,
        provider: str = "auto",
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        ai_runtime_dir: Optional[Path | str] = None,
        **_: Any,
    ) -> None:
        self.spec = MODELS[precision]
        self.precision = precision
        self.model_root = Path(model_dir) / precision
        self.model_dir = Path(model_dir)
        self.on_event = on_event
        self.provider = provider
        self.runtime = AIRuntime(ai_runtime_dir or runtime_root(model_dir))
        self.process: Optional[subprocess.Popen[str]] = None
        self._log_handle: Optional[Any] = None
        self.provider_label = "PyTorch CUDA"
        self.pipeline_used = False
        self.cpu_threads = 0
        self._load_seconds = 0.0

    # ------------------------------------------------------------- lifecycle
    def _emit(self, **payload: Any) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(payload)
        except Exception:
            pass

    def _ensure_runtime(self) -> None:
        if not self.runtime.installed():
            raise RuntimeMissingError(
                "Kandinsky 需要先安装 AI 运行时（PyTorch CUDA，约 4.4 GB）。"
                "请到「模型中心」重新点一次下载，软件会自动补装。"
            )
        runner = self.runtime.root / "ai_runner.py"
        if not runner.is_file():
            raise RuntimeMissingError("AI 运行时缺少推理脚本，请重新安装运行时。")
        # App upgrades ship a newer runner (smoother progress); copy it in
        # without touching the installed PyTorch stack.
        self.runtime.sync_payload()
        if self.precision == "kandinsky_int8":
            if not self.runtime.convrot_ready():
                self._emit(
                    type="status",
                    stage="prepare",
                    message="正在补装 INT8 ConvRot 量化组件（comfy-kitchen，首次约 90 MB）…",
                )
                self.runtime.ensure_convrot(
                    progress=lambda event: self._emit(
                        type="status",
                        stage="prepare",
                        message=str(event.message),
                    )
                )

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self.process is not None and self.process.poll() is None:
            return self.process
        self._ensure_runtime()
        runner = self.runtime.root / "ai_runner.py"
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        self._emit(type="status", stage="prepare", message="正在启动 AI 运行时…")
        log_path = self.runtime.root / "ai_runner.log"
        self._log_handle = open(log_path, "a", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen(
            [str(self.runtime.python), str(runner)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_handle,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(self.runtime.root),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        ready = self._read_until({"ready", "error"}, timeout=180)
        if ready.get("type") != "ready":
            self.close()
            raise RuntimeMissingError(ready.get("message") or "AI 运行时启动失败")
        return self.process

    def _read_until(self, kinds: set[str], timeout: float) -> Dict[str, Any]:
        assert self.process is not None and self.process.stdout is not None
        deadline = time.monotonic() + timeout
        while True:
            if time.monotonic() > deadline:
                return {"type": "error", "message": "AI 运行时响应超时"}
            line = self.process.stdout.readline()
            if not line:
                if self.process.poll() is not None:
                    return {"type": "error", "message": "AI 运行时已退出"}
                continue
            text = line.strip()
            if not text:
                continue
            if not text.startswith("{"):
                self._emit(type="status", stage="runtime", message=text[:160])
                continue
            try:
                event = json.loads(text)
            except ValueError:
                continue
            kind = str(event.get("type", ""))
            if kind in {"progress", "status"}:
                payload = {"type": kind, **{k: v for k, v in event.items() if k != "type"}}
                self._emit(**payload)
                continue
            if kind in kinds:
                return event
            if kind == "error":
                return event

    def close(self) -> None:
        process = self.process
        self.process = None
        log_handle = getattr(self, "_log_handle", None)
        self._log_handle = None
        if process is None:
            if log_handle is not None:
                try:
                    log_handle.close()
                except Exception:
                    pass
            return
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write('{"cmd": "quit"}\n')
                process.stdin.flush()
                process.wait(timeout=5)
        except Exception:
            pass
        try:
            if process.poll() is None:
                process.kill()
        except Exception:
            pass
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass

    # ---------------------------------------------------------------- inference
    def upscale(
        self,
        image: Image.Image,
        scale: int = 4,
        seed: int = 0,
        cancel_event: Optional[threading.Event] = None,
        *,
        creativity: int = 4,
        tile_size: int = 1024,
        overlap: float = 0.25,
    ) -> tuple[Image.Image, Dict[str, Any]]:
        process = self._ensure_process()
        assert process.stdin is not None
        started = time.monotonic()
        creativity = max(0, min(8, int(creativity)))
        with tempfile.TemporaryDirectory(prefix="vosr2-kandinsky-") as workspace:
            source = Path(workspace) / "input.png"
            target = Path(workspace) / "output.png"
            image.convert("RGB").save(source, format="PNG")
            command = {
                "cmd": "run",
                "input": str(source),
                "output": str(target),
                "scale": int(scale),
                "creativity": creativity,
                "tile_size": int(tile_size),
                "overlap": float(overlap),
                "model_dir": str(self.model_root),
            }
            self._emit(
                type="progress",
                stage="restore",
                fraction=0.04,
                message=(
                    f"{self.spec.name} · {scale}× 超分中"
                    f"（重建强度 {creativity}）…"
                ),
            )
            process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            process.stdin.flush()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.close()
                    raise InferenceCancelled("超清放大已取消")
                event = self._read_until({"done", "error"}, timeout=3600)
                kind = event.get("type")
                if kind == "done":
                    break
                message = str(event.get("message") or "Kandinsky 推理失败")
                detail = str(event.get("detail") or "")
                raise RuntimeError(message + (f"\n{detail[-800:]}" if detail else ""))
            if not target.is_file():
                raise RuntimeError("Kandinsky 没有写出成品文件")
            with Image.open(target) as opened:
                result = opened.convert("RGB").copy()
        elapsed = time.monotonic() - started
        metadata = {
            "model": self.spec.name,
            "precision": self.precision,
            "provider": self.provider_label,
            "scale": int(scale),
            "width": result.width,
            "height": result.height,
            "elapsed_s": round(elapsed, 2),
            "creativity": creativity,
            "tile_size": int(tile_size),
            "overlap": float(overlap),
        }
        self._emit(
            type="progress",
            stage="restore",
            fraction=0.96,
            message=f"Kandinsky 完成 · {elapsed:.1f} 秒",
        )
        return result, metadata