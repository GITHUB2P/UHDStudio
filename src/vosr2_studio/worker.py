"""Subprocess worker used by the GUI so heavy inference stays cancellable."""

from __future__ import annotations

import json
import inspect
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, TextIO

from .export import format_label, normalize_output_format, save_output_image
from .inference import create_engine, load_image_for_upscale


def _append_event(events_path: Path, event: Dict[str, Any]) -> None:
    with open(events_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()


def _call_upscale(
    engine: Any,
    image: Any,
    scale: int,
    *,
    seed: int,
    creativity: int,
    tile_size: int,
    overlap: float,
):
    """Call an engine's upscale() with only the tuning arguments it supports.

    VOSR2 / Real-ESRGAN / UltraSharp engines take (image, scale, seed) while
    the Kandinsky engine additionally accepts creativity / tile_size /
    overlap. Passing the extra keywords blindly made every ONNX model fail
    with TypeError after the 1.7.2 tuning release.
    """
    try:
        accepted = inspect.signature(engine.upscale).parameters
    except (TypeError, ValueError):
        accepted = {}
    kwargs: Dict[str, Any] = {"seed": seed}
    for name, value in (
        ("creativity", creativity),
        ("tile_size", tile_size),
        ("overlap", overlap),
    ):
        if name in accepted:
            kwargs[name] = value
    return engine.upscale(image, scale, **kwargs)


def run_worker_job(job_path: Path | str, events_path: Path | str) -> int:
    job_path = Path(job_path)
    events_path = Path(events_path)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.write_text("", encoding="utf-8")

    def emit(event: Dict[str, Any]) -> None:
        _append_event(events_path, event)

    started = time.monotonic()
    output_path: Path | None = None
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
        output_path = Path(job["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        emit(
            {
                "type": "status",
                "stage": "prepare",
                "message": "正在读取图片…",
                "pid": os.getpid(),
                "started_at": time.time(),
            }
        )
        image = load_image_for_upscale(job["input_path"])
        engine = create_engine(
            job["model_dir"],
            job.get("precision", "int4"),
            provider=job.get("provider", "auto"),
            on_event=emit,
        )
        result, metadata = _call_upscale(
            engine,
            image,
            int(job.get("scale", 4)),
            seed=int(job.get("seed", 42)),
            creativity=int(job.get("creativity", 4)),
            tile_size=int(job.get("tile_size", 1024)),
            overlap=float(job.get("overlap", 0.25)),
        )
        tmp_path = output_path.with_name(output_path.name + ".writing")
        output_format = normalize_output_format(job.get("output_format", "png"))
        emit(
            {
                "type": "progress",
                "stage": "export",
                "fraction": 0.997,
                "message": f"正在写入 {format_label(output_format)} 成品…",
            }
        )
        save_output_image(result, tmp_path, output_format)
        os.replace(tmp_path, output_path)
        metadata.update(
            {
                "output_path": str(output_path),
                "input_path": str(job["input_path"]),
                "total_elapsed_s": round(time.monotonic() - started, 2),
                "finished_at": time.time(),
                "output_format": output_format,
            }
        )
        emit({"type": "done", "metadata": metadata, "output_path": str(output_path)})
        engine.close()
        return 0
    except Exception as exc:  # noqa: BLE001
        if output_path is not None:
            try:
                output_path.with_name(output_path.name + ".writing").unlink(missing_ok=True)
            except OSError:
                pass
        try:
            emit(
                {
                    "type": "error",
                    "message": str(exc) or "超清放大失败",
                    "detail": traceback.format_exc(),
                    "elapsed_s": round(time.monotonic() - started, 2),
                }
            )
        except Exception:
            pass
        return 1


def worker_cli(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: --worker JOB.json EVENTS.jsonl", file=sys.stderr)
        return 2
    return run_worker_job(argv[0], argv[1])


def _stdout_json(event: Dict[str, Any]) -> None:
    stream = sys.stdout
    if stream is None:
        return
    try:
        stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
    except Exception:
        pass


def run_worker_loop() -> int:
    """Persistent inference worker for the task queue.

    The model is loaded once and reused for consecutive queued jobs, so a
    batch of 20 images pays the multi-second model initialization only once.
    Protocol: one JSON command per stdin line, one JSON event per stdout line.
    Cancellation is immediate: the parent terminates this process and starts
    a fresh one for the next queued task.
    """
    # PyInstaller's windowed bootloader can leave the Python-level streams as
    # None even though the parent supplied valid stdin/stdout pipes. Reopen
    # file descriptors 0/1 in that case so the queue protocol still works.
    if sys.stdin is None:
        try:
            sys.stdin = os.fdopen(os.dup(0), "r", encoding="utf-8", errors="replace")
        except Exception:
            return 3
    if sys.stdout is None:
        try:
            sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", errors="replace", buffering=1)
        except Exception:
            return 3
    for stream_name in ("stdin", "stdout"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
            except Exception:
                pass
    _stdout_json({"type": "ready", "pid": os.getpid()})

    engine: Any = None
    engine_key: tuple[str, str, str, str] | None = None
    emit_lock = threading.Lock()

    def close_engine() -> None:
        nonlocal engine, engine_key
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        engine = None
        engine_key = None

    try:
        for raw in sys.stdin:
            if not raw.strip():
                continue
            try:
                command = json.loads(raw)
            except ValueError:
                _stdout_json({"type": "protocol_error", "message": "invalid command JSON"})
                continue
            action = command.get("cmd")
            if action == "quit":
                break
            if action != "run":
                continue
            job_id = str(command.get("job_id", ""))
            started = time.monotonic()
            output_path: Path | None = None

            def emit(event: Dict[str, Any], _job_id: str = job_id) -> None:
                payload = dict(event)
                payload["job_id"] = _job_id
                with emit_lock:
                    _stdout_json(payload)

            try:
                output_path = Path(command["output_path"])
                output_path.parent.mkdir(parents=True, exist_ok=True)
                precision = str(command.get("precision", "int4"))
                provider = str(command.get("provider", "auto"))
                model_dir = str(command.get("model_dir", ""))
                plan_cache = str(command.get("plan_cache", ""))
                key = (model_dir, precision, provider, plan_cache)
                reused = engine is not None and engine_key == key
                if not reused:
                    close_engine()
                    emit(
                        {
                            "type": "status",
                            "stage": "prepare",
                            "message": "正在启动本地推理引擎…",
                        }
                    )
                    engine = create_engine(
                        model_dir,
                        precision,
                        provider=provider,
                        on_event=emit,
                        plan_cache=plan_cache or None,
                    )
                    engine_key = key
                else:
                    assert engine is not None
                    engine.on_event = emit
                    emit(
                        {
                            "type": "status",
                            "stage": "loaded",
                            "provider": engine.provider_label,
                            "reused_engine": True,
                            "fraction": 0.034,
                            "message": f"模型已驻留 · {engine.provider_label}",
                        }
                    )
                emit(
                    {
                        "type": "status",
                        "stage": "prepare",
                        "message": "正在读取图片…",
                    }
                )
                image = load_image_for_upscale(command["input_path"])
                assert engine is not None
                result, metadata = _call_upscale(
                    engine,
                    image,
                    int(command.get("scale", 4)),
                    seed=int(command.get("seed", 42)),
                    creativity=int(command.get("creativity", 4)),
                    tile_size=int(command.get("tile_size", 1024)),
                    overlap=float(command.get("overlap", 0.25)),
                )
                tmp_path = output_path.with_name(output_path.name + ".writing")
                output_format = normalize_output_format(command.get("output_format", "png"))
                emit(
                    {
                        "type": "progress",
                        "stage": "export",
                        "fraction": 0.997,
                        "message": f"正在写入 {format_label(output_format)} 成品…",
                    }
                )
                save_output_image(result, tmp_path, output_format)
                os.replace(tmp_path, output_path)
                metadata.update(
                    {
                        "output_path": str(output_path),
                        "input_path": str(command["input_path"]),
                        "total_elapsed_s": round(time.monotonic() - started, 2),
                        "finished_at": time.time(),
                        "reused_engine": reused,
                        "pipeline_used": bool(getattr(engine, "pipeline_used", False)),
                        "cpu_threads": int(getattr(engine, "cpu_threads", 0)),
                        "output_format": output_format,
                    }
                )
                emit({"type": "done", "metadata": metadata, "output_path": str(output_path)})
            except Exception as exc:  # noqa: BLE001
                if output_path is not None:
                    try:
                        output_path.with_name(output_path.name + ".writing").unlink(missing_ok=True)
                    except OSError:
                        pass
                close_engine()
                emit(
                    {
                        "type": "error",
                        "message": str(exc) or "超清放大失败",
                        "detail": traceback.format_exc(),
                        "elapsed_s": round(time.monotonic() - started, 2),
                    }
                )
    finally:
        close_engine()
    return 0


def worker_loop_cli() -> int:
    return run_worker_loop()
