"""Persistence for the multi-task processing queue."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .registry import MODELS, canonical_model_key, normalise_scale


TASK_STATUSES = ("queued", "running", "done", "failed", "cancelled")
ACTIVE_STATUSES = ("queued", "running")


def split_finished_tasks(
    tasks: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split queue records into still-active and finished lists.

    ``queued`` and ``running`` tasks are kept; ``done`` / ``failed`` /
    ``cancelled`` records are treated as finished.
    """
    active: List[Dict[str, Any]] = []
    finished: List[Dict[str, Any]] = []
    for task in tasks:
        if task.get("status") in ACTIVE_STATUSES:
            active.append(task)
        else:
            finished.append(task)
    return active, finished


def new_task_dict(
    task_id: str,
    input_path: Path | str,
    input_name: str,
    input_width: int,
    input_height: int,
    scale: int,
    precision: str,
    seed: int,
    provider: str,
    *,
    show_in_workspace: bool = False,
    thumbnail: str = "",
) -> Dict[str, Any]:
    precision = canonical_model_key(precision)
    precision = precision if precision in MODELS else "int4"
    return {
        "id": task_id,
        "input_path": str(input_path),
        "input_name": input_name,
        "input_width": int(input_width),
        "input_height": int(input_height),
        # Each model has its own selectable multipliers; invalid values fall
        # back to the model's default (4x) so old queued jobs migrate cleanly.
        "scale": normalise_scale(precision, scale),
        "precision": precision,
        "seed": int(seed),
        "provider": provider,
        "show_in_workspace": bool(show_in_workspace),
        "thumbnail": thumbnail,
        "status": "queued",
        "progress": 0.0,
        "stage_message": "等待开始",
        "eta_seconds": None,
        "tile": 0,
        "tiles": 0,
        "error": "",
        "output_path": "",
        "output_width": None,
        "output_height": None,
        "record_id": "",
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "duration_s": None,
        "provider_label": "",
    }


class TaskStore:
    """JSON-backed queue with crash recovery.

    A task that was running when the app closed is restored as queued and its
    partial output is ignored, so the user only has to press "开始队列" once.
    """

    def __init__(self, home: Path | str) -> None:
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.path = self.home / "queue.json"
        self._last_error = ""

    def load(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        tasks: List[Dict[str, Any]] = []
        for raw in data:
            if not isinstance(raw, dict):
                continue
            try:
                task_id = str(raw.get("id") or "").strip()
                input_path = str(raw.get("input_path") or "").strip()
                if not task_id or not input_path:
                    continue
                task = dict(raw)
                task["id"] = task_id
                task["input_path"] = input_path
                raw_precision = canonical_model_key(str(raw.get("precision") or ""))
                task["precision"] = raw_precision if raw_precision in MODELS else "int4"
                task["scale"] = normalise_scale(task["precision"], raw.get("scale", 4))
                task["seed"] = int(raw.get("seed", 42) or 0)
                status = raw.get("status", "queued")
                if status not in TASK_STATUSES:
                    status = "queued"
                was_running = status == "running"
                error_text = str(raw.get("error") or "").lower()
                provider_text = str(raw.get("provider") or "auto").lower()
                gpu_crash = (
                    status == "failed"
                    and provider_text in ("auto", "dml", "directml")
                    and not raw.get("cpu_fallback_tried")
                    and any(
                        marker in error_text
                        for marker in ("dmlexecutionprovider", "directml", "onnxruntime", "推理进程意外退出")
                    )
                )
                if was_running:
                    status = "queued"
                    task["progress"] = 0.0
                    task["eta_seconds"] = None
                    task["stage_message"] = "上次处理被中断，已恢复排队"
                    task["started_at"] = None
                    task["output_path"] = ""
                    task["error"] = ""
                elif gpu_crash:
                    # Migrate tasks that failed because of the old INT8/DirectML
                    # crash. On the fixed build they are retried once on CPU.
                    status = "queued"
                    task["progress"] = 0.0
                    task["eta_seconds"] = None
                    task["stage_message"] = "已切换 CPU 稳定推理，等待重新处理"
                    task["started_at"] = None
                    task["finished_at"] = None
                    task["duration_s"] = None
                    task["output_path"] = ""
                    task["error"] = ""
                    task["provider"] = "cpu"
                    task["cpu_fallback_tried"] = True
                task["status"] = status
                task["show_in_workspace"] = bool(raw.get("show_in_workspace", False))
                task["progress"] = 0.0 if (was_running or gpu_crash) else max(
                    0.0, min(1.0, float(raw.get("progress", 0.0) or 0.0))
                )
                tasks.append(task)
            except (TypeError, ValueError):
                continue
        return tasks

    def save(self, tasks: List[Dict[str, Any]]) -> None:
        clean: List[Dict[str, Any]] = []
        for task in tasks:
            payload = {
                key: value
                for key, value in task.items()
                if not str(key).startswith("_") and isinstance(value, (str, int, float, bool, type(None)))
            }
            clean.append(payload)
        try:
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            self._last_error = ""
        except OSError as exc:
            self._last_error = str(exc)

    @property
    def last_error(self) -> str:
        return self._last_error
