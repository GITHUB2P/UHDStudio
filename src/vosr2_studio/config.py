"""Portable settings and processing history."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .export import normalize_output_format
from .registry import MODELS, canonical_model_key, normalise_scale


def data_home(override: Optional[str | Path] = None) -> Path:
    if override:
        path = Path(override)
    elif os.environ.get("VOSR2_STUDIO_HOME"):
        path = Path(os.environ["VOSR2_STUDIO_HOME"])
    else:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
        path = Path(base) / "VOSR2Studio"
    path.mkdir(parents=True, exist_ok=True)
    return path


# First-install defaults requested for 1.7.19:
#   * model weights live in the shared D:\UHDStudio\models folder
#   * custom outputs live in the current user's Pictures\UHDStudio\OUT folder
# Existing installations keep whatever paths are already saved in config.json.
DEFAULT_MODEL_DIR = r"D:\UHDStudio\models"


def default_output_dir() -> Path:
    return Path.home() / "Pictures" / "UHDStudio" / "OUT"


def default_model_dir() -> str:
    return DEFAULT_MODEL_DIR


# Output tile sides offered in Settings.  Every value is divisible by the
# 1x/2x/4x factors Kandinsky supports.
KANDINSKY_TILE_SIZES = (512, 768, 1024, 1280, 1536)
KANDINSKY_OVERLAPS = (0.10, 0.15, 0.25, 0.35)


@dataclass
class AppConfig:
    model_dir: str = ""
    output_dir: str = ""
    output_mode: str = "custom"
    output_format: str = "png"
    precision: str = "int4"
    default_scale: int = 4
    # Last chosen output multiplier per model (each model has its own levels).
    scale_by_model: Dict[str, int] = field(default_factory=dict)
    mirror: str = "auto"
    connections: int = 16
    provider: str = "auto"
    seed: int = 42
    # Kandinsky ImageSR 2.0 tuning.  ``creativity`` (0-8) selects the diffusion
    # timestep preset; the tile pair is an advanced knob for the tiled restore
    # (baked weights pin their own tile size, the runtime then overrides it).
    kandinsky_creativity: int = 4
    kandinsky_tile_size: int = 1024
    kandinsky_overlap: float = 0.25
    sfw_mode: bool = True
    # UI palette: "light" (default) or "dark" (the navy / mint scheme).
    theme: str = "light"
    # UI language: "zh" (default) or "en".
    language: str = "zh"

    def normalise(self) -> "AppConfig":
        self.precision = canonical_model_key(self.precision)
        if self.precision not in MODELS:
            self.precision = "int4"
        raw_scales = self.scale_by_model if isinstance(self.scale_by_model, dict) else {}
        remapped: Dict[str, Any] = {}
        for key, value in raw_scales.items():
            if canonical_model_key(key) == key and key in MODELS:
                remapped[key] = value
        for key, value in raw_scales.items():
            # Carry a remembered Flash multiplier over to the replacement
            # Kandinsky INT8 slot; explicit new-slot choices win.
            target = canonical_model_key(key)
            if target != key and target in MODELS and target not in remapped:
                remapped[target] = value
        self.scale_by_model = {
            key: normalise_scale(key, remapped[key])
            for key in MODELS
            if key in remapped
        }
        remembered = self.scale_by_model.get(self.precision, self.default_scale)
        self.default_scale = normalise_scale(self.precision, remembered)
        if self.mirror not in ("auto", "hf-mirror.net", "hf-mirror.com", "huggingface.co"):
            self.mirror = "auto"
        self.connections = max(2, min(32, int(self.connections or 16)))
        if self.provider not in ("auto", "dml", "cpu", "cuda"):
            self.provider = "auto"
        self.output_mode = self.output_mode if self.output_mode in ("custom", "source") else "custom"
        self.output_format = normalize_output_format(self.output_format)
        self.seed = max(0, min(2147483647, int(self.seed if self.seed is not None else 42)))
        try:
            self.kandinsky_creativity = max(0, min(8, int(self.kandinsky_creativity)))
        except (TypeError, ValueError):
            self.kandinsky_creativity = 4
        try:
            tile = int(self.kandinsky_tile_size)
        except (TypeError, ValueError):
            tile = 1024
        self.kandinsky_tile_size = tile if tile in KANDINSKY_TILE_SIZES else 1024
        try:
            overlap = float(self.kandinsky_overlap)
        except (TypeError, ValueError):
            overlap = 0.25
        self.kandinsky_overlap = round(min(0.5, max(0.05, overlap)), 2)
        if self.theme not in ("light", "dark"):
            self.theme = "light"
        self.language = str(self.language or "zh").strip().lower()
        if self.language not in ("zh", "en"):
            self.language = "zh"
        return self


def output_folder_for(config: AppConfig, input_path: Optional[Path | str] = None) -> Path:
    """Resolve the destination folder for an output image.

    ``source`` places the result next to its input image; ``custom`` uses the
    configured output directory. Missing folders are created by the caller.
    """
    if getattr(config, "output_mode", "custom") == "source" and input_path:
        return Path(input_path).parent
    return Path(config.output_dir)


class ConfigStore:
    def __init__(self, home: Path | str) -> None:
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.config_path = self.home / "config.json"
        self.history_path = self.home / "history.json"
        self.thumb_dir = self.home / "thumbnails"
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.config = self._load()
        self.config.normalise()

    def _load(self) -> AppConfig:
        data: Dict[str, Any] = {}
        try:
            loaded = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            pass
        valid_names = {field.name for field in fields(AppConfig)}
        config = AppConfig(**{k: v for k, v in data.items() if k in valid_names})
        if not config.model_dir:
            config.model_dir = default_model_dir()
        if not config.output_dir:
            config.output_dir = str(default_output_dir())
        return config

    def save(self) -> None:
        self.config.normalise()
        payload = asdict(self.config)
        with self._lock:
            tmp = self.config_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.config_path)
        for path in (self.config.model_dir, self.config.output_dir, str(self.home)):
            try:
                Path(path).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    def set(self, **changes: Any) -> None:
        for key, value in changes.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        self.config.normalise()
        self.save()

    def load_history(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def save_history(self, items: List[Dict[str, Any]]) -> None:
        with self._lock:
            tmp = self.history_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(items[:100], ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, self.history_path)

    def add_history(self, record: Dict[str, Any]) -> Dict[str, Any]:
        record = dict(record)
        record.setdefault("id", uuid.uuid4().hex[:12])
        record.setdefault("timestamp", time.time())
        items = [record] + [i for i in self.load_history() if i.get("id") != record["id"]]
        self.save_history(items)
        return record

    def make_thumbnail(self, result_path: Path | str, record_id: str) -> Optional[str]:
        try:
            from PIL import Image

            with Image.open(result_path) as image:
                # Ask JPEG decoders for a reduced-scale DCT decode first; this
                # turns a 100MP thumbnail from seconds into a few dozen ms.
                try:
                    image.draft("RGB", (880, 600))
                except Exception:
                    pass
                image.thumbnail((440, 300), Image.Resampling.LANCZOS, reducing_gap=2.0)
                if image.mode in ("RGBA", "LA") or (
                    image.mode == "P" and "transparency" in image.info
                ):
                    rgba = image.convert("RGBA")
                    preview = Image.new("RGB", rgba.size, (255, 255, 255))
                    preview.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    preview = image.convert("RGB")
                canvas = Image.new("RGB", preview.size, (15, 23, 42))
                canvas.paste(preview, (0, 0))
                target = self.thumb_dir / f"{record_id}.jpg"
                canvas.save(target, "JPEG", quality=88)
                return str(target)
        except Exception:
            return None