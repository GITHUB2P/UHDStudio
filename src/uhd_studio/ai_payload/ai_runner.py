"""Kandinsky ImageSR 2.0 inference server, executed by the private AI runtime.

The GUI never imports torch: it starts this script with the embedded
interpreter and talks to it over stdin/stdout, one JSON object per line.  The
model stays resident, so a queued batch only pays the 8 GB load once.

Progress
--------
The pipeline tiles the picture and runs one transformer pass per tile, so the
runner wraps ``_tile_predictions`` and reports after every finished tile: the
bar climbs from 22% to 90% smoothly instead of sitting still until the end.
A heartbeat fills the gaps between tiles for small pictures that only produce
one or two tiles.

Commands
--------
{"cmd": "run", "input": "...", "output": "...", "scale": 4, "creativity": 4,
 "model_dir": "...", "device": "cuda"}

Events
------
{"type": "status"|"progress", "stage": ..., "message": ..., "fraction": ...}
{"type": "done", "width": ..., "height": ...}
{"type": "error", "message": ..., "detail": ...}
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

PIPE = None
_EMIT_LOCK = threading.Lock()
PROGRESS_START = 0.22
PROGRESS_END = 0.90


def emit(payload: dict) -> None:
    stream = sys.stdout
    if stream is None:
        return
    with _EMIT_LOCK:
        try:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stream.flush()
        except Exception:
            pass


def stage(name: str, message: str, fraction: float) -> None:
    emit({"type": "progress", "stage": name, "message": message, "fraction": fraction})


class JobProgress:
    """Maps finished tiles onto a 22% → 90% ramp with ETA and a heartbeat."""

    def __init__(self) -> None:
        self.total = 0
        self.done = 0
        self.unit = "图块"
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last = PROGRESS_START
        self._last_emit = time.monotonic()

    def _fraction_for(self, done: int) -> float:
        if self.total <= 0:
            return PROGRESS_START
        share = min(1.0, max(0, done) / float(self.total))
        return PROGRESS_START + (PROGRESS_END - PROGRESS_START) * share

    def _eta(self, fraction: float) -> float | None:
        elapsed = time.monotonic() - self.started
        span = fraction - PROGRESS_START
        if fraction < 0.35 or span <= 0.01 or elapsed <= 0:
            return None
        return elapsed * (1.0 - fraction) / span

    def _send(self, fraction: float, done: int, message: str) -> None:
        self._last = fraction
        self._last_emit = time.monotonic()
        emit(
            {
                "type": "progress",
                "stage": "restore",
                "substage": "tile",
                "tile": min(done, self.total or done),
                "tiles": self.total,
                "fraction": round(fraction, 4),
                "eta_seconds": self._eta(fraction),
                "message": message,
            }
        )

    def set_total(self, total: int, message: str, unit: str = "图块") -> None:
        with self._lock:
            self.total = max(1, int(total))
            self.unit = unit or "图块"
        self._send(PROGRESS_START, 0, message)

    def advance(self, count: int = 1) -> None:
        with self._lock:
            self.done += max(0, int(count))
            done, total, unit = self.done, self.total, self.unit
            fraction = self._fraction_for(done)
            if fraction <= self._last + 1e-4:
                return
        message = (
            "正在准备扩散重建…"
            if done <= 0
            else f"扩散重建中 · {unit} {min(done, total)}/{total}"
        )
        self._send(fraction, done, message)

    def start_heartbeat(self) -> None:
        threading.Thread(target=self._beat, name="kandinsky-progress", daemon=True).start()

    def _beat(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                done, total, last = self.done, self.total, self._last
                unit = self.unit
            if total <= 0:
                continue
            if time.monotonic() - self._last_emit < 1.0:
                continue
            current = self._fraction_for(done)
            next_mark = self._fraction_for(done + 1)
            creep = min(next_mark - 0.004, max(current, last) + 0.012)
            if creep <= last + 1e-4:
                continue
            with self._lock:
                if creep <= self._last:
                    continue
            self._send(creep, done, f"扩散重建中 · {unit} {min(done, total)}/{total}")

    def stop(self) -> None:
        self._stop.set()


def load_pipeline(model_dir: str, device: str):
    import torch  # imported lazily so --version stays cheap

    from kandinsky_image_sr import KandinskyImageSRPipeline

    started = time.monotonic()
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model_path = Path(model_dir)
    convrot = model_path / "transformer" / "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors"
    if not convrot.is_file():
        convrot_candidates = sorted((model_path / "transformer").glob("*ConvRot*.safetensors"))
        convrot = convrot_candidates[0] if convrot_candidates else convrot
    if convrot.is_file():
        if not device.startswith("cuda"):
            raise RuntimeError("Kandinsky 4B INT8 ConvRot 需要 NVIDIA CUDA 显卡运行")
        from kandinsky_image_sr.quantization import load_quantized_pipeline

        stage("load", "正在加载 4B INT8 ConvRot 权重（约 3.7 GiB）…", 0.06)
        pipe = load_quantized_pipeline(model_path, convrot, device, dtype=dtype)
    else:
        stage("load", "正在把 Kandinsky 权重读入显存…", 0.06)
        pipe = KandinskyImageSRPipeline.from_pretrained(model_dir, dtype=dtype)
        pipe = pipe.to(device)
    try:
        from kandinsky_image_sr.acceleration import enable_cudnn_attention

        enable_cudnn_attention(pipe.transformer, torch.device(device))
    except Exception:
        pass
    try:
        pipe.set_progress_bar_config(disable=True)
    except Exception:
        pass
    stage("load", f"模型已加载 · {time.monotonic() - started:.1f} 秒", 0.18)
    return pipe


def resolve_tiling(pipe, scale: int, tile_size=None, overlap=None, *, announce=False):
    """Clamp the requested tiling to what this checkpoint can actually run.

    Baked checkpoints carry a fixed output tile (``baked_latent_size * 8``) and
    the pipeline rejects anything else, so the request is overridden instead of
    failing the job.  Other checkpoints honour the request, rounded down to a
    multiple of the upscale factor.
    """
    default_tile = int(getattr(pipe.config, "tile_size", 1024) or 1024)
    requested = int(tile_size or default_tile)
    baked = getattr(pipe.transformer.config, "baked_latent_size", None)
    if baked:
        effective = int(baked) * 8
        if announce and requested != effective:
            emit(
                {
                    "type": "status",
                    "stage": "restore",
                    "message": (
                        f"该权重自带 {effective} px 固定切块，"
                        f"已忽略自定义的 {requested} px"
                    ),
                }
            )
        return effective, float(
            overlap if overlap is not None
            else getattr(pipe.config, "overlap", 0.25) or 0.25
        )
    factor = max(1, int(scale))
    if requested % factor:
        requested -= requested % factor
    requested = max(factor, requested)
    return requested, float(
        overlap if overlap is not None
        else getattr(pipe.config, "overlap", 0.25) or 0.25
    )


def count_tiles(pipe, source: str, scale: int, tile_size: int, overlap: float) -> int:
    """Reproduce the pipeline's tiling maths so the bar knows the total."""
    try:
        from kandinsky_image_sr.image_processor import image_to_tensor
        from kandinsky_image_sr.tiling import pad_to_min_tile, tile_positions

        lq_tile = max(1, int(tile_size) // max(1, scale))
        stride = max(1, int(lq_tile * (1.0 - float(overlap))))
        tensor = image_to_tensor(source)
        padded, _, _ = pad_to_min_tile(tensor, lq_tile)
        rows = tile_positions(padded.shape[-2], lq_tile, stride)
        cols = tile_positions(padded.shape[-1], lq_tile, stride)
        return max(1, len(rows) * len(cols))
    except Exception:
        return 1


def flash_grid_count(source: str, scale: int, tile_size: int, overlap: float, device=None) -> int:
    """Number of VAE tiles for one Flash encode or decode pass."""
    try:
        from kandinsky_image_sr.fast import full_vae_affordable, vae_grid
        from kandinsky_image_sr.image_processor import image_to_tensor

        height, width = image_to_tensor(source).shape[-2:]
        height *= max(1, int(scale))
        width *= max(1, int(scale))
        # Flash replicates the image up to 496 px and then pads to a
        # multiple of 16, mirroring fast.run_flash().
        padded_h = max(496, height + (-height) % 16)
        padded_w = max(496, width + (-width) % 16)
        if device is not None and full_vae_affordable(padded_h, padded_w, device):
            return 1
        rows, _ = vae_grid(padded_h, tile_size, overlap)
        cols, _ = vae_grid(padded_w, tile_size, overlap)
        return max(1, len(rows) * len(cols))
    except Exception:
        return 1


def run_job(command: dict, pipe):
    import torch

    scale = int(command.get("scale", 4))
    creativity = max(0, min(8, int(command.get("creativity", 4))))
    source = str(command["input"])
    output = Path(command["output"])
    output.parent.mkdir(parents=True, exist_ok=True)

    progress = JobProgress()
    tile_size, overlap = resolve_tiling(
        pipe,
        scale,
        command.get("tile_size"),
        command.get("overlap"),
        announce=True,
    )
    flash = getattr(pipe.transformer.config, "flash_layout", None) is not None
    blocks = len(getattr(pipe.transformer, "visual_transformer_blocks", ()) or ())
    if flash:
        try:
            pipe_device = next(pipe.vae.parameters()).device
        except Exception:
            pipe_device = torch.device("cpu")
        grid = flash_grid_count(source, scale, tile_size, overlap, pipe_device)
        total = max(1, grid * 2 + max(1, blocks))
        vae_desc = "整图 VAE" if grid == 1 else f"共 {grid} 个 VAE 图块"
        progress.set_total(
            total,
            f"开始 {scale}× 轻量重建 · 强度 {creativity} · {vae_desc} + {blocks} 层 DiT",
            unit="步骤",
        )
    else:
        total = count_tiles(pipe, source, scale, tile_size, overlap)
        progress.set_total(
            total,
            f"开始 {scale}× 重建 · 强度 {creativity} · 共 {total} 个图块",
        )

    original = pipe._tile_predictions

    def tracked(chunks, prepare, timestep, device, timestep_index, secondary_pipeline=None):
        for chunk, prediction in original(
            chunks, prepare, timestep, device, timestep_index, secondary_pipeline
        ):
            yield chunk, prediction
            progress.advance(len(chunk))

    if not flash:
        pipe._tile_predictions = tracked

    # Flash runs one full-size latent pass instead of per-tile transformer
    # calls, so report progress at each VAE tile and each of the 47 DiT
    # blocks to keep the bar moving smoothly across the whole pass.
    hooked_attrs: list[str] = []
    if flash:
        original_encode = pipe._encode
        original_decode = pipe._decode

        def tracked_encode(tensor, *args, **kwargs):
            result = original_encode(tensor, *args, **kwargs)
            progress.advance(1)
            return result

        def tracked_decode(tensor):
            result = original_decode(tensor)
            progress.advance(1)
            return result

        pipe._encode = tracked_encode
        pipe._decode = tracked_decode
        hooked_attrs = ["_encode", "_decode"]
        pipe.transformer._progress_hook = progress.advance

    progress.start_heartbeat()
    started = time.monotonic()
    try:
        with torch.inference_mode():
            result = pipe(
                source,
                upscale_factor=scale,
                creativity=creativity,
                tile_size=tile_size,
                overlap=overlap,
            )
    finally:
        progress.stop()
        for attr in hooked_attrs:
            try:
                delattr(pipe, attr)
            except AttributeError:
                pass
        if flash:
            try:
                pipe.transformer._progress_hook = None
            except Exception:
                pass
        if not flash:
            try:
                del pipe._tile_predictions
            except AttributeError:
                pass
    image = result.images[0]
    stage("restore", f"超分完成 · {time.monotonic() - started:.1f} 秒", 0.92)

    tmp = output.with_name(output.name + ".writing")
    stage("export", "正在写出成品…", 0.96)
    image.save(tmp, format="PNG")
    os.replace(tmp, output)
    return image.size


def main() -> int:
    global PIPE
    device = os.environ.get("UHDSTUDIO_AI_DEVICE", "cuda")
    pipe = None
    model_dir = None

    emit({"type": "ready", "pid": os.getpid()})
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except ValueError:
            emit({"type": "error", "message": "runner: 无效的指令"})
            continue
        action = command.get("cmd")
        if action == "quit":
            break
        if action != "run":
            continue
        try:
            requested_dir = str(command.get("model_dir") or model_dir or "")
            if pipe is None or requested_dir != model_dir:
                pipe = None
                model_dir = requested_dir
                pipe = load_pipeline(model_dir, device)
                PIPE = pipe
            size = run_job(command, pipe)
            emit({"type": "done", "width": size[0], "height": size[1]})
        except Exception as exc:  # noqa: BLE001
            emit(
                {
                    "type": "error",
                    "message": str(exc) or "Kandinsky 推理失败",
                    "detail": traceback.format_exc(),
                }
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())