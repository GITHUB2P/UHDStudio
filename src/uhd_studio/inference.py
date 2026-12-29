"""VOSR 2.0 one-step super-resolution pipeline on ONNX Runtime.

This follows the reference pipeline published with moonbox-dev/VOSR-ONNX:
4x bicubic conditioning -> 512px tiles (448px stride, 64px feathered overlap)
-> DINOv2 image encoder + Qwen VAE encoder -> one flow step -> VAE decoder
-> feathered blend -> wavelet colour correction.

VOSR 2.0 is natively a 4x model and this application only exposes its true
4x output. The single-graph GAN models (Real-ESRGAN / 4x-UltraSharp V2) also
run natively at 4x; models that advertise 2x/3x options finish with a Lanczos
resize from the native 4x result to the requested target size.
"""

from __future__ import annotations

import gc
import json
import os
import queue as _queue
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .cuda_runtime import activate_cuda_runtime, deactivate_cuda_runtime
from .downloader import model_installed
from .registry import MODELS, NATIVE_SCALE, OVERLAP, REPO_ID, STRIDE, TILE_SIZE


# DirectML (and some CUDA/driver combinations) can raise a native access
# violation when two accelerated sessions execute at the same time. All
# accelerated graph calls in this process share one lock; CPU-only graphs stay
# lock-free so the CPU stages can still overlap with GPU stages.
_ACCELERATOR_LOCK = threading.RLock()


SUPPORTED_SCALES: Tuple[int, ...] = (4,)
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ACCELERATOR_PROVIDERS = (
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
)
PLAN_VERSION = 1
# DirectML runs these two graphs successfully in the INT4 pipeline. The INT4
# transformer (MatMulNBits) and the VAE encoder are kept on CPU because
# DirectML either rejects them or, for some drivers, crashes during graph
# initialization. A per-graph plan can only narrow this allowlist, never widen
# it automatically for DirectML.
DML_SAFE_GRAPH_FLAGS: Dict[str, bool] = {
    "vae_encoder": False,
    "vae_decoder": True,
    "image_encoder": True,
    "transformer": False,
}


class InferenceCancelled(RuntimeError):
    pass


class ModelNotInstalledError(RuntimeError):
    def __init__(self, precision: str) -> None:
        super().__init__(
            f"{MODELS[precision].name} 尚未下载完成，请先到「模型中心」下载模型。"
        )
        self.precision = precision


def _emit(callback: Optional[Callable[[Dict[str, Any]], None]], **payload: Any) -> None:
    if callback is None:
        return
    try:
        callback(payload)
    except Exception:
        pass


@lru_cache(maxsize=1)
def physical_cpu_count() -> int:
    """Return the number of physical cores (not hyper-threads) on Windows.

    ONNX Runtime's transformer step is noticeably faster when its intra-op
    thread pool matches physical P/E cores instead of oversubscribing SMT
    siblings. Falls back to the logical count on other platforms.
    """
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            fn = kernel32.GetLogicalProcessorInformationEx
            fn.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
            fn.restype = wintypes.BOOL
            size = wintypes.DWORD(0)
            # RelationProcessorCore = 0: one entry per physical core.
            fn(0, None, ctypes.byref(size))
            if size.value > 0:
                buffer = ctypes.create_string_buffer(size.value)
                if fn(0, buffer, ctypes.byref(size)):
                    count = 0
                    offset = 0
                    while offset + 8 <= size.value:
                        entry_size = wintypes.DWORD.from_buffer(buffer, offset + 4).value
                        if entry_size < 8:
                            break
                        count += 1
                        offset += entry_size
                    if count > 0:
                        return count
    except Exception:
        pass
    logical = os.cpu_count() or 4
    return max(1, logical if os.name != "nt" else min(logical, max(1, logical // 2)))


def _provider_short(provider: str) -> str:
    if provider == "DmlExecutionProvider":
        return "DirectML GPU"
    if provider == "CUDAExecutionProvider":
        return "CUDA GPU"
    if provider == "TensorrtExecutionProvider":
        return "TensorRT GPU"
    return provider


def tile_positions(length: int) -> List[int]:
    """Start positions for 512px windows with 448px stride and full coverage."""
    if length <= TILE_SIZE:
        return [0]
    last = length - TILE_SIZE
    positions = set(range(0, last + 1, STRIDE))
    positions.add(last)
    return sorted(positions)


def feather_weight(size: int = TILE_SIZE, overlap: int = OVERLAP) -> np.ndarray:
    ramp = np.minimum(np.arange(size, dtype=np.float32) + 1.0, float(overlap)) / float(
        overlap
    )
    edge = np.minimum(ramp, ramp[::-1])
    return np.outer(edge, edge).astype(np.float32)


def reflect_pad_to_min(x: np.ndarray, minimum: int = TILE_SIZE) -> np.ndarray:
    """Pad the two spatial axes with reflection to at least ``minimum``.

    Repeating small reflection pads supports tiny inputs where one reflection
    would ask numpy for a pad wider than the image itself.
    """
    while x.shape[1] < minimum:
        pad = min(x.shape[1] - 1, minimum - x.shape[1])
        if pad <= 0:
            break
        x = np.pad(x, ((0, 0), (0, pad), (0, 0)), mode="reflect")
    while x.shape[2] < minimum:
        pad = min(x.shape[2] - 1, minimum - x.shape[2])
        if pad <= 0:
            break
        x = np.pad(x, ((0, 0), (0, 0), (0, pad)), mode="reflect")
    return x


def output_dimensions(
    width: int, height: int, scale: int, allowed: Optional[Sequence[int]] = None
) -> Tuple[int, int]:
    allowed_scales = SUPPORTED_SCALES if allowed is None else tuple(allowed)
    try:
        value = int(scale)
    except (TypeError, ValueError):
        raise ValueError(f"不支持的放大倍数: {scale}") from None
    if value not in allowed_scales:
        raise ValueError(f"不支持的放大倍数: {scale}")
    return width * value, height * value


# Tile settings for the single-graph 4x models. Keeping the input tile at
# 192-256px limits peak VRAM while still giving each tile enough context for
# clean blending.
CLASSIC_TILE_SETTINGS: Dict[str, Tuple[int, int]] = {
    "realesrgan": (256, 16),
    "ultrasharp": (192, 24),
}


def tile_positions_for(length: int, tile: int, overlap: int) -> List[int]:
    """Start positions for full-size windows covering the full length.

    Windows are spread evenly between 0 and ``length - tile`` so the last
    window never sits almost on top of the previous one; every neighbour
    overlap is still at least ``overlap`` pixels.
    """
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    count = max(2, int(np.ceil((length - overlap) / float(stride))))
    last = length - tile
    if count == 2:
        return [0, last]
    step = last / float(count - 1)
    positions: List[int] = []
    for index in range(count):
        position = int(round(index * step))
        position = max(0, min(last, position))
        if not positions or position > positions[-1]:
            positions.append(position)
    if positions[-1] != last:
        positions[-1] = last
    return positions


def feather_axis_weights(
    length: int, start_overlap: int = 0, end_overlap: int = 0
) -> np.ndarray:
    """1D blend profile: fully opaque in the middle, linear ramps at edges."""
    weights = np.ones(length, dtype=np.float32)
    start = max(0, min(int(start_overlap), length))
    if start > 0:
        weights[:start] = (np.arange(start, dtype=np.float32) + 0.5) / float(start)
    end = max(0, min(int(end_overlap), length))
    if end > 0:
        weights[length - end :] *= (
            np.arange(end, 0, -1, dtype=np.float32) - 0.5
        ) / float(end)
    return weights


def feather_weights_for_tile(
    out_h: int,
    out_w: int,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
) -> np.ndarray:
    """2D blend weight using the actual overlap on each tile edge."""
    y_weights = feather_axis_weights(out_h, top, bottom)
    x_weights = feather_axis_weights(out_w, left, right)
    return np.outer(y_weights, x_weights).astype(np.float32)


def feather_weight_2d(out_h: int, out_w: int, overlap: int) -> np.ndarray:
    """Symmetric 2D feather weight for an output tile of ``out_h x out_w``."""
    return feather_weights_for_tile(out_h, out_w, overlap, overlap, overlap, overlap)


def load_image_for_upscale(path: Path | str) -> Image.Image:
    """Load an input image, honour EXIF rotation and normalise to RGB."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("不支持该图片格式，请选择 PNG、JPG、WebP、BMP 或 TIFF。")
    with Image.open(path) as opened:
        opened.load()
        image = ImageOps.exif_transpose(opened)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            return canvas
        return image.convert("RGB")


class VOSR2Engine:
    """Loaded VOSR2 ONNX graphs. One engine instance handles one precision."""

    def __init__(
        self,
        model_dir: Path | str,
        precision: str = "int4",
        *,
        provider: str = "auto",
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        plan_cache: Optional[Path | str] = None,
        pipeline: bool = True,
        cpu_threads: Optional[int] = None,
    ) -> None:
        if precision not in MODELS:
            raise ValueError(f"未知模型版本: {precision}")
        if MODELS[precision].family != "vosr":
            raise ValueError(f"{MODELS[precision].name} 不是 VOSR 模型，请使用通用超分引擎")
        self.model_dir = Path(model_dir)
        self.precision = precision
        self.spec = MODELS[precision]
        self.on_event = on_event
        self.sessions: Dict[str, Any] = {}
        self.actual_providers: List[str] = []
        self.requested_provider = provider
        self.plan_cache = Path(plan_cache) if plan_cache else None
        self.pipeline_enabled = bool(pipeline)
        self.pipeline_used = False
        self.cpu_threads = max(1, int(cpu_threads or physical_cpu_count()))
        self._ort: Any = None
        self._loaded = False
        self.session_providers: Dict[str, List[str]] = {}
        self._plans: Dict[str, Any] = self._read_plan_cache()
        self._load()

    # ------------------------------------------------------------------ load
    def _read_plan_cache(self) -> Dict[str, Any]:
        if self.plan_cache is None:
            return {}
        try:
            data = json.loads(self.plan_cache.read_text(encoding="utf-8-sig"))
            if int(data.get("version", 0)) == PLAN_VERSION and isinstance(data.get("plans"), dict):
                return dict(data["plans"])
        except (OSError, ValueError, TypeError):
            pass
        return {}

    def _write_plan_cache(self) -> None:
        if self.plan_cache is None:
            return
        try:
            self.plan_cache.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": PLAN_VERSION, "plans": self._plans}
            tmp = self.plan_cache.with_suffix(self.plan_cache.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.plan_cache)
        except OSError:
            pass

    def _plan_key(self, accelerator: str) -> str:
        ort_version = getattr(self._ort, "__version__", "unknown")
        return f"{accelerator}|{ort_version}|{self.precision}"

    def _session_paths(self) -> Dict[str, Path]:
        return {
            name: self.model_dir / self.precision / name / "model.onnx"
            for name in ("vae_encoder", "vae_decoder", "image_encoder", "transformer")
        }

    def _create_session(
        self, name: str, path: Path, providers: List[str]
    ) -> Any:
        ort = self._ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        # Use physical cores even for mixed graphs whose CPU nodes run after a
        # DirectML session falls back. Oversubscribing SMT siblings slows the
        # 1.4B transformer step measurably.
        options.intra_op_num_threads = self.cpu_threads
        options.inter_op_num_threads = 1
        if any(p in ACCELERATOR_PROVIDERS for p in providers):
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        provider_options: List[Dict[str, Any]] = []
        for provider in providers:
            if provider == "DmlExecutionProvider":
                provider_options.append(
                    {
                        "device_id": 0,
                        "execution_mode": "sequential",
                        "performance_preference": "high_performance",
                    }
                )
            else:
                provider_options.append({})
        kwargs: Dict[str, Any] = {"sess_options": options, "providers": providers}
        if any(provider_options):
            kwargs["provider_options"] = provider_options
        return ort.InferenceSession(str(path), **kwargs)

    def _run_graph(self, name: str, feeds: Dict[str, Any]) -> Any:
        """Execute one graph, serializing calls into accelerated sessions."""
        session = self.sessions[name]
        providers = self.session_providers.get(name) or self.actual_providers
        accelerated = any(p in ACCELERATOR_PROVIDERS for p in providers)
        if accelerated:
            with _ACCELERATOR_LOCK:
                return session.run(None, feeds)
        return session.run(None, feeds)

    def _load(self) -> None:
        if not model_installed(self.model_dir, self.precision):
            raise ModelNotInstalledError(self.precision)
        requested = (self.requested_provider or "auto").lower()
        # Explicit DirectML stays on the bundled onnxruntime-directml package;
        # "auto"/"cuda" prefer the optional CUDA component when it is present
        # and an NVIDIA driver is available. If loading the CUDA build fails we
        # roll back to the bundled runtime so "auto" still works.
        activated = False
        if requested in ("auto", "cuda"):
            try:
                activated = activate_cuda_runtime()
            except Exception:
                activated = False
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - environment dependent
            if activated:
                deactivate_cuda_runtime()
                try:
                    import onnxruntime as ort
                except Exception as fallback_exc:
                    raise RuntimeError(
                        "ONNX Runtime 未能加载，无法启动 VOSR2 推理：" + str(fallback_exc)
                    ) from fallback_exc
            else:
                raise RuntimeError(
                    "ONNX Runtime 未能加载，无法启动 VOSR2 推理：" + str(exc)
                ) from exc
        self._ort = ort
        available = list(ort.get_available_providers())
        accelerators: List[str] = []
        # When the CUDA component is active, try CUDA first in automatic mode.
        if requested in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            accelerators.append("CUDAExecutionProvider")
        if requested in ("auto", "dml", "directml") and "DmlExecutionProvider" in available:
            accelerators.append("DmlExecutionProvider")
        # INT8 previously crashed inside DirectML's ML operator initialization
        # because we asked DirectML to take every graph. The image encoder and
        # VAE decoder are the exact same files used successfully by INT4, so
        # only those two safe graphs may use DirectML; the INT8 transformer and
        # VAE encoder always stay on CPU. The per-graph allowlist is enforced
        # below for both precisions. Any accelerator failure falls back to CPU.
        if self.precision == "int8" and accelerators:
            accel_label = _provider_short(accelerators[0])
            _emit(
                self.on_event,
                type="status",
                stage="loading",
                message=f"标准版 INT8 图级安全调度：{accel_label} 仅用于受支持的图…",
            )
        if requested in ("dml", "directml") and "DmlExecutionProvider" not in available:
            raise RuntimeError(
                "当前无法使用 DirectML 加速，请将推理设备切换为「自动」或「仅 CPU 本地推理」。"
            )
        if requested == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "当前未检测到可用的 CUDA 加速组件或 NVIDIA 驱动，"
                "请到「模型中心」下载 CUDA 加速组件，或将推理设备切换为「自动」或「仅 CPU」。"
            )

        paths = self._session_paths()
        names = ("vae_encoder", "vae_decoder", "image_encoder", "transformer")
        labels = {
            "vae_encoder": "潜空间编码器",
            "vae_decoder": "高清解码器",
            "image_encoder": "图像特征编码器",
            "transformer": "一步重建引擎",
        }
        last_error: Optional[BaseException] = None

        def load_group(accelerator: Optional[str], flags: Optional[Dict[str, bool]]):
            loaded: Dict[str, Any] = {}
            assigned_providers: Dict[str, List[str]] = {}
            for index, name in enumerate(names):
                use_accelerator = accelerator is not None and (
                    flags is None or bool(flags.get(name, True))
                )
                group = [accelerator, "CPUExecutionProvider"] if use_accelerator else ["CPUExecutionProvider"]
                _emit(
                    self.on_event,
                    type="status",
                    stage="loading",
                    index=index + 1,
                    count=4,
                    message=f"正在加载{labels[name]}（{index + 1}/4）…",
                )
                session = self._create_session(name, paths[name], group)
                loaded[name] = session
                try:
                    assigned_providers[name] = list(session.get_providers())
                except Exception:
                    assigned_providers[name] = list(group)
                del session
            return loaded, assigned_providers

        def commit(loaded: Dict[str, Any], assigned_providers: Dict[str, List[str]], fallback: List[str]):
            self.sessions = loaded
            self.session_providers = assigned_providers
            combined: List[str] = []
            for name in names:
                for provider_name in assigned_providers.get(name, fallback):
                    if provider_name not in combined:
                        combined.append(provider_name)
            self.actual_providers = combined or list(fallback)
            self._loaded = True

        # 1) Try available accelerators with an optional cached graph-level
        # schedule. Caching avoids repeatedly attempting DirectML for graphs it
        # cannot execute (e.g. int4 MatMulNBits in the transformer).
        for accelerator in accelerators:
            key = self._plan_key(accelerator)
            cached = self._plans.get(key)
            flags: Optional[Dict[str, bool]] = None
            if isinstance(cached, dict) and all(name in cached for name in names):
                flags = {name: bool(cached.get(name, False)) for name in names}
            elif accelerator == "DmlExecutionProvider":
                flags = dict(DML_SAFE_GRAPH_FLAGS)
            if accelerator == "DmlExecutionProvider" and flags is not None:
                flags = {name: bool(flags.get(name, False) and DML_SAFE_GRAPH_FLAGS[name]) for name in names}
            if flags is not None and not any(flags.values()):
                continue
            try:
                loaded, assigned = load_group(accelerator, flags)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                gc.collect()
                _emit(
                    self.on_event,
                    type="status",
                    stage="loading",
                    message=f"{_provider_short(accelerator)} 未能初始化，正在回退到 CPU…",
                )
                continue
            commit(loaded, assigned, [accelerator, "CPUExecutionProvider"])
            self._plans[key] = {
                name: any(p == accelerator for p in assigned.get(name, [])) for name in names
            }
            self._write_plan_cache()
            _emit(
                self.on_event,
                type="status",
                stage="loaded",
                provider=self.provider_label,
                provider_plan={name: assigned.get(name, []) for name in names},
                message=f"模型加载完成 · {self.provider_label}",
            )
            return

        # 2) CPU-only path (also acts as a safe fallback for an accelerator that
        # fails at session creation).
        try:
            loaded, assigned = load_group(None, None)
            commit(loaded, assigned, ["CPUExecutionProvider"])
            _emit(
                self.on_event,
                type="status",
                stage="loaded",
                provider=self.provider_label,
                provider_plan={name: assigned.get(name, []) for name in names},
                message=f"模型加载完成 · {self.provider_label}",
            )
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            gc.collect()
            detail = str(last_error).strip().splitlines()[-1] if last_error else "未知错误"
            raise RuntimeError(f"VOSR2 模型加载失败：{detail}")

    @property
    def provider_label(self) -> str:
        # onnxruntime can silently fall back a single graph to CPU (for example
        # when DirectML does not support an int4 MatMulNBits node). Report what
        # each session actually uses instead of what was requested.
        accelerated: List[str] = []
        names = self.session_providers or {
            name: self.actual_providers for name in self.sessions
        }
        for providers in names.values():
            for provider_name in providers:
                if provider_name in ACCELERATOR_PROVIDERS:
                    if provider_name not in accelerated:
                        accelerated.append(provider_name)
        if not accelerated:
            return "CPU 本地推理"
        if "DmlExecutionProvider" in accelerated:
            engine_name = "DirectML GPU"
        elif "CUDAExecutionProvider" in accelerated:
            engine_name = "CUDA GPU"
        else:
            engine_name = "TensorRT GPU"
        accelerated_count = 0
        for providers in names.values():
            if any(p in ACCELERATOR_PROVIDERS for p in providers):
                accelerated_count += 1
        if accelerated_count >= len(names) and len(names) > 0:
            return f"{engine_name} 加速"
        return f"{engine_name} + CPU 混合加速"

    # --------------------------------------------------------------- inference
    def _single_tile(
        self,
        x: np.ndarray,
        rng: np.random.Generator,
        stage_cb: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
        """Run the four graphs on one [1,3,512,512] float32 tile."""
        tile = x[None, :, :, :].astype(np.float32, copy=True)
        if stage_cb:
            stage_cb("image_encode")
        tokens = self._run_graph("image_encoder", {"lq": tile})[0]
        if stage_cb:
            stage_cb("vae_encode")
        latent = self._run_graph("vae_encoder", {"lq": tile})[0]
        noise = rng.standard_normal(latent.shape, dtype=np.float32)
        if stage_cb:
            stage_cb("transformer")
        z = self._run_graph(
            "transformer", {"lq_latent": latent, "noise": noise, "tokens": tokens}
        )[0]
        if stage_cb:
            stage_cb("decode")
        image = self._run_graph("vae_decoder", {"latent": z})[0][0]
        return np.asarray(image, dtype=np.float32)

    def _has_gpu_session(self) -> bool:
        return any(
            any(provider in ACCELERATOR_PROVIDERS for provider in providers)
            for providers in self.session_providers.values()
        )

    def _run_4x_sequential(
        self,
        x: np.ndarray,
        coords: Sequence[Tuple[int, int]],
        *,
        seed: int,
        cancel_event: Optional[threading.Event],
        on_progress: Callable[[int, int, str], None],
        weights: np.ndarray,
        accumulator: np.ndarray,
        weight_sum: np.ndarray,
    ) -> None:
        total_tiles = len(coords)
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        for tile_index, (y0, x0) in enumerate(coords, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelled("超清放大已取消")
            tile_in = x[:, y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE]
            result = self._single_tile(
                tile_in,
                rng,
                stage_cb=lambda stage, i=tile_index: on_progress(i, total_tiles, stage),
            )
            on_progress(tile_index, total_tiles, "blend")
            tile_h, tile_w = result.shape[1], result.shape[2]
            accumulator[:, y0 : y0 + tile_h, x0 : x0 + tile_w] += result * weights
            weight_sum[y0 : y0 + tile_h, x0 : x0 + tile_w] += weights
            del result, tile_in
            if tile_index % 2 == 0:
                gc.collect()

    def _run_4x_pipeline(
        self,
        x: np.ndarray,
        coords: Sequence[Tuple[int, int]],
        *,
        seed: int,
        cancel_event: Optional[threading.Event],
        on_progress: Callable[[int, int, str], None],
        weights: np.ndarray,
        accumulator: np.ndarray,
        weight_sum: np.ndarray,
    ) -> None:
        """Three-stage GPU/CPU/GPU tile pipeline.

        Each ONNX session is owned by exactly one worker thread, so no session
        is called concurrently. While the CPU is busy with the large one-step
        transformer for tile N, DirectML can encode tile N+1 and decode the
        already finished tile N-1. This overlaps the GPU-bound graphs with the
        CPU-bound graphs and shortens large-image inference without touching
        the model or changing numerical results.
        """
        total_tiles = len(coords)
        enc_q: "_queue.Queue[Any]" = _queue.Queue(maxsize=3)
        dec_q: "_queue.Queue[Any]" = _queue.Queue(maxsize=3)
        abort = threading.Event()
        errors: List[BaseException] = []
        errors_lock = threading.Lock()
        progress_lock = threading.Lock()
        completed = 0

        def is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        def fail(exc: BaseException) -> None:
            with errors_lock:
                errors.append(exc)
            abort.set()

        def put_item(queue: "_queue.Queue[Any]", item: Any) -> bool:
            while not abort.is_set():
                try:
                    queue.put(item, timeout=0.1)
                    return True
                except _queue.Full:
                    continue
            return False

        def get_item(queue: "_queue.Queue[Any]") -> Any:
            while not abort.is_set():
                try:
                    return queue.get(timeout=0.1)
                except _queue.Empty:
                    continue
            return None

        def note_progress(tile_index: int, stage: str) -> None:
            if abort.is_set():
                return
            with progress_lock:
                if not abort.is_set():
                    on_progress(tile_index, total_tiles, stage)

        def encode_loop() -> None:
            try:
                for tile_index, (y0, x0) in enumerate(coords, 1):
                    if is_cancelled():
                        raise InferenceCancelled("超清放大已取消")
                    tile = (
                        x[:, y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE]
                        .astype(np.float32, copy=True)
                    )
                    note_progress(tile_index, "image_encode")
                    tokens = self._run_graph("image_encoder", {"lq": tile[None, ...]})[0]
                    if not put_item(enc_q, (tile_index, y0, x0, tile, tokens)):
                        return
                put_item(enc_q, None)
            except BaseException as exc:  # noqa: BLE001
                fail(exc)

        def cpu_loop() -> None:
            try:
                rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
                while True:
                    item = get_item(enc_q)
                    if item is None:
                        break
                    tile_index, y0, x0, tile, tokens = item
                    if is_cancelled():
                        raise InferenceCancelled("超清放大已取消")
                    note_progress(tile_index, "vae_encode")
                    latent = self._run_graph("vae_encoder", {"lq": tile[None, ...]})[0]
                    noise = rng.standard_normal(latent.shape, dtype=np.float32)
                    note_progress(tile_index, "transformer")
                    z = self._run_graph(
                        "transformer", {"lq_latent": latent, "noise": noise, "tokens": tokens}
                    )[0]
                    del tile, tokens, latent, noise
                    if not put_item(dec_q, (tile_index, y0, x0, z)):
                        return
                put_item(dec_q, None)
            except BaseException as exc:  # noqa: BLE001
                fail(exc)

        encoder = threading.Thread(target=encode_loop, name="vosr-encode", daemon=True)
        cpu = threading.Thread(target=cpu_loop, name="vosr-transform", daemon=True)
        encoder.start()
        cpu.start()
        try:
            while True:
                item = get_item(dec_q)
                if item is None:
                    break
                tile_index, y0, x0, z = item
                if is_cancelled():
                    raise InferenceCancelled("超清放大已取消")
                note_progress(tile_index, "decode")
                image = self._run_graph("vae_decoder", {"latent": z})[0][0]
                result = np.asarray(image, dtype=np.float32)
                tile_h, tile_w = result.shape[1], result.shape[2]
                accumulator[:, y0 : y0 + tile_h, x0 : x0 + tile_w] += result * weights
                weight_sum[y0 : y0 + tile_h, x0 : x0 + tile_w] += weights
                note_progress(tile_index, "blend")
                completed += 1
                del result, image, z, item
                if completed % 2 == 0:
                    gc.collect()
        except BaseException as exc:  # noqa: BLE001
            fail(exc)
        finally:
            abort.set()
            encoder.join()
            cpu.join()
        if errors:
            for error in errors:
                if isinstance(error, InferenceCancelled):
                    raise error
            raise errors[0]
        if is_cancelled():
            raise InferenceCancelled("超清放大已取消")
        if completed != total_tiles:
            raise RuntimeError(f"并行流水线只完成了 {completed}/{total_tiles} 个图块")

    def _run_4x(
        self,
        src: np.ndarray,
        *,
        seed: int,
        cancel_event: Optional[threading.Event],
        on_progress: Callable[[int, int, str], None],
    ) -> np.ndarray:
        """Restore the 4x bicubic source. Returns HxWx3 float32 in 0..1."""
        height, width = src.shape[1], src.shape[2]
        x = reflect_pad_to_min(src, TILE_SIZE)
        padded_height, padded_width = x.shape[1], x.shape[2]
        ys = tile_positions(padded_height)
        xs = tile_positions(padded_width)
        coords = [(y0, x0) for y0 in ys for x0 in xs]
        weights = feather_weight()
        accumulator = np.zeros((3, padded_height, padded_width), dtype=np.float32)
        weight_sum = np.zeros((padded_height, padded_width), dtype=np.float32)

        # Pipelining only pays off with multiple tiles and at least one real
        # GPU graph. Single-tile images and pure-CPU runs use the low-overhead
        # sequential path.
        if self.pipeline_enabled and len(coords) > 1 and self._has_gpu_session():
            try:
                self._run_4x_pipeline(
                    x,
                    coords,
                    seed=seed,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                    weights=weights,
                    accumulator=accumulator,
                    weight_sum=weight_sum,
                )
                self.pipeline_used = True
            except InferenceCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                # Some third-party DirectML drivers do not allow two active
                # sessions at once. Never fail a user's image for that: disable
                # overlap for this engine and redo it with the sequential path.
                self.pipeline_enabled = False
                self.pipeline_used = False
                _emit(
                    self.on_event,
                    type="status",
                    stage="schedule",
                    message=(
                        f"并行调度不可用（{type(exc).__name__}: {str(exc)[:110]}），"
                        "已自动回退到稳定顺序推理…"
                    ),
                )
                accumulator.fill(0)
                weight_sum.fill(0)
                self._run_4x_sequential(
                    x,
                    coords,
                    seed=seed,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                    weights=weights,
                    accumulator=accumulator,
                    weight_sum=weight_sum,
                )
        else:
            self._run_4x_sequential(
                x,
                coords,
                seed=seed,
                cancel_event=cancel_event,
                on_progress=on_progress,
                weights=weights,
                accumulator=accumulator,
                weight_sum=weight_sum,
            )
        sr = accumulator / np.maximum(weight_sum, 1e-6)
        sr = sr[:, :height, :width]
        sr = np.clip((sr.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)
        return np.ascontiguousarray(sr, dtype=np.float32)

    def upscale(
        self,
        image: Image.Image,
        scale: int = 4,
        *,
        seed: int = 42,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """Upscale a PIL image to the native 4x output and return (result, metadata)."""
        if not self._loaded:
            raise RuntimeError("模型尚未加载")
        if scale not in SUPPORTED_SCALES:
            raise ValueError(f"不支持的放大倍数: {scale}")
        image = image.convert("RGB")
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("图片尺寸无效")
        self.pipeline_used = False
        started = time.monotonic()
        target_size = output_dimensions(width, height, scale)

        _emit(self.on_event, type="status", stage="prepare", message="正在准备 4X 条件图…")
        up = image.resize(
            (width * NATIVE_SCALE, height * NATIVE_SCALE), Image.Resampling.BICUBIC
        )
        src = (
            np.asarray(up, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
        ).astype(np.float32, copy=False)
        src = np.ascontiguousarray(src)
        del up

        stage_labels = {
            "image_encode": "分析图像特征",
            "vae_encode": "编码潜空间",
            "transformer": "一步生成式重建",
            "decode": "解码高清图块",
            "blend": "融合图块",
        }
        stage_fractions = {
            "image_encode": 0.06,
            "vae_encode": 0.22,
            "transformer": 0.30,
            "decode": 0.80,
            "blend": 0.985,
        }
        total_tiles_box = {"value": 0}
        max_fraction = {"value": 0.0}

        def on_tile_progress(tile_index: int, total_tiles: int, stage: str) -> None:
            total_tiles_box["value"] = total_tiles
            fraction = ((tile_index - 1) + stage_fractions.get(stage, 0.5)) / total_tiles
            fraction = min(0.965, fraction * 0.965)
            # GPU and CPU stages overlap in the pipelined scheduler, so stage
            # events can arrive slightly out of tile order. Never let the
            # progress bar move backwards.
            fraction = max(fraction, max_fraction["value"])
            max_fraction["value"] = fraction
            elapsed = time.monotonic() - started
            eta = elapsed / fraction * (1.0 - fraction) if fraction > 0.012 else None
            _emit(
                self.on_event,
                type="progress",
                stage="restore",
                substage=stage,
                tile=tile_index,
                tiles=total_tiles,
                fraction=fraction,
                eta_seconds=eta,
                message=(
                    f"图块 {tile_index}/{total_tiles} · "
                    f"{stage_labels.get(stage, '生成中')}"
                ),
            )

        sr = self._run_4x(
            src,
            seed=seed,
            cancel_event=cancel_event,
            on_progress=on_tile_progress,
        )
        del src
        total_tiles = total_tiles_box["value"]

        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelled("超清放大已取消")
        _emit(
            self.on_event,
            type="progress",
            stage="color",
            fraction=0.975,
            message="色彩校正与细节融合…",
        )
        # VOSR's default wavelet colour fix keeps colours anchored to the
        # bicubic source while retaining generated high-frequency detail.
        base = np.asarray(
            image.resize(
                (width * NATIVE_SCALE, height * NATIVE_SCALE), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        ) / 255.0
        sr = np.clip(
            cv2.GaussianBlur(base, (0, 0), 5)
            + sr
            - cv2.GaussianBlur(sr.astype(np.float32, copy=False), (0, 0), 5),
            0.0,
            1.0,
        )
        del base
        restored = Image.fromarray(np.rint(sr * 255.0).astype(np.uint8), "RGB")
        del sr

        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelled("超清放大已取消")
        result = restored
        gc.collect()
        elapsed = time.monotonic() - started
        metadata: Dict[str, Any] = {
            "scale": scale,
            "native_scale": NATIVE_SCALE,
            "width": target_size[0],
            "height": target_size[1],
            "input_width": width,
            "input_height": height,
            "tiles": total_tiles,
            "precision": self.precision,
            "provider": self.provider_label,
            "seed": int(seed),
            "elapsed_s": round(elapsed, 2),
            "pipeline_used": bool(self.pipeline_used),
            "cpu_threads": int(self.cpu_threads),
            "uses_lanczos_for_scale": False,
            "model": "VOSR 2.0",
            "source": REPO_ID,
        }
        _emit(
            self.on_event,
            type="progress",
            stage="export",
            fraction=0.995,
            message="正在生成最终图像…",
        )
        return result, metadata

    def close(self) -> None:
        self.sessions.clear()
        self._loaded = False
        gc.collect()

    def __enter__(self) -> "VOSR2Engine":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class SingleGraphUpscaleEngine:
    """Single-graph 4x super-resolution (Real-ESRGAN / 4x-UltraSharp V2).

    The model consumes RGB float32 in 0..1 and outputs the same normalisation
    at 4x resolution. Large inputs are split into overlapping tiles and
    feathered together so VRAM stays bounded.
    """

    def __init__(
        self,
        model_dir: Path | str,
        precision: str = "realesrgan",
        *,
        provider: str = "auto",
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        plan_cache: Optional[Path | str] = None,
        pipeline: bool = True,
        cpu_threads: Optional[int] = None,
    ) -> None:
        if precision not in MODELS:
            raise ValueError(f"未知模型版本: {precision}")
        spec = MODELS[precision]
        if spec.family != "classic" or len(spec.files) != 1:
            raise ValueError(f"{spec.name} 不是单图超分模型")
        self.model_dir = Path(model_dir)
        self.precision = precision
        self.spec = spec
        self.on_event = on_event
        self.requested_provider = provider
        self.plan_cache = Path(plan_cache) if plan_cache else None
        self.pipeline_enabled = False
        self.pipeline_used = False
        self.cpu_threads = max(1, int(cpu_threads or physical_cpu_count()))
        self.tile_size, self.overlap = CLASSIC_TILE_SETTINGS.get(precision, (256, 16))
        self._ort: Any = None
        self._loaded = False
        self.session: Any = None
        self.session_providers: List[str] = []
        self._input_name = "input"
        self._weight_cache: Dict[Tuple[int, ...], np.ndarray] = {}
        self._load()

    # ------------------------------------------------------------------ load
    @property
    def model_path(self) -> Path:
        return self.model_dir / self.precision / self.spec.files[0].component / "model.onnx"

    def _create_session(self, providers: List[str]) -> Any:
        ort = self._ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        options.intra_op_num_threads = self.cpu_threads
        options.inter_op_num_threads = 1
        if any(p in ACCELERATOR_PROVIDERS for p in providers):
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        provider_options: List[Dict[str, Any]] = []
        for provider in providers:
            if provider == "DmlExecutionProvider":
                provider_options.append(
                    {
                        "device_id": 0,
                        "execution_mode": "sequential",
                        "performance_preference": "high_performance",
                    }
                )
            else:
                provider_options.append({})
        kwargs: Dict[str, Any] = {"sess_options": options, "providers": providers}
        if any(provider_options):
            kwargs["provider_options"] = provider_options
        return ort.InferenceSession(str(self.model_path), **kwargs)

    def _load(self) -> None:
        if not model_installed(self.model_dir, self.precision):
            raise ModelNotInstalledError(self.precision)
        if not self.model_path.is_file():
            raise ModelNotInstalledError(self.precision)
        requested = (self.requested_provider or "auto").lower()
        activated = False
        if requested in ("auto", "cuda"):
            try:
                activated = activate_cuda_runtime()
            except Exception:
                activated = False
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - environment dependent
            if activated:
                deactivate_cuda_runtime()
                try:
                    import onnxruntime as ort
                except Exception as fallback_exc:
                    raise RuntimeError(
                        "ONNX Runtime 未能加载，无法启动模型推理：" + str(fallback_exc)
                    ) from fallback_exc
            else:
                raise RuntimeError(
                    "ONNX Runtime 未能加载，无法启动模型推理：" + str(exc)
                ) from exc
        self._ort = ort
        available = list(ort.get_available_providers())
        accelerators: List[str] = []
        if requested in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            accelerators.append("CUDAExecutionProvider")
        if requested in ("auto", "dml", "directml") and "DmlExecutionProvider" in available:
            accelerators.append("DmlExecutionProvider")
        if requested in ("dml", "directml") and "DmlExecutionProvider" not in available:
            raise RuntimeError(
                "当前无法使用 DirectML 加速，请将推理设备切换为「自动」或「仅 CPU 本地推理」。"
            )
        if requested == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "当前未检测到可用的 CUDA 加速组件或 NVIDIA 驱动，"
                "请到「模型中心」下载 CUDA 加速组件，或将推理设备切换为「自动」或「仅 CPU」。"
            )

        last_error: Optional[BaseException] = None
        for accelerator in accelerators:
            _emit(
                self.on_event,
                type="status",
                stage="loading",
                message=f"正在加载 {self.spec.name}（{_provider_short(accelerator)}）…",
            )
            try:
                session = self._create_session([accelerator, "CPUExecutionProvider"])
                self.session = session
                self.session_providers = list(session.get_providers())
                try:
                    inputs = session.get_inputs()
                    if inputs:
                        self._input_name = inputs[0].name
                except Exception:
                    pass
                self._loaded = True
                _emit(
                    self.on_event,
                    type="status",
                    stage="loaded",
                    provider=self.provider_label,
                    message=f"{self.spec.name} 加载完成 · {self.provider_label}",
                )
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self.session = None
                self.session_providers = []
                gc.collect()
                _emit(
                    self.on_event,
                    type="status",
                    stage="loading",
                    message=f"{_provider_short(accelerator)} 未能初始化，正在回退到 CPU…",
                )

        # CPU-only path and safe fallback.
        _emit(
            self.on_event,
            type="status",
            stage="loading",
            message=f"正在加载 {self.spec.name}（CPU 本地推理）…",
        )
        try:
            session = self._create_session(["CPUExecutionProvider"])
            self.session = session
            self.session_providers = list(session.get_providers())
            try:
                inputs = session.get_inputs()
                if inputs:
                    self._input_name = inputs[0].name
            except Exception:
                pass
            self._loaded = True
            _emit(
                self.on_event,
                type="status",
                stage="loaded",
                provider=self.provider_label,
                message=f"{self.spec.name} 加载完成 · {self.provider_label}",
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            self.session = None
            gc.collect()
            detail = str(last_error).strip().splitlines()[-1] if last_error else "未知错误"
            raise RuntimeError(f"{self.spec.name} 模型加载失败：{detail}")

    @property
    def provider_label(self) -> str:
        providers = self.session_providers or (
            list(self.session.get_providers()) if self.session is not None else []
        )
        if "DmlExecutionProvider" in providers:
            return "DirectML GPU 加速"
        if "CUDAExecutionProvider" in providers:
            return "CUDA GPU 加速"
        if "TensorrtExecutionProvider" in providers:
            return "TensorRT GPU 加速"
        return "CPU 本地推理"

    # --------------------------------------------------------------- inference
    def _run_session(self, tile: np.ndarray) -> np.ndarray:
        providers = self.session_providers or (
            list(self.session.get_providers()) if self.session is not None else []
        )
        accelerated = any(p in ACCELERATOR_PROVIDERS for p in providers)
        feed = {self._input_name: np.ascontiguousarray(tile, dtype=np.float32)}
        if accelerated:
            with _ACCELERATOR_LOCK:
                output = self.session.run(None, feed)[0]
        else:
            output = self.session.run(None, feed)[0]
        return np.asarray(output[0], dtype=np.float32)

    def _weights_for(
        self,
        out_h: int,
        out_w: int,
        top: int = 0,
        bottom: int = 0,
        left: int = 0,
        right: int = 0,
    ) -> np.ndarray:
        key = (out_h, out_w, top, bottom, left, right)
        weights = self._weight_cache.get(key)
        if weights is None:
            weights = feather_weights_for_tile(out_h, out_w, top, bottom, left, right)
            self._weight_cache[key] = weights
        return weights

    def upscale(
        self,
        image: Image.Image,
        scale: int = 4,
        *,
        seed: int = 42,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        if not self._loaded or self.session is None:
            raise RuntimeError("模型尚未加载")
        allowed_scales = tuple(self.spec.scales or SUPPORTED_SCALES)
        if scale not in allowed_scales:
            options = " / ".join(f"{value}×" for value in allowed_scales)
            raise ValueError(
                f"{self.spec.name} 不支持 {scale}× 放大，可选倍率：{options}"
            )
        image = image.convert("RGB")
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("图片尺寸无效")
        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelled("超清放大已取消")
        self.pipeline_used = False
        started = time.monotonic()
        target_size = output_dimensions(width, height, scale, allowed_scales)

        _emit(
            self.on_event,
            type="status",
            stage="prepare",
            message=f"正在准备 {self.spec.name} 原生 4× 超分输入…",
        )
        src = (
            np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        ).astype(np.float32, copy=False)
        src = np.ascontiguousarray(src[None, ...])
        ys = tile_positions_for(height, self.tile_size, self.overlap)
        xs = tile_positions_for(width, self.tile_size, self.overlap)
        tile_h = min(self.tile_size, height)
        tile_w = min(self.tile_size, width)
        coords = [(y0, x0) for y0 in ys for x0 in xs]
        total_tiles = len(coords)
        tile_meta: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
        for y_index, y0 in enumerate(ys):
            top = (ys[y_index - 1] + tile_h - y0) if y_index > 0 else 0
            bottom = (y0 + tile_h - ys[y_index + 1]) if y_index + 1 < len(ys) else 0
            for x_index, x0 in enumerate(xs):
                left = (xs[x_index - 1] + tile_w - x0) if x_index > 0 else 0
                right = (x0 + tile_w - xs[x_index + 1]) if x_index + 1 < len(xs) else 0
                tile_meta[(y0, x0)] = (top, bottom, left, right)
        accumulate = total_tiles > 1
        accumulator = (
            np.zeros((3, height * NATIVE_SCALE, width * NATIVE_SCALE), dtype=np.float32)
            if accumulate
            else None
        )
        weight_sum = (
            np.zeros((height * NATIVE_SCALE, width * NATIVE_SCALE), dtype=np.float32)
            if accumulate
            else None
        )
        single_output: Optional[np.ndarray] = None
        max_fraction = 0.05

        def note_progress(tile_index: int, fraction_value: float, message: str, stage: str = "restore") -> None:
            nonlocal max_fraction
            fraction = max(max_fraction, min(0.965, fraction_value))
            max_fraction = fraction
            elapsed = time.monotonic() - started
            eta = elapsed / fraction * (1.0 - fraction) if fraction > 0.02 else None
            _emit(
                self.on_event,
                type="progress",
                stage=stage,
                substage="tile",
                tile=tile_index,
                tiles=total_tiles,
                fraction=fraction,
                eta_seconds=eta,
                message=message,
            )

        try:
            for tile_index, (y0, x0) in enumerate(coords, 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise InferenceCancelled("超清放大已取消")
                note_progress(
                    tile_index,
                    0.05 + 0.92 * ((tile_index - 1) / max(1, total_tiles)),
                    f"图块 {tile_index}/{total_tiles} · {self.spec.name} 超分中",
                )
                tile_in = src[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w]
                output = self._run_session(tile_in)
                out_h, out_w = output.shape[1], output.shape[2]
                if accumulate:
                    assert accumulator is not None and weight_sum is not None
                    top, bottom, left, right = tile_meta[(y0, x0)]
                    weights = self._weights_for(
                        out_h,
                        out_w,
                        top * NATIVE_SCALE,
                        bottom * NATIVE_SCALE,
                        left * NATIVE_SCALE,
                        right * NATIVE_SCALE,
                    )
                    ay, ax = y0 * NATIVE_SCALE, x0 * NATIVE_SCALE
                    accumulator[:, ay : ay + out_h, ax : ax + out_w] += output * weights
                    weight_sum[ay : ay + out_h, ax : ax + out_w] += weights
                else:
                    single_output = output
                note_progress(
                    tile_index,
                    0.05 + 0.92 * (tile_index / max(1, total_tiles)),
                    f"图块 {tile_index}/{total_tiles} · 融合完成",
                )
                del tile_in, output
                if tile_index % 4 == 0:
                    gc.collect()

            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelled("超清放大已取消")
            if accumulate:
                assert accumulator is not None and weight_sum is not None
                merged = accumulator / np.maximum(weight_sum, 1e-6)
                sr = merged.transpose(1, 2, 0)
                del merged, accumulator, weight_sum
            else:
                assert single_output is not None
                sr = single_output.transpose(1, 2, 0)
            sr = np.nan_to_num(sr, nan=0.0, posinf=1.0, neginf=0.0)
            sr = np.clip(sr, 0.0, 1.0)
            native_result = Image.fromarray(np.rint(sr * 255.0).astype(np.uint8), "RGB")
            del sr
        finally:
            accumulator = None
            weight_sum = None
            single_output = None
            src = None  # type: ignore[assignment]
            gc.collect()

        uses_lanczos = False
        if scale != NATIVE_SCALE:
            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelled("超清放大已取消")
            resample_fraction = 0.975
            resample_eta = None
            if started is not None:
                elapsed_so_far = time.monotonic() - started
                if resample_fraction > 0.01:
                    resample_eta = elapsed_so_far / resample_fraction * (1.0 - resample_fraction)
            _emit(
                self.on_event,
                type="progress",
                stage="resample",
                fraction=resample_fraction,
                eta_seconds=resample_eta,
                message=f"原生 4× 已完成 · 正在缩放到 {scale}× 成品…",
            )
            result = native_result.resize(target_size, Image.Resampling.LANCZOS)
            del native_result
            uses_lanczos = True
        else:
            result = native_result

        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelled("超清放大已取消")
        elapsed = time.monotonic() - started
        metadata: Dict[str, Any] = {
            "scale": scale,
            "native_scale": NATIVE_SCALE,
            "width": target_size[0],
            "height": target_size[1],
            "native_width": width * NATIVE_SCALE,
            "native_height": height * NATIVE_SCALE,
            "input_width": width,
            "input_height": height,
            "tiles": total_tiles,
            "precision": self.precision,
            "provider": self.provider_label,
            "seed": int(seed),
            "elapsed_s": round(elapsed, 2),
            "pipeline_used": False,
            "cpu_threads": int(self.cpu_threads),
            "uses_lanczos_for_scale": uses_lanczos,
            "model": self.spec.name,
            "source": self.spec.repo_id,
            "tile_size": self.tile_size,
            "overlap": self.overlap,
        }
        _emit(
            self.on_event,
            type="progress",
            stage="export",
            fraction=0.995,
            message="正在生成最终图像…",
        )
        return result, metadata

    def close(self) -> None:
        self.session = None
        self.session_providers = []
        self._loaded = False
        self._weight_cache.clear()
        gc.collect()

    def __enter__(self) -> "SingleGraphUpscaleEngine":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def create_engine(
    model_dir: Path | str,
    precision: str = "int4",
    *,
    provider: str = "auto",
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    plan_cache: Optional[Path | str] = None,
    **kwargs: Any,
):
    """Create the right inference engine for the selected model family."""
    if precision not in MODELS:
        raise ValueError(f"未知模型版本: {precision}")
    if MODELS[precision].family == "kandinsky":
        from .kandinsky_engine import KandinskyEngine

        return KandinskyEngine(
            model_dir,
            precision,
            provider=provider,
            on_event=on_event,
            **kwargs,
        )
    if MODELS[precision].family == "vosr":
        return VOSR2Engine(
            model_dir,
            precision,
            provider=provider,
            on_event=on_event,
            plan_cache=plan_cache,
            **kwargs,
        )
    return SingleGraphUpscaleEngine(
        model_dir,
        precision,
        provider=provider,
        on_event=on_event,
        plan_cache=plan_cache,
        **kwargs,
    )
