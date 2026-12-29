"""Pinned model registry for the real VOSR 2.0 ONNX build.

The files are published by moonbox-dev on Hugging Face:
https://huggingface.co/moonbox-dev/VOSR-ONNX

Every download URL is pinned to an immutable revision and every byte is
verified against the SHA-256 published in the repository's LFS metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


REPO_ID = "moonbox-dev/VOSR-ONNX"
REPO_REVISION = "46811283f2b767d9d634cdd3d8e465594712df61"
SOURCE_URL = f"https://huggingface.co/{REPO_ID}"
NATIVE_SCALE = 4
TILE_SIZE = 512
OVERLAP = 64
STRIDE = TILE_SIZE - OVERLAP


@dataclass(frozen=True)
class ModelFile:
    component: str
    label: str
    size: int
    sha256: str
    # Optional explicit path inside the source repository. VOSR files omit it
    # and keep the historical ``<model>/<component>/model.onnx`` layout; the
    # single-graph GAN models point at their file in the author repository.
    source_path: str = ""
    # Where the file lands inside ``<model_dir>/<key>/``. Empty keeps the
    # historical ``<component>/model.onnx`` layout.
    dest_path: str = ""
    # Optional per-file repository override. Models such as Kandinsky INT8
    # ConvRot combine the base ImageSR configs/VAE with a quantized transformer
    # published in a separate repository.
    repo_id: str = ""
    repo_revision: str = ""

    @property
    def repo_path(self) -> str:
        return self.source_path or f"{self.component}/model.onnx"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    badge: str
    tagline: str
    description: str
    files: Tuple[ModelFile, ...]
    vram_hint: str
    speed_hint: str
    quality_hint: str
    accent: str
    # "vosr" uses the four-graph VOSR pipeline; "classic" is a single ONNX
    # 4x super-resolution graph (Real-ESRGAN / 4x-UltraSharp V2).
    family: str = "vosr"
    repo_id: str = REPO_ID
    repo_revision: str = REPO_REVISION
    source_url: str = ""
    license_note: str = ""
    output_tag: str = ""
    # User-selectable output multipliers for this model. Every model produces
    # its native 4x output inside the engine; models that list smaller factors
    # (2x / 3x) finish with a high-quality Lanczos resize to the target size.
    scales: Tuple[int, ...] = (NATIVE_SCALE,)
    # True for models that need the optional PyTorch runtime (ai_runtime.py)
    # instead of ONNX Runtime.
    needs_runtime: bool = False

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def path_of(self, model_dir: Path | str, model_file: ModelFile) -> Path:
        """Absolute path of an installed model file."""
        root = Path(model_dir) / self.key
        if model_file.dest_path:
            return root / model_file.dest_path
        return root / model_file.component / "model.onnx"


def _file(component: str, label: str, size: int, sha256: str) -> ModelFile:
    return ModelFile(
        component=f"{component}",
        label=label,
        size=size,
        sha256=sha256,
    )


# Order is intentional: small files finish first and give the user visible
# progress. Sizes and hashes come from the HF tree API at the pinned commit.
_INT4_TRANSFORMER = _file(
    "transformer",
    "一步重建引擎",
    912_131_438,
    "6c732b4943d637e1cf1df5d8e2d038a68118bc03a3e3f543479556c49ff722e1",
)
_INT8_TRANSFORMER = _file(
    "transformer",
    "一步重建引擎",
    1_409_190_442,
    "e38ab963051515bdc39fb1a096d8eb3ee895355cdc1b658bbd7ce9fa3af8bd62",
)
_IMAGE_ENCODER = _file(
    "image_encoder",
    "图像特征编码器",
    460_494_444,
    "991f96af4a0dedf5da19d5a69a8c77f106138cacffdc82fadeef2397dd3c37cd",
)
_VAE_ENCODER = _file(
    "vae_encoder",
    "潜空间编码器",
    38_701_657,
    "c3efac4d5f173692c45002aa90d79f155898697db73cfcef1fb90a56d07ea161",
)
_VAE_DECODER = _file(
    "vae_decoder",
    "高清解码器",
    50_689_496,
    "3ca755f97a8d57ad5f793c757f0d3a65200067d98528f110d765b4b28ef989ba",
)


def _precise_files(transformer: ModelFile) -> Tuple[ModelFile, ...]:
    by_component: Dict[str, ModelFile] = {
        "vae_encoder": _VAE_ENCODER,
        "vae_decoder": _VAE_DECODER,
        "image_encoder": _IMAGE_ENCODER,
        "transformer": transformer,
    }
    return tuple(
        by_component[name]
        for name in ("vae_encoder", "vae_decoder", "image_encoder", "transformer")
    )


MODELS: Dict[str, ModelSpec] = {
    "int4": ModelSpec(
        key="int4",
        name="VOSR2 轻量版",
        badge="INT4",
        tagline="小显存 · 更快上手",
        description="一步生成式超分，4-bit 量化。体积更小，适合 6GB 显存或只想快速体验的你。",
        files=_precise_files(_INT4_TRANSFORMER),
        vram_hint="约 4.5 GB 显存",
        speed_hint="推理更快",
        quality_hint="细节自然，推荐入门",
        accent="#2DD4BF",
        scales=(4,),
    ),
    "int8": ModelSpec(
        key="int8",
        name="VOSR2 标准版",
        badge="INT8",
        tagline="高保真 · 画质优先",
        description="8-bit 量化权重，对原模型的还原度更高。适合 8GB 及以上显存，追求纹理与文字细节。",
        files=_precise_files(_INT8_TRANSFORMER),
        vram_hint="约 5.5 GB 显存",
        speed_hint="一步重建",
        quality_hint="更高保真，细节更稳",
        accent="#818CF8",
        scales=(4,),
    ),
    "realesrgan": ModelSpec(
        key="realesrgan",
        name="Real-ESRGAN",
        badge="GAN 2/4×",
        tagline="轻量通用 · 普通电脑可跑",
        description="RRDBNet 通用照片超分模型，擅长人像、风景与日常照片；体积仅约 64 MB，CPU 或 GPU 均可运行。支持 2× / 4× 两档输出（2× 由原生 4× 成品 Lanczos 缩放）。",
        files=(
            ModelFile(
                component="model",
                label="Real-ESRGAN x4plus 权重",
                size=67_051_650,
                sha256="4851ec156207d271f5328605d0582eeb851e656227da8aca093ced9e60789291",
                source_path="model.onnx",
            ),
        ),
        vram_hint="约 1–2 GB 显存（也可纯 CPU）",
        speed_hint="单图推理，轻量快速",
        quality_hint="自然细节，通用照片友好",
        accent="#F59E0B",
        family="classic",
        repo_id="skillsafe-ai/realesrgan-x4plus",
        repo_revision="107475e49b7d46412cc966481efccc3500955801",
        source_url="https://huggingface.co/skillsafe-ai/realesrgan-x4plus",
        license_note="BSD-3-Clause（原始 Real-ESRGAN x4plus 权重，作者 Xintao Wang）",
        output_tag="RealESRGAN",
        scales=(2, 4),
    ),
    "ultrasharp": ModelSpec(
        key="ultrasharp",
        name="4x-UltraSharp V2",
        badge="DAT2 2-4×",
        tagline="文字 / 截图锐利 · 高细节",
        description="DAT2 高质量超分模型，重点保留文字、界面截图与数字艺术边缘；体积约 49 MB，首次加载约需 20 秒。支持 2× / 3× / 4× 三档输出（2×、3× 由原生 4× 成品 Lanczos 缩放）。",
        files=(
            ModelFile(
                component="model",
                label="4x-UltraSharp V2 权重",
                size=51_800_517,
                sha256="6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5",
                source_path="4x-UltraSharpV2_fp32_op17.onnx",
            ),
        ),
        vram_hint="约 2 GB 显存，建议 GPU",
        speed_hint="单图推理，首次加载较慢",
        quality_hint="文字、截图与锐利边缘突出",
        accent="#F472B6",
        family="classic",
        repo_id="Kim2091/UltraSharpV2",
        repo_revision="2d1db39ff692c111da92112d49f833e4ad7035ae",
        source_url="https://huggingface.co/Kim2091/UltraSharpV2",
        license_note="CC BY-NC-SA 4.0（仅限非商业使用，作者 Kim2091）",
        output_tag="UltraSharpV2",
        scales=(2, 3, 4),
    ),
    "kandinsky": ModelSpec(
        key="kandinsky",
        name="Kandinsky ImageSR 2.0",
        badge="4B DiT 1-4×",
        tagline="扩散式重建 · 纹理与文字更强",
        description=(
            "Kandinsky Lab 的 4B DiT 超分模型，配 FLUX.1-schnell VAE，单步确定性重建；"
            "支持 1×（原尺寸增强）/ 2× / 4× 三档。权重约 7.5 GB，需要约 10 GB 显存，"
            "并在首次使用时安装 PyTorch AI 运行时（约 4.4 GB）。"
        ),
        files=(
            ModelFile(
                component="index",
                label="管线配置",
                size=477,
                sha256="30b0f0c5820935680b243b3b1e388cc57db06f2cfa2d41f091ebcb99b29bbab7",
                source_path="model_index.json",
                dest_path="model_index.json",
            ),
            ModelFile(
                component="transformer_config",
                label="DiT 结构配置",
                size=737,
                sha256="6ea93df1a9e2279ca858862bbe1b03b1c3fa4568c1c26961022005b0b550bf9f",
                source_path="transformer/config.json",
                dest_path="transformer/config.json",
            ),
            ModelFile(
                component="transformer",
                label="4B DiT 权重",
                size=7_929_931_224,
                sha256="ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af",
                source_path="transformer/diffusion_pytorch_model.safetensors",
                dest_path="transformer/diffusion_pytorch_model.safetensors",
            ),
            ModelFile(
                component="vae_config",
                label="VAE 配置",
                size=824,
                sha256="d37d708148a6d63f00080f2e9ab67904de8a52cb75b2601b1ca9dbd3674850a1",
                source_path="vae/config.json",
                dest_path="vae/config.json",
            ),
            ModelFile(
                component="vae",
                label="FLUX VAE 权重",
                size=167_666_902,
                sha256="f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
                source_path="vae/diffusion_pytorch_model.safetensors",
                dest_path="vae/diffusion_pytorch_model.safetensors",
            ),
        ),
        vram_hint="约 10 GB 显存（BF16）",
        speed_hint="单步推理，1024² 数秒",
        quality_hint="纹理、文字重建强，观感更锐",
        accent="#22D3EE",
        family="kandinsky",
        repo_id="kandinskylab/Kandinsky-ImageSR-2.0",
        repo_revision="8282a763d733ca85c05ec239f0b8056b8248c0bd",
        source_url="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0",
        license_note="MIT（DiT 与管线）；VAE 来自 FLUX.1-schnell，Apache-2.0",
        output_tag="KandinskySR2",
        scales=(1, 2, 4),
        needs_runtime=True,
    ),
    "kandinsky_int8": ModelSpec(
        key="kandinsky_int8",
        name="Kandinsky INT8",
        badge="4B INT8 1-4×",
        tagline="4B ConvRot · 体积减半更省显存",
        description=(
            "Kandinsky Lab 官方 Kandinsky ImageSR 2.0 INT8 ConvRot 量化模型，"
            "保留 4B DiT 结构与 FLUX.1-schnell VAE，权重约 3.7 GiB，支持 1×（原尺寸增强）/ 2× / 4× 三档。"
            "复用 4B 原版的基础配置与 VAE，与 4B 版共用同一个 PyTorch AI 运行时，"
            "首次使用 INT8 权重时自动补装 comfy-kitchen 量化组件。"
        ),
        files=(
            ModelFile(
                component="index",
                label="管线配置",
                size=477,
                sha256="30b0f0c5820935680b243b3b1e388cc57db06f2cfa2d41f091ebcb99b29bbab7",
                source_path="model_index.json",
                dest_path="model_index.json",
            ),
            ModelFile(
                component="transformer_config",
                label="DiT 结构配置",
                size=737,
                sha256="6ea93df1a9e2279ca858862bbe1b03b1c3fa4568c1c26961022005b0b550bf9f",
                source_path="transformer/config.json",
                dest_path="transformer/config.json",
            ),
            ModelFile(
                component="transformer",
                label="4B INT8 ConvRot 权重",
                size=4_002_479_920,
                sha256="0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084",
                source_path="Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
                dest_path="transformer/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
                repo_id="kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
                repo_revision="5e70a96166b13154cad9f773d1fc3d66a27f3946",
            ),
            ModelFile(
                component="vae_config",
                label="VAE 配置",
                size=824,
                sha256="d37d708148a6d63f00080f2e9ab67904de8a52cb75b2601b1ca9dbd3674850a1",
                source_path="vae/config.json",
                dest_path="vae/config.json",
            ),
            ModelFile(
                component="vae",
                label="FLUX VAE 权重",
                size=167_666_902,
                sha256="f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
                source_path="vae/diffusion_pytorch_model.safetensors",
                dest_path="vae/diffusion_pytorch_model.safetensors",
            ),
        ),
        vram_hint="约 8–9 GB 显存（INT8 ConvRot）",
        speed_hint="4B 精度接近原版，体积仅约 3.7 GiB",
        quality_hint="接近 4B BF16 原版的纹理与文字重建",
        accent="#14B8A6",
        family="kandinsky",
        repo_id="kandinskylab/Kandinsky-ImageSR-2.0",
        repo_revision="8282a763d733ca85c05ec239f0b8056b8248c0bd",
        source_url="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
        license_note="MIT（DiT 与管线）；VAE 来自 FLUX.1-schnell，Apache-2.0",
        output_tag="KandinskyINT8",
        scales=(1, 2, 4),
        needs_runtime=True,
    ),
}

# Former model slots kept for opening historical records/config files.  The
# Flash 2B slot was replaced by the official 4B INT8 ConvRot model in 1.7.17.
LEGACY_MODEL_KEYS: Dict[str, str] = {"kandinsky_flash": "kandinsky_int8"}
LEGACY_MODEL_NAMES: Dict[str, str] = {
    "kandinsky_flash": "Kandinsky 轻量版",
    "KandinskyLite": "Kandinsky 轻量版",
}


def canonical_model_key(value: str) -> str:
    return LEGACY_MODEL_KEYS.get(str(value), str(value))


MODEL_ORDER: Tuple[str, ...] = (
    "int4",
    "int8",
    "realesrgan",
    "ultrasharp",
    "kandinsky",
    "kandinsky_int8",
)
VOSR_MODEL_ORDER: Tuple[str, ...] = ("int4", "int8")
CLASSIC_MODEL_ORDER: Tuple[str, ...] = ("realesrgan", "ultrasharp")
AI_MODEL_ORDER: Tuple[str, ...] = ("kandinsky", "kandinsky_int8")


@dataclass(frozen=True)
class Mirror:
    key: str
    label: str
    base_url: str
    note: str
    revision: str = ""


MIRRORS: Tuple[Mirror, ...] = (
    Mirror(
        "auto",
        "智能加速",
        "",
        "同时测速全部线路，自动选择最快可用的一条",
    ),
    Mirror(
        "hf-mirror.net",
        "国内加速 · 线路 A",
        "https://hf-mirror.net",
        "国内可达的高速镜像，自动回退",
    ),
    Mirror(
        "hf-mirror.com",
        "国内加速 · 线路 B",
        "https://hf-mirror.com",
        "备用国内镜像，自动回退",
    ),
    Mirror(
        "huggingface.co",
        "Hugging Face 官方源",
        "https://huggingface.co",
        "海外网络或已配置代理时使用",
    ),
)
MIRROR_BY_KEY: Dict[str, Mirror] = {m.key: m for m in MIRRORS}
DOWNLOAD_MIRRORS: Tuple[Mirror, ...] = tuple(m for m in MIRRORS if m.key != "auto")

# ModelScope hosts the Kandinsky weights and is usually the fastest route in
# mainland China. Its resolve API takes a branch name instead of a commit SHA.
MODELSCOPE_MIRROR = Mirror(
    "modelscope",
    "国内加速 · ModelScope",
    "https://modelscope.cn/models",
    "阿里云 ModelScope 镜像，Kandinsky 权重国内最快线路",
    revision="master",
)


def available_mirrors(spec: ModelSpec) -> Tuple[Mirror, ...]:
    """Mirrors that actually host this model."""
    if spec.family == "kandinsky":
        return (MODELSCOPE_MIRROR,) + tuple(DOWNLOAD_MIRRORS)
    return tuple(DOWNLOAD_MIRRORS)


def resolve_url(
    mirror: Mirror,
    repo_path: str,
    repo_id: str = REPO_ID,
    repo_revision: str = REPO_REVISION,
) -> str:
    revision = mirror.revision or repo_revision
    return f"{mirror.base_url}/{repo_id}/resolve/{revision}/{repo_path}"


def repo_download_path(spec: ModelSpec, model_file: ModelFile) -> str:
    """Repository-relative path of a model file for the fixed-revision URL."""
    if spec.family == "vosr":
        return f"{spec.key}/{model_file.repo_path}"
    if spec.family == "kandinsky":
        return model_file.source_path or model_file.repo_path
    return model_file.repo_path


def output_tag_for(precision: str) -> str:
    spec = MODELS.get(precision)
    if spec is not None and spec.output_tag:
        return spec.output_tag
    return "VOSR2"


def scales_for(precision: str) -> Tuple[int, ...]:
    """Selectable output multipliers for a model, ordered small to large."""
    spec = MODELS.get(precision)
    if spec is not None and spec.scales:
        return tuple(int(s) for s in spec.scales)
    return (NATIVE_SCALE,)


def default_scale_for(precision: str) -> int:
    scales = scales_for(precision)
    return NATIVE_SCALE if NATIVE_SCALE in scales else scales[0]


def supports_scale(precision: str, scale: Any) -> bool:
    try:
        value = int(scale)
    except (TypeError, ValueError):
        return False
    return value in scales_for(precision)


def normalise_scale(precision: str, scale: Any) -> int:
    """Return ``scale`` if the model supports it, otherwise its default."""
    try:
        value = int(scale)
    except (TypeError, ValueError):
        return default_scale_for(precision)
    if value in scales_for(precision):
        return value
    return default_scale_for(precision)


def scale_label(precision: str) -> str:
    return " / ".join(f"{s}×" for s in scales_for(precision))


def human_bytes(value: float) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(value)
    for unit in units:
        if abs(size) < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def human_speed(value_bps: float) -> str:
    if not value_bps or value_bps <= 0:
        return "0 KB/s"
    return f"{human_bytes(value_bps)}/s"


def human_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds or seconds == float("inf"):
        return "--:--"
    seconds = int(round(seconds))
    try:
        from .i18n import get_language

        english = get_language() == "en"
    except Exception:
        english = False
    if english:
        if seconds < 60:
            return f"{seconds}s"
        if seconds < 3600:
            return f"{seconds // 60}m {seconds % 60:02d}s"
        return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"
    if seconds < 60:
        return f"{seconds} 秒"
    if seconds < 3600:
        return f"{seconds // 60} 分 {seconds % 60:02d} 秒"
    return f"{seconds // 3600} 小时 {(seconds % 3600) // 60:02d} 分"


def files_for(precision: str) -> Tuple[ModelFile, ...]:
    return MODELS[precision].files


def iter_models() -> Iterable[ModelSpec]:
    for key in MODEL_ORDER:
        yield MODELS[key]

