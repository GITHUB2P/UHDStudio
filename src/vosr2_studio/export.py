"""Output format helpers shared by the GUI worker and the CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

OUTPUT_FORMATS = ("png", "jpg")


def normalize_output_format(value: Any) -> str:
    text = str(value or "png").strip().lower()
    if text in ("jpeg", "jpe", "jfif"):
        text = "jpg"
    return text if text in OUTPUT_FORMATS else "png"


def output_extension(value: Any) -> str:
    return ".jpg" if normalize_output_format(value) == "jpg" else ".png"


def format_label(value: Any) -> str:
    return "JPG" if normalize_output_format(value) == "jpg" else "PNG"


def save_output_image(
    image: Image.Image, path: Path | str, output_format: Any = "png"
) -> None:
    """Save the finished image in the selected format without changing pixels.

    PNG uses a fast compression level (4) because level 6+ only saves a few
    percent of disk space while noticeably slowing down 100MP exports. JPEG
    uses 4:4:4 chroma and quality 95 so fine generated texture survives; any
    transparency is composited onto white first.
    """
    path = Path(path)
    fmt = normalize_output_format(output_format)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jpg":
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            target = canvas
        else:
            target = image.convert("RGB") if image.mode != "RGB" else image
        target.save(
            path,
            format="JPEG",
            quality=95,
            subsampling=0,
            optimize=True,
        )
    else:
        target = image if image.mode in ("RGB", "RGBA", "L") else image.convert("RGB")
        target.save(path, format="PNG", compress_level=4)