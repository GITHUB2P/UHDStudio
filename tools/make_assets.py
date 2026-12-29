"""Generate the application icon and logo without external design tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def _diagonal_gradient(size: int, c1: tuple[int, int, int], c2: tuple[int, int, int]) -> Image.Image:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = np.clip((x + y) / (2.0 * (size - 1)), 0, 1)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(3):
        arr[:, :, i] = np.rint(c1[i] * (1 - t) + c2[i] * t).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def make_logo() -> Image.Image:
    scale = 4
    size = 256 * scale
    gradient = _diagonal_gradient(size, (48, 226, 191), (101, 94, 248))
    mask = Image.new("L", (size, size), 0)
    draw_mask = ImageDraw.Draw(mask)
    margin = 16 * scale
    draw_mask.rounded_rectangle(
        (margin, margin, size - margin, size - margin),
        radius=58 * scale,
        fill=255,
    )
    icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    icon.paste(gradient, (0, 0), mask)

    # Soft inner glow at the top-left for a premium, dimensional surface.
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((-70 * scale, -110 * scale, 190 * scale, 150 * scale), fill=(255, 255, 255, 34))
    glow = glow.filter(ImageFilter.GaussianBlur(28 * scale))
    glow.putalpha(Image.composite(glow.getchannel("A"), Image.new("L", (size, size), 0), mask))
    icon = Image.alpha_composite(icon, glow)

    # White rising V + sparkle: "VOSR" and the idea of upscaling.
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    white = (255, 255, 255, 250)
    pts = [(72 * scale, 151 * scale), (119 * scale, 93 * scale), (154 * scale, 133 * scale), (182 * scale, 105 * scale)]
    for a, b in zip(pts[:-1], pts[1:]):
        d.line([a, b], fill=white, width=23 * scale)
        r = 11.5 * scale
        d.ellipse((a[0] - r, a[1] - r, a[0] + r, a[1] + r), fill=white)
    r = 11.5 * scale
    b = pts[-1]
    d.ellipse((b[0] - r, b[1] - r, b[0] + r, b[1] + r), fill=white)
    # Four-point sparkle, separate from the V.
    cx, cy, rr = 180 * scale, 76 * scale, 22 * scale
    d.polygon(
        [(cx, cy - rr), (cx + rr * 0.30, cy - rr * 0.30), (cx + rr, cy),
         (cx + rr * 0.30, cy + rr * 0.30), (cx, cy + rr),
         (cx - rr * 0.30, cy + rr * 0.30), (cx - rr, cy),
         (cx - rr * 0.30, cy - rr * 0.30)],
        fill=(255, 255, 255, 238),
    )
    icon = Image.alpha_composite(icon, layer)
    return icon.resize((256, 256), Image.Resampling.LANCZOS)


def main() -> None:
    logo = make_logo()
    logo.save(ASSETS / "logo.png")
    logo.save(ASSETS / "app.ico", format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("Wrote", ASSETS / "logo.png", "and", ASSETS / "app.ico")


if __name__ == "__main__":
    main()

