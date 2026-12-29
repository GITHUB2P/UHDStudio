"""VOSR2 Studio - local, privacy-friendly image super-resolution."""

__version__ = "1.7.20"
APP_NAME = "超清工坊"
APP_SLUG = "VOSR2Studio"

# The app is designed for 100-megapixel and larger 4x outputs. Pillow's
# default decompression-bomb guard rejects those images before the previewer
# can show them, so lift the limit for this local, user-supplied files only.
try:
    from PIL import Image as _PILImage

    _PILImage.MAX_IMAGE_PIXELS = None
except Exception:  # pragma: no cover - Pillow is always bundled at runtime
    pass