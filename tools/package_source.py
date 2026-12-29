"""Create the release source archive next to the installer.

Usage: python tools/package_source.py
Output: release/VOSR2Studio-<version>-Source.zip
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {
    "dist",
    "release",
    "build",
    "__pycache__",
    ".git",
    ".venv",
    ".venv-gpu",
    ".pytest_cache",
    ".mypy_cache",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".spec"}
ARCHIVE_PREFIX = "VOSR2-Studio"


def app_version() -> str:
    text = (ROOT / "src" / "vosr2_studio" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not match:
        raise SystemExit("Unable to determine __version__")
    return match.group(1)


def should_include(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in rel.parts[:-1]):
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if path.name.endswith(".json.tmp"):
        return False
    return path.is_file()


def main() -> None:
    version = app_version()
    release_dir = ROOT / "release"
    release_dir.mkdir(parents=True, exist_ok=True)
    target = release_dir / f"VOSR2Studio-{version}-Source.zip"
    if target.exists():
        target.unlink()
    files = sorted(p for p in ROOT.rglob("*") if should_include(p))
    tmp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            arcname = f"{ARCHIVE_PREFIX}/{path.relative_to(ROOT).as_posix()}"
            archive.write(path, arcname)
    tmp.replace(target)
    print(f"Packaged {len(files)} files: {target}")


if __name__ == "__main__":
    main()