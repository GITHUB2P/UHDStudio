"""Optional CUDA runtime component bundled next to the application.

The component is a self-contained extract of ``onnxruntime-gpu`` plus the
NVIDIA CUDA 12 / cuDNN 9 runtime DLLs. It lives in ``<install dir>/cuda_runtime``
and is completely optional: when it is absent the app keeps using the bundled
``onnxruntime-directml`` exactly as before.

Activation uses a meta-path finder so ``import onnxruntime`` resolves to the
CUDA build inside the component while the frozen application still ships the
DirectML build for users without an NVIDIA GPU.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

MANIFEST_NAME = "manifest.json"

# Key files that must exist for a complete, usable CUDA runtime. Checking a
# handful of cheap markers avoids hashing 1+ GB on every launch while still
# rejecting half-extracted installs and old incompatible layouts.
_REQUIRED_FILES = (
    "onnxruntime/__init__.py",
    "onnxruntime/capi/onnxruntime_providers_cuda.dll",
    "onnxruntime/capi/onnxruntime_pybind11_state.pyd",
    "nvidia/cublas/bin/cublas64_12.dll",
    "nvidia/cublas/bin/cublasLt64_12.dll",
    "nvidia/cudnn/bin/cudnn64_9.dll",
    "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll",
    "nvidia/cuda_runtime/bin/cudart64_12.dll",
    "nvidia/cufft/bin/cufft64_11.dll",
    "nvidia/curand/bin/curand64_10.dll",
)
_REQUIRED_GLOBS = (
    "nvidia/nvjitlink/bin/nvJitLink_120_*.dll",
    "nvidia/cudnn/bin/cudnn_*64_9.dll",
)

_ACTIVE_DIR: Optional[Path] = None
_ACTIVE_FINDER: Optional["_CudaRuntimeFinder"] = None
_DLL_HANDLES: List[Any] = []
_PATH_ADDED: List[str] = []


class _CudaRuntimeFinder(importlib.abc.MetaPathFinder):
    """Resolve the top-level ``onnxruntime`` package from the component."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._searching = False

    def find_spec(self, fullname: str, path=None, target=None):  # noqa: ANN001
        if fullname == "onnxruntime":
            package_dir = self.root / "onnxruntime"
            search_dir = self.root
        elif fullname.startswith("onnxruntime."):
            # Submodules (including the native extensions in capi/) must also
            # resolve from the component directory. Otherwise PyInstaller's
            # FrozenImporter would hand out the bundled DirectML build and
            # mix two onnxruntime versions inside one process.
            package_dir = self.root.joinpath(*fullname.split(".")[:-1])
            search_dir = package_dir
        else:
            return None
        if not package_dir.is_dir():
            return None
        if self._searching:
            return None
        self._searching = True
        try:
            return importlib.machinery.PathFinder.find_spec(
                fullname, [str(search_dir)]
            )
        finally:
            self._searching = False


def default_runtime_dir() -> Path:
    """Return the CUDA component directory for the running application."""
    override = os.environ.get("UHDSTUDIO_CUDA_RUNTIME", "").strip()
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "cuda_runtime"
    # Development checkout: <repo>/cuda_runtime
    return Path(__file__).resolve().parents[2] / "cuda_runtime"


def has_nvidia_driver() -> bool:
    """Best-effort check for an installed NVIDIA display driver on Windows."""
    if os.name != "nt":
        return False
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    if (system_root / "System32" / "nvcuda.dll").is_file():
        return True
    for folder in ("System32", "Sysnative"):
        if (system_root / folder / "nvidia-smi.exe").is_file():
            return True
    return False


def runtime_missing_files(runtime_dir: Optional[Path | str] = None) -> List[str]:
    root = Path(runtime_dir) if runtime_dir else default_runtime_dir()
    missing: List[str] = []
    for relative in _REQUIRED_FILES:
        target = root / relative
        try:
            if not target.is_file() or target.stat().st_size <= 0:
                missing.append(relative)
        except OSError:
            missing.append(relative)
    for pattern in _REQUIRED_GLOBS:
        try:
            if not any(p.stat().st_size > 0 for p in root.glob(pattern) if p.is_file()):
                missing.append(pattern)
        except OSError:
            missing.append(pattern)
    return missing


def is_cuda_runtime_installed(runtime_dir: Optional[Path | str] = None) -> bool:
    return not runtime_missing_files(runtime_dir)


def read_manifest(runtime_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    root = Path(runtime_dir) if runtime_dir else default_runtime_dir()
    try:
        import json

        data = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def cuda_ready(runtime_dir: Optional[Path | str] = None) -> bool:
    """True when the component is present *and* an NVIDIA driver is installed."""
    return is_cuda_runtime_installed(runtime_dir) and has_nvidia_driver()


def _register_dll_dirs(root: Path) -> None:
    directories: List[Path] = [root / "onnxruntime" / "capi", root / "onnxruntime"]
    nvidia_root = root / "nvidia"
    if nvidia_root.is_dir():
        try:
            for package in sorted(nvidia_root.iterdir()):
                bin_dir = package / "bin"
                if bin_dir.is_dir():
                    directories.append(bin_dir)
                    nested = bin_dir / "x64"
                    if nested.is_dir():
                        directories.append(nested)
        except OSError:
            pass
    for directory in directories:
        if not directory.is_dir():
            continue
        text = str(directory)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(text))
            except OSError:
                pass
        current_path = os.environ.get("PATH", "")
        if text not in current_path.split(os.pathsep):
            os.environ["PATH"] = text + os.pathsep + current_path
            _PATH_ADDED.append(text)


def activate_cuda_runtime(
    runtime_dir: Optional[Path | str] = None,
    *,
    require_nvidia: bool = True,
) -> bool:
    """Make ``import onnxruntime`` resolve to the CUDA component.

    Returns True only if the component is installed, usable, and activated.
    Never raises; an invalid or partially copied component simply causes the
    caller to keep using the bundled runtime.
    """
    global _ACTIVE_DIR, _ACTIVE_FINDER
    root = Path(runtime_dir) if runtime_dir else default_runtime_dir()
    try:
        root = root.resolve()
    except OSError:
        pass
    if _ACTIVE_DIR == root and (root / "onnxruntime").is_dir():
        return True
    if require_nvidia and not has_nvidia_driver():
        return False
    if not is_cuda_runtime_installed(root):
        return False
    # If onnxruntime was already imported from elsewhere in this process we
    # cannot safely swap the native module underneath it.
    existing = sys.modules.get("onnxruntime")
    if existing is not None:
        existing_file = getattr(existing, "__file__", "") or ""
        try:
            if root in Path(existing_file).resolve().parents:
                _register_dll_dirs(root)
                _ACTIVE_DIR = root
                return True
        except OSError:
            pass
        return False

    _register_dll_dirs(root)
    finder = _CudaRuntimeFinder(root)
    # Drop a previous finder if we are switching component directories.
    if _ACTIVE_FINDER is not None:
        try:
            if _ACTIVE_FINDER in sys.meta_path:
                sys.meta_path.remove(_ACTIVE_FINDER)
        except ValueError:
            pass
    sys.meta_path.insert(0, finder)
    importlib.invalidate_caches()
    _ACTIVE_FINDER = finder
    _ACTIVE_DIR = root
    return True


def deactivate_cuda_runtime() -> None:
    """Undo activation (used by tests and runtime maintenance)."""
    global _ACTIVE_DIR, _ACTIVE_FINDER
    if _ACTIVE_FINDER is not None:
        try:
            if _ACTIVE_FINDER in sys.meta_path:
                sys.meta_path.remove(_ACTIVE_FINDER)
        except ValueError:
            pass
    _ACTIVE_FINDER = None
    _ACTIVE_DIR = None
    for module_name in list(sys.modules):
        if module_name == "onnxruntime" or module_name.startswith("onnxruntime."):
            sys.modules.pop(module_name, None)
    if _PATH_ADDED:
        parts = os.environ.get("PATH", "").split(os.pathsep)
        for entry in _PATH_ADDED:
            while entry in parts:
                parts.remove(entry)
        os.environ["PATH"] = os.pathsep.join(parts)
        _PATH_ADDED.clear()
    for handle in _DLL_HANDLES:
        try:
            handle.close()
        except Exception:
            pass
    _DLL_HANDLES.clear()
    importlib.invalidate_caches()