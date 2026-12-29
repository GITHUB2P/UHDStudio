"""CUDA component install must tolerate a locked runtime directory (1.7.5)."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tempfile
import unittest
from ctypes import wintypes
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uhd_studio import cuda_downloader  # noqa: E402

GENERIC_READ = 0x80000000
OPEN_EXISTING = 3
FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
FILE_SHARE_READ = 0x00000001

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]


def _lock_directory(path: Path):
    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_READ,
        FILE_SHARE_READ,
        None,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS,
        None,
    )
    if handle == wintypes.HANDLE(-1).value:
        raise OSError(ctypes.get_last_error(), "CreateFileW failed")
    return handle


@unittest.skipUnless(os.name == "nt", "Windows directory handles")
class CudaInstallFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="uhdstudio_cuda_install_"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.runtime = self.root / "cuda_runtime"
        self.staging = self.root / ".cuda_download" / "staging"

    def _seed_runtime(self, marker: bytes) -> None:
        (self.runtime / "onnxruntime" / "capi").mkdir(parents=True)
        (self.runtime / "onnxruntime" / "capi" / "onnxruntime.dll").write_bytes(marker)
        (self.runtime / "stale.txt").write_text("stale", encoding="utf-8")

    def _seed_staging(self) -> None:
        (self.staging / "onnxruntime" / "capi").mkdir(parents=True)
        (self.staging / "onnxruntime" / "capi" / "onnxruntime.dll").write_bytes(b"new")
        (self.staging / "nvidia" / "cudart" / "bin").mkdir(parents=True)
        (self.staging / "nvidia" / "cudart" / "bin" / "cudart64_12.dll").write_bytes(b"cuda")

    def _installer(self) -> cuda_downloader.CudaRuntimeDownloader:
        installer = cuda_downloader.CudaRuntimeDownloader(self.root)
        installer.staging_dir = self.staging
        return installer

    def test_merges_when_runtime_directory_is_locked(self) -> None:
        self._seed_runtime(b"old")
        self._seed_staging()
        handle = _lock_directory(self.runtime / "onnxruntime")
        try:
            with mock.patch.object(cuda_downloader, "is_cuda_runtime_installed", return_value=True):
                self._installer()._install_staging()
        finally:
            kernel32.CloseHandle(handle)

        self.assertEqual(
            (self.runtime / "onnxruntime" / "capi" / "onnxruntime.dll").read_bytes(),
            b"new",
        )
        self.assertTrue((self.runtime / "nvidia" / "cudart" / "bin" / "cudart64_12.dll").is_file())
        self.assertFalse(self.staging.exists())
        self.assertFalse((self.root / ".cuda_download" / "runtime_old").exists())

    def test_atomic_replace_when_directory_is_free(self) -> None:
        self._seed_runtime(b"old")
        self._seed_staging()
        with mock.patch.object(cuda_downloader, "is_cuda_runtime_installed", return_value=True):
            self._installer()._install_staging()

        self.assertEqual(
            (self.runtime / "onnxruntime" / "capi" / "onnxruntime.dll").read_bytes(),
            b"new",
        )
        self.assertFalse((self.runtime / "stale.txt").exists())
        self.assertFalse(self.staging.exists())


if __name__ == "__main__":
    unittest.main()