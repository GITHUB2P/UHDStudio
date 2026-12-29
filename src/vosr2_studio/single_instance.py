"""Single-instance guard and window activation for the desktop app."""

from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes
from typing import Optional

MUTEX_NAME = r"Local\VOSR2Studio.SingleInstance"
ERROR_ALREADY_EXISTS = 183

SW_SHOW = 5
SW_RESTORE = 9
SW_SHOWMINIMIZED = 2

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)

_kernel32.CreateMutexW.restype = wintypes.HANDLE
_kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

_user32.FindWindowW.restype = wintypes.HWND
_user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
_user32.IsIconic.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.ShowWindow.restype = wintypes.BOOL
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.BringWindowToTop.restype = wintypes.BOOL
_user32.BringWindowToTop.argtypes = [wintypes.HWND]
_user32.FlashWindow.restype = wintypes.BOOL
_user32.FlashWindow.argtypes = [wintypes.HWND, wintypes.BOOL]

_mutex_handle: Optional[int] = None


def acquire_single_instance() -> bool:
    """Return True when this process owns the per-session app mutex.

    The handle is intentionally kept alive for the entire process; Windows
    releases it automatically if the app crashes.
    """
    global _mutex_handle
    if os.name != "nt":
        return True
    handle = _kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        # A broken mutex must not stop the app from starting.
        return True
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        _kernel32.CloseHandle(handle)
        return False
    _mutex_handle = handle
    return True


def release_single_instance() -> None:
    global _mutex_handle
    if _mutex_handle:
        try:
            _kernel32.CloseHandle(_mutex_handle)
        except Exception:
            pass
        _mutex_handle = None


def activate_existing_window(title: str, timeout: float = 8.0) -> bool:
    """Restore and focus the already-running window, if one exists."""
    if os.name != "nt":
        return False
    deadline = time.monotonic() + max(0.5, timeout)
    while time.monotonic() < deadline:
        hwnd = _user32.FindWindowW(None, title)
        if hwnd:
            if _user32.IsIconic(hwnd):
                _user32.ShowWindow(hwnd, SW_RESTORE)
            else:
                _user32.ShowWindow(hwnd, SW_SHOW)
            _user32.BringWindowToTop(hwnd)
            if not _user32.SetForegroundWindow(hwnd):
                # A process started by the user usually has foreground rights,
                # but Explorer can still refuse; flash the taskbar button so
                # the click has visible feedback.
                _user32.FlashWindow(hwnd, True)
            return True
        time.sleep(0.15)
    return False