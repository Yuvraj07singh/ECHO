"""Keep unattended training at full speed on Windows.

Windows runs processes without a visible window on its slow power-saving cores.  For a training
started in the background that made the clip loader, one busy process, over three times slower
(850 s an epoch instead of 240 s on an i7-13700HX) while the graphics card waited.
"""

from __future__ import annotations

import sys


def full_speed(_worker_id: int = 0) -> bool:
    """Turn power throttling off for this process.  Also a DataLoader ``worker_init_fn``:
    each worker is its own process.  Returns whether it worked (False off Windows)."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        me = k.GetCurrentProcess()
        off = PowerThrottling(1, 1, 0)  # control execution speed, and do not throttle it
        ok = k.SetProcessInformation(me, 4, ctypes.byref(off), ctypes.sizeof(off))
        return bool(ok and k.SetPriorityClass(me, 0x8000))  # ABOVE_NORMAL_PRIORITY_CLASS
    except (OSError, AttributeError):  # an older Windows: train at whatever speed it gives
        return False
