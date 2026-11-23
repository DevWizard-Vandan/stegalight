"""Process-local scheduling preference for long Windows CUDA CLI jobs."""

import sys


def prefer_compute_performance() -> bool:
    """Disable execution-speed power throttling for this process only.

    No machine-wide setting changes. Other platforms retain their defaults.
    API: https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes
    class PowerState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = PowerState(1, 1, 0)
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
