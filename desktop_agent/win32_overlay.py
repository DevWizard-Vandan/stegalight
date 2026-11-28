"""Layered, mouse-transparent windows owned by the caller's Win32 message thread."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from functools import lru_cache
import logging
import sys
import time

import numpy as np

LOG = logging.getLogger(__name__)
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WINDOW_STYLES = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
WS_POPUP = 0x80000000
HWND_TOPMOST = -1
TOPMOST_FLAGS = 0x0010 | 0x0002 | 0x0001  # SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE
SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
ULW_ALPHA = 2
PM_REMOVE = 1
MONITORINFOF_PRIMARY = 1
HGDI_ERROR = ct.c_void_p(-1).value
TRANSIENT_DESKTOP_ERRORS = frozenset({0, 5, 87, 1400})
LUMINANCE_GRID = (32, 18)
SRCCOPY = 0x00CC0020
HALFTONE = 4
DESKTOP_READOBJECTS = 0x0001
UOI_NAME = 2


class DesktopUnavailableError(OSError):
    """Raised when the Windows desktop surface is temporarily inaccessible (lock/UAC/sleep)."""


class MonitorInfo(ct.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]


class BitmapInfo(ct.Structure):
    # The four BI_RGB channels are stored in byte order; no color table is used.
    _fields_ = [("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG), ("planes", wt.WORD),
                ("bit_count", wt.WORD), ("compression", wt.DWORD), ("image_size", wt.DWORD),
                ("x_pixels_per_meter", wt.LONG), ("y_pixels_per_meter", wt.LONG),
                ("colors_used", wt.DWORD), ("colors_important", wt.DWORD), ("colors", wt.DWORD)]


class BlendFunction(ct.Structure):
    _fields_ = [("BlendOp", wt.BYTE), ("BlendFlags", wt.BYTE),
                ("SourceConstantAlpha", wt.BYTE), ("AlphaFormat", wt.BYTE)]


class Win32:
    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("The layered desktop overlay requires Windows")
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.gdi = ct.WinDLL("gdi32", use_last_error=True)
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.monitor_callback = ct.WINFUNCTYPE(wt.BOOL, wt.HANDLE, wt.HDC, ct.POINTER(wt.RECT), wt.LPARAM)
        self._bind(self.user, "EnumDisplayMonitors", wt.BOOL, wt.HDC, ct.POINTER(wt.RECT),
                   self.monitor_callback, wt.LPARAM)
        self._bind(self.user, "GetMonitorInfoW", wt.BOOL, wt.HANDLE, ct.POINTER(MonitorInfo))
        self._bind(self.user, "CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                   ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, ct.c_void_p)
        self._bind(self.user, "DestroyWindow", wt.BOOL, wt.HWND)
        self._bind(self.user, "ShowWindow", wt.BOOL, wt.HWND, ct.c_int)
        self._bind(self.user, "SetWindowPos", wt.BOOL, wt.HWND, wt.HWND,
                   ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT)
        self._bind(self.user, "UpdateLayeredWindow", wt.BOOL, wt.HWND, wt.HDC, ct.POINTER(wt.POINT),
                   ct.POINTER(wt.SIZE), wt.HDC, ct.POINTER(wt.POINT), wt.DWORD, ct.POINTER(BlendFunction), wt.DWORD)
        self._bind(self.user, "PeekMessageW", wt.BOOL, ct.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT)
        self._bind(self.user, "TranslateMessage", wt.BOOL, ct.POINTER(wt.MSG))
        self._bind(self.user, "DispatchMessageW", ct.c_ssize_t, ct.POINTER(wt.MSG))
        self._bind(self.user, "IsWindow", wt.BOOL, wt.HWND)
        self._bind(self.user, "IsWindowVisible", wt.BOOL, wt.HWND)
        self._bind(self.user, "GetWindowLongW", wt.LONG, wt.HWND, ct.c_int)
        self._bind(self.user, "GetWindowRect", wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
        self._bind(self.user, "GetForegroundWindow", wt.HWND)
        self._bind(self.user, "WindowFromPoint", wt.HWND, wt.POINT)
        self._bind(self.user, "GetGuiResources", wt.DWORD, wt.HANDLE, wt.DWORD)
        self._bind(self.user, "SetProcessDPIAware", wt.BOOL)
        self._bind(self.user, "GetDC", wt.HDC, wt.HWND)
        self._bind(self.user, "ReleaseDC", ct.c_int, wt.HWND, wt.HDC)
        self._bind(self.user, "OpenInputDesktop", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
        self._bind(self.user, "GetThreadDesktop", wt.HANDLE, wt.DWORD)
        self._bind(self.user, "CloseDesktop", wt.BOOL, wt.HANDLE)
        self._bind(self.user, "GetUserObjectInformationW", wt.BOOL, wt.HANDLE, ct.c_int, ct.c_void_p,
                   wt.DWORD, ct.POINTER(wt.DWORD))
        self._bind(self.gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)
        self._bind(self.gdi, "CreateDIBSection", wt.HBITMAP, wt.HDC, ct.POINTER(BitmapInfo), wt.UINT,
                   ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD)
        self._bind(self.gdi, "SelectObject", wt.HANDLE, wt.HDC, wt.HANDLE)
        self._bind(self.gdi, "DeleteObject", wt.BOOL, wt.HANDLE)
        self._bind(self.gdi, "DeleteDC", wt.BOOL, wt.HDC)
        self._bind(self.gdi, "SetStretchBltMode", ct.c_int, wt.HDC, ct.c_int)
        self._bind(self.gdi, "SetBrushOrgEx", wt.BOOL, wt.HDC, ct.c_int, ct.c_int, ct.POINTER(wt.POINT))
        self._bind(self.gdi, "StretchBlt", wt.BOOL, wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                   wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.DWORD)
        self._bind(self.gdi, "GdiFlush", wt.BOOL)
        self._bind(self.kernel, "GetCurrentProcess", wt.HANDLE)
        self._bind(self.kernel, "GetCurrentThreadId", wt.DWORD)
        self._bind(self.kernel, "GetModuleHandleW", wt.HMODULE, wt.LPCWSTR)

    @staticmethod
    def _bind(dll, name, result, *args):
        function = getattr(dll, name)
        function.restype = result
        function.argtypes = args
        return function


@lru_cache(maxsize=1)
def win32() -> Win32:
    return Win32()


def enable_dpi_awareness() -> None:
    api = win32()
    if hasattr(api.user, "SetProcessDpiAwarenessContext"):
        setter = api._bind(api.user, "SetProcessDpiAwarenessContext", wt.BOOL, wt.HANDLE)
        if setter(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return
        if ct.get_last_error() == 5 and hasattr(api.user, "SetThreadDpiAwarenessContext"):
            thread_setter = api._bind(api.user, "SetThreadDpiAwarenessContext", wt.HANDLE, wt.HANDLE)
            if thread_setter(-4):
                return
    try:
        shcore = ct.WinDLL("shcore", use_last_error=True)
        if api._bind(shcore, "SetProcessDpiAwareness", wt.LONG, ct.c_int)(2) == 0:
            return
    except (OSError, AttributeError):
        pass
    api.user.SetProcessDPIAware()


@dataclass(frozen=True)
class Monitor:
    handle: int
    left: int
    top: int
    width: int
    height: int
    primary: bool


def _on_input_desktop(api: Win32) -> bool:
    user = api.user
    active = user.OpenInputDesktop(0, False, DESKTOP_READOBJECTS)
    if not active:
        return False
    try:
        current = user.GetThreadDesktop(api.kernel.GetCurrentThreadId())
        if not current:
            return False
        names = [ct.create_unicode_buffer(256), ct.create_unicode_buffer(256)]
        if not all(user.GetUserObjectInformationW(handle, UOI_NAME, name, ct.sizeof(name), None)
                   for handle, name in zip((active, current), names)):
            return False
        return bool(names[0].value) and names[0].value.casefold() == names[1].value.casefold()
    finally:
        user.CloseDesktop(active)


def sample_screen_luminance_grid(monitor_rect: Monitor, grid: tuple[int, int] = LUMINANCE_GRID) -> np.ndarray | None:
    """Downsample the interactive desktop directly into a tiny in-memory luminance grid."""
    width, height = grid
    if not (1 <= width <= LUMINANCE_GRID[0] and 1 <= height <= LUMINANCE_GRID[1]):
        raise ValueError("The luminance grid must fit within 32 by 18 cells")
    api = win32()
    if not _on_input_desktop(api):
        return None
    screen = api.user.GetDC(None)
    if not screen:
        return None
    dc = bitmap = previous = None
    bits = ct.c_void_p()
    try:
        dc = api.gdi.CreateCompatibleDC(screen)
        if not dc:
            return None
        info = BitmapInfo(size=BitmapInfo.colors.offset, width=width, height=-height, planes=1, bit_count=32)
        bitmap = api.gdi.CreateDIBSection(dc, ct.byref(info), 0, ct.byref(bits), None, 0)
        if not bitmap or not bits:
            return None
        previous = api.gdi.SelectObject(dc, bitmap)
        if not previous or previous == HGDI_ERROR:
            return None
        monitor = monitor_rect
        # HALFTONE groups source pixels in GDI. Avoid CAPTUREBLT, which can
        # explicitly include layered windows such as the watermark itself.
        if not (api.gdi.SetStretchBltMode(dc, HALFTONE) and api.gdi.SetBrushOrgEx(dc, 0, 0, None)
                and api.gdi.StretchBlt(dc, 0, 0, width, height, screen, monitor.left, monitor.top,
                                       monitor.width, monitor.height, SRCCOPY) and api.gdi.GdiFlush()
                and _on_input_desktop(api)):
            return None
        pixels = np.ctypeslib.as_array((ct.c_ubyte * (4 * width * height)).from_address(bits.value))
        luma = pixels.reshape(height, width, 4) @ np.float32([.0722 / 255, .7152 / 255, .2126 / 255, 0])
        # Blur once across cell boundaries and keep only the luminance values.
        padded = np.pad(luma, 1, mode="edge")
        rows = (.125 * padded[:-2] + .75 * padded[1:-1] + .125 * padded[2:])
        return .125 * rows[:, :-2] + .75 * rows[:, 1:-1] + .125 * rows[:, 2:]
    finally:
        if bits:
            ct.memset(bits, 0, 4 * width * height)
        if previous and previous != HGDI_ERROR:
            api.gdi.SelectObject(dc, previous)
        if bitmap:
            api.gdi.DeleteObject(bitmap)
        if dc:
            api.gdi.DeleteDC(dc)
        api.user.ReleaseDC(None, screen)


def enumerate_monitors(*, primary_only: bool = False) -> tuple[Monitor, ...]:
    api = win32()
    monitors = []
    errors = []

    @api.monitor_callback
    def collect(handle, _dc, _rect, _data):
        info = MonitorInfo(cbSize=ct.sizeof(MonitorInfo))
        if not api.user.GetMonitorInfoW(handle, ct.byref(info)):
            errors.append(ct.get_last_error())
            return False
        rect = info.rcMonitor
        primary = bool(info.dwFlags & MONITORINFOF_PRIMARY)
        if primary or not primary_only:
            monitors.append(Monitor(handle, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top,
                                    primary))
        return True

    if not api.user.EnumDisplayMonitors(None, None, collect, 0):
        err = errors[0] if errors else ct.get_last_error()
        if err in TRANSIENT_DESKTOP_ERRORS:
            return ()
        raise ct.WinError(err)
    return tuple(sorted(monitors, key=lambda monitor: (not monitor.primary, monitor.left, monitor.top)))


def pump_messages() -> bool:
    """Dispatch pending messages. Return false after WM_QUIT."""
    user = win32().user
    message = wt.MSG()
    while user.PeekMessageW(ct.byref(message), None, 0, 0, PM_REMOVE):
        if message.message == 0x0012:
            return False
        user.TranslateMessage(ct.byref(message))
        user.DispatchMessageW(ct.byref(message))
    return True


class LayeredWindow:
    def __init__(self, monitor: Monitor) -> None:
        self.monitor = monitor
        self.api = win32()
        self.hwnd = self.dc = self.bitmap = self.previous_bitmap = None
        self.bits = ct.c_void_p()
        self.visible = False
        self._position = wt.POINT(monitor.left, monitor.top)
        self._size = wt.SIZE(monitor.width, monitor.height)
        self._origin = wt.POINT(0, 0)
        self._blend = BlendFunction(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        try:
            self.hwnd = self.api.user.CreateWindowExW(
                WINDOW_STYLES, "Static", "StegaLight Desktop", WS_POPUP, monitor.left, monitor.top,
                monitor.width, monitor.height, None, None, self.api.kernel.GetModuleHandleW(None), None)
            if not self.hwnd:
                raise ct.WinError()
            self.dc = self.api.gdi.CreateCompatibleDC(None)
            if not self.dc:
                raise ct.WinError()
            info = BitmapInfo(size=BitmapInfo.colors.offset, width=monitor.width, height=-monitor.height,
                              planes=1, bit_count=32)
            self.bitmap = self.api.gdi.CreateDIBSection(self.dc, ct.byref(info), 0,
                                                       ct.byref(self.bits), None, 0)
            if not self.bitmap or not self.bits:
                raise ct.WinError()
            previous = self.api.gdi.SelectObject(self.dc, self.bitmap)
            if not previous or previous == HGDI_ERROR:
                raise ct.WinError()
            self.previous_bitmap = previous
        except BaseException:
            self.close()
            raise

    def update(self, pixels: np.ndarray) -> None:
        if (pixels.shape != (self.monitor.height, self.monitor.width, 4) or
                pixels.dtype != np.uint8 or not pixels.flags.c_contiguous):
            raise ValueError("Expected a contiguous BGRA8 surface matching the monitor")
        ct.memmove(self.bits, pixels.ctypes.data, pixels.nbytes)
        if not self.api.user.UpdateLayeredWindow(self.hwnd, None, ct.byref(self._position),
                                                ct.byref(self._size), self.dc, ct.byref(self._origin),
                                                0, ct.byref(self._blend), ULW_ALPHA):
            err = ct.get_last_error()
            if err in TRANSIENT_DESKTOP_ERRORS:
                raise DesktopUnavailableError(err, ct.FormatError(err))
            raise ct.WinError(err)
        if not self.visible:
            self.api.user.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            self.visible = True
            self.reaffirm_topmost()

    def hide(self) -> None:
        if self.visible:
            self.api.user.ShowWindow(self.hwnd, SW_HIDE)
            self.visible = False

    def reaffirm_topmost(self) -> None:
        if self.visible and not self.api.user.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, TOPMOST_FLAGS):
            err = ct.get_last_error()
            if err in TRANSIENT_DESKTOP_ERRORS:
                raise DesktopUnavailableError(err, ct.FormatError(err))
            raise ct.WinError(err)

    def close(self) -> None:
        if self.hwnd and not self.api.user.DestroyWindow(self.hwnd):
            LOG.error("Could not destroy the overlay HWND: %s", ct.WinError())
        if self.previous_bitmap:
            self.api.gdi.SelectObject(self.dc, self.previous_bitmap)
        if self.bitmap and not self.api.gdi.DeleteObject(self.bitmap):
            LOG.error("Could not delete the overlay DIB: %s", ct.WinError())
        if self.dc and not self.api.gdi.DeleteDC(self.dc):
            LOG.error("Could not delete the overlay DC: %s", ct.WinError())
        self.visible = False
        self.hwnd = self.dc = self.bitmap = self.previous_bitmap = None
        self.bits = ct.c_void_p()


class OverlayController:
    def __init__(self, *, primary_only: bool = False) -> None:
        self.primary_only = primary_only
        self.windows: dict[Monitor, LayeredWindow] = {}

    def refresh_monitors(self) -> bool:
        monitors = enumerate_monitors(primary_only=self.primary_only)
        if set(monitors) == self.windows.keys():
            return False
        for monitor in tuple(self.windows):
            if monitor not in monitors:
                self.windows.pop(monitor).close()
        for monitor in monitors:
            if monitor not in self.windows:
                self.windows[monitor] = LayeredWindow(monitor)
        return True

    def close(self) -> None:
        for window in self.windows.values():
            window.close()
        self.windows.clear()


def self_test() -> tuple[Monitor, ...]:
    enable_dpi_awareness()
    controller = OverlayController()
    api = win32()
    process = api.kernel.GetCurrentProcess()
    before = tuple(api.user.GetGuiResources(process, kind) for kind in (0, 1))
    try:
        controller.refresh_monitors()
        monitors = tuple(controller.windows)
        handles = [window.hwnd for window in controller.windows.values()]
        if not monitors:
            raise RuntimeError("No monitors are available for the overlay self-test")
        for monitor, window in controller.windows.items():
            pixels = np.empty((monitor.height, monitor.width, 4), dtype=np.uint8)
            pixels[:] = (1, 1, 1, 2)
            window.update(pixels)
            pixels[:, :, 0] = 2
            window.update(pixels)
        deadline = time.monotonic() + .2
        while time.monotonic() < deadline and pump_messages():
            time.sleep(.01)
        if api.user.GetForegroundWindow() in handles:
            raise RuntimeError("The desktop overlay took foreground focus")
        for monitor, window in controller.windows.items():
            rect = wt.RECT()
            if not api.user.GetWindowRect(window.hwnd, ct.byref(rect)):
                raise ct.WinError()
            styles = api.user.GetWindowLongW(window.hwnd, -20)  # GWL_EXSTYLE
            center = wt.POINT(monitor.left + monitor.width // 2, monitor.top + monitor.height // 2)
            if (not api.user.IsWindowVisible(window.hwnd) or styles & WINDOW_STYLES != WINDOW_STYLES or
                    (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top) !=
                    (monitor.left, monitor.top, monitor.width, monitor.height)):
                raise RuntimeError("The native overlay did not cover its physical monitor with the expected styles")
            if api.user.WindowFromPoint(center) in handles:
                raise RuntimeError("An overlay intercepted the native desktop hit test")
    finally:
        controller.close()
    pump_messages()
    after = tuple(api.user.GetGuiResources(process, kind) for kind in (0, 1))
    if before != after or any(api.user.IsWindow(handle) for handle in handles):
        raise RuntimeError(f"Overlay leaked resources (GDI/USER before {before}, after {after})")
    return monitors
