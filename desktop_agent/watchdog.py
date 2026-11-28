"""Supervise the overlay worker and report observed restart events."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timezone
import math
from queue import Full, Queue
import signal
import subprocess
import sys
import threading
import time

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _IoCounters(ct.Structure):
    _fields_ = [
        ("ReadOperationCount", ct.c_uint64),
        ("WriteOperationCount", ct.c_uint64),
        ("OtherOperationCount", ct.c_uint64),
        ("ReadTransferCount", ct.c_uint64),
        ("WriteTransferCount", ct.c_uint64),
        ("OtherTransferCount", ct.c_uint64),
    ]


class _BasicLimitInformation(ct.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ct.c_int64),
        ("PerJobUserTimeLimit", ct.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ct.c_size_t),
        ("MaximumWorkingSetSize", ct.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ct.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _ExtendedLimitInformation(ct.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ct.c_size_t),
        ("JobMemoryLimit", ct.c_size_t),
        ("PeakProcessMemoryUsed", ct.c_size_t),
        ("PeakJobMemoryUsed", ct.c_size_t),
    ]


class _Win32Job:
    """Bind child workers to a Job Object so parent termination kills children cleanly."""

    def __init__(self) -> None:
        self.handle = None
        if sys.platform != "win32":
            return
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = (ct.c_void_p, wt.LPCWSTR)
        kernel.CreateJobObjectW.restype = wt.HANDLE
        kernel.SetInformationJobObject.argtypes = (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD)
        kernel.SetInformationJobObject.restype = wt.BOOL
        kernel.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
        kernel.AssignProcessToJobObject.restype = wt.BOOL
        kernel.CloseHandle.argtypes = (wt.HANDLE,)
        kernel.CloseHandle.restype = wt.BOOL
        self._kernel = kernel
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            return
        info = _ExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                              ct.byref(info), ct.sizeof(info)):
            kernel.CloseHandle(handle)
            return
        self.handle = handle

    def assign(self, process) -> None:
        child = getattr(process, "_handle", None)
        if self.handle and child:
            self._kernel.AssignProcessToJobObject(self.handle, int(child))

    def close(self) -> None:
        if self.handle:
            self._kernel.CloseHandle(self.handle)
            self.handle = None


def worker_command(entrypoint: str, argv: list[str]) -> list[str]:
    executable = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, entrypoint]
    return [*executable, *argv, "--worker"]


def _terminate_child(process) -> None:
    if process is not None and hasattr(process, "poll") and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except Exception:
            if hasattr(process, "kill"):
                process.kill()


def supervise(command: list[str], report, *, restart_clean_exit: bool = True,
              spawn=subprocess.Popen, sleep=time.sleep, monotonic=time.monotonic,
              max_backoff: int = 60, report_cooldown: float = 60.0) -> int:
    job = _Win32Job() if spawn is subprocess.Popen else None
    stop_requested = threading.Event()
    process = None
    previous_handlers = {}

    def handle_signal(_signum, _frame) -> None:
        stop_requested.set()
        _terminate_child(process)

    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGTERM", "SIGBREAK"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, handle_signal)

    backoff = 1
    fast_crashes = 0
    last_report = -math.inf
    try:
        started = monotonic()
        process = spawn(command)
        if job is not None:
            job.assign(process)
        while not stop_requested.is_set():
            exit_code = process.wait()
            if stop_requested.is_set():
                return 0
            if not exit_code and not restart_clean_exit:
                return 0
            uptime = monotonic() - started
            if uptime >= 30.0:
                backoff = 1
                fast_crashes = 0
            else:
                fast_crashes += 1
            observed = datetime.now(timezone.utc)
            sleep(backoff)
            if stop_requested.is_set():
                return 0
            backoff = min(max_backoff, backoff * 2)
            started = monotonic()
            process = spawn(command)
            if job is not None:
                job.assign(process)
            now = monotonic()
            if fast_crashes <= 3 or (now - last_report) >= report_cooldown:
                last_report = now
                report(exit_code, observed)
        return 0
    except KeyboardInterrupt:
        _terminate_child(process)
        return 0
    finally:
        _terminate_child(process)
        if job is not None:
            job.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def background_reporter(deliver):
    pending = Queue(maxsize=32)

    def run() -> None:
        while True:
            deliver(*pending.get())

    threading.Thread(target=run, name="StegaLight tamper reporter", daemon=True).start()

    def enqueue(code: int, when: datetime) -> None:
        try:
            pending.put_nowait((code, when))
        except Full:
            pass  # Keep restart independent of the delivery backlog.

    return enqueue
