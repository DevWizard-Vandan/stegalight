"""Supervise the overlay worker and report observed restart events."""

from datetime import datetime, timezone
from queue import Full, Queue
import subprocess
import sys
import threading
import time


def worker_command(entrypoint: str, argv: list[str]) -> list[str]:
    executable = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, entrypoint]
    return [*executable, *argv, "--worker"]


def supervise(command: list[str], report, *, restart_clean_exit: bool = True,
              spawn=subprocess.Popen, sleep=time.sleep) -> int:
    process = spawn(command)
    try:
        while True:
            exit_code = process.wait()
            if not exit_code and not restart_clean_exit:
                return 0
            observed = datetime.now(timezone.utc)
            sleep(1)
            process = spawn(command)
            report(exit_code, observed)
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
            process.wait()
        return 0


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
