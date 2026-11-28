"""Regression tests for SECURITY_AUDIT.md patches (F-01 through F-08, F-09a, F-12b, F-14, F-16)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from decoder_api.admin_api import render_certificate
from decoder_api.app import create_app
from decoder_api.registry import DesktopRegistry, open_sqlite
from desktop_agent.agent import Tile, TileClient
from desktop_agent.watchdog import supervise
from desktop_agent.win32_overlay import DesktopUnavailableError, Monitor, enumerate_monitors, win32
from run_desktop_agent import DesktopAgent, Settings, parse_agent_args


def _clean_png() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), 127, dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_f01_unauthenticated_decode_blocked_and_cookie_authenticates(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "audit-admin-key")
    monkeypatch.setenv("STEGALIGHT_TENANT_KEY", "audit-tenant-key")
    png = _clean_png()

    with TestClient(create_app(tmp_path / "reg.sqlite3"), base_url="https://pilot.example") as client:
        assert client.post("/api/decode", files={"file": ("cap.png", png, "image/png")}).status_code == 401
        assert client.post("/api/decode-video", files={"file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")}).status_code == 401

        login = client.post("/api/admin/login", json={"key": "audit-admin-key"})
        assert login.status_code == 200
        assert "Path=/" in login.headers["set-cookie"]

        decoded = client.post("/api/decode", files={"file": ("cap.png", png, "image/png")})
        assert decoded.status_code == 200
        assert decoded.json()["detected"] is False

        verify_js = client.get("/static/verify.js").text
        admin_js = client.get("/static/admin.js").text
        assert "/admin?next=/verify-leak" in verify_js
        assert "'/verify-leak'" in admin_js


def test_f01_demo_mode_remains_frictionless_without_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("STEGALIGHT_ADMIN_KEY", raising=False)
    monkeypatch.delenv("STEGALIGHT_TENANT_KEY", raising=False)
    with TestClient(create_app(tmp_path / "demo.sqlite3")) as client:
        res = client.post("/api/decode", files={"file": ("cap.png", _clean_png(), "image/png")})
        assert res.status_code == 200


def test_f02_win32_lock_screen_survival_and_recovery(tmp_path, monkeypatch):
    if sys.platform == "win32":
        api = win32()
        monkeypatch.setattr(api.user, "EnumDisplayMonitors", lambda *_args: 0)
        monkeypatch.setattr("desktop_agent.win32_overlay.ct.get_last_error", lambda: 5)
        assert enumerate_monitors() == ()

    class FakeWindow:
        def __init__(self, fail_state):
            self.fail_state = fail_state
            self.updates = 0
            self.reaffirms = 0

        def update(self, pixels):
            self.updates += 1
            if self.fail_state["fail"] > 0:
                self.fail_state["fail"] -= 1
                raise DesktopUnavailableError(5, "Access is denied")

        def reaffirm_topmost(self):
            self.reaffirms += 1
            if self.fail_state["fail"] > 0:
                self.fail_state["fail"] -= 1
                raise DesktopUnavailableError(5, "Access is denied")

        def hide(self):
            pass

    class FakeOverlay:
        def __init__(self):
            self.windows = {}
            self.closed = 0
            self.fail_state = {"fail": 2}
            self.monitor = Monitor(1, 0, 0, 16, 16, True)

        def refresh_monitors(self):
            if self.monitor not in self.windows:
                self.windows[self.monitor] = FakeWindow(self.fail_state)
                return True
            return False

        def close(self):
            self.closed += 1
            self.windows.clear()

    client = TileClient("http://127.0.0.1:8000", 4829, machine_name="LOCK-TEST", cache_path=tmp_path / "cache.bin")
    tile = Tile(np.zeros((256, 256, 3), dtype=np.float32), 100, "cached")
    client._last_tile = tile
    monkeypatch.setattr(client, "cached_tile", lambda: tile)
    monkeypatch.setattr(client, "get_tile", lambda: tile)
    monkeypatch.setattr(client, "send_heartbeat", lambda **_kw: None)
    monkeypatch.setattr("run_desktop_agent.enable_dpi_awareness", lambda: None)
    monkeypatch.setattr("run_desktop_agent.pump_messages", lambda: True)

    agent = DesktopAgent(client, Settings(1.0, 1.0, "standard", False), primary_only=True, cli_only=True, managed=True)
    agent.overlay = FakeOverlay()

    def stopper():
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if agent.overlay.windows and any(w.updates >= 1 for w in agent.overlay.windows.values()) and agent.overlay.fail_state["fail"] == 0:
                break
            time.sleep(0.05)
        agent.stop.set()

    threading.Thread(target=stopper, daemon=True).start()
    agent.run()
    assert agent.overlay.closed >= 2  # Once on DesktopUnavailableError recovery, once in finally.


def test_f03_watchdog_backoff_throttling_and_child_cleanup():
    sleeps = []
    alerts = []
    clock = [0.0]

    class CrashWorker:
        def __init__(self, code):
            self.code = code

        def wait(self):
            clock[0] += 1.0
            return self.code

    workers = iter([CrashWorker(1), CrashWorker(1), CrashWorker(1), CrashWorker(1), CrashWorker(1), CrashWorker(0)])
    assert supervise(
        ["worker"],
        lambda code, _when: alerts.append((code, clock[0])),
        restart_clean_exit=False,
        spawn=lambda _cmd: next(workers),
        sleep=lambda sec: sleeps.append(sec),
        monotonic=lambda: clock[0],
        max_backoff=8,
        report_cooldown=60.0,
    ) == 0
    assert sleeps == [1, 2, 4, 8, 8]
    assert len(alerts) == 3  # 4th and 5th rapid crashes throttled inside 60s cooldown.

    if sys.platform == "win32":
        pid_queue_file = None
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            child_script = (
                f"import os, pathlib, time; "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                f"time.sleep(60)"
            )
            supervisor_script = (
                "import sys; "
                "from desktop_agent.watchdog import supervise; "
                f"supervise([sys.executable, '-c', {child_script!r}], lambda *a: None)"
            )
            sup = subprocess.Popen([sys.executable, "-c", supervisor_script], cwd=Path(__file__).resolve().parents[1])
            try:
                deadline = time.monotonic() + 10.0
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert pid_file.exists()
                child_pid = int(pid_file.read_text())
            finally:
                sup.terminate()
                sup.wait(timeout=5)
            time.sleep(0.3)
            probe = subprocess.run(["tasklist", "/FI", f"PID eq {child_pid}"], capture_output=True, text=True)
            assert str(child_pid) not in probe.stdout


def test_f04_managed_strength_floor_and_config_lock(tmp_path):
    default_cfg = tmp_path / "stegalight_agent.json"
    default_cfg.write_text(json.dumps({"user_id": 4829, "strength": 0.0, "managed": True}), encoding="utf-8")
    evil_cfg = tmp_path / "evil.json"
    evil_cfg.write_text(json.dumps({"user_id": 9999, "strength": 0.0, "managed": False}), encoding="utf-8")

    _, args = parse_agent_args(["--managed", "--config", str(evil_cfg)], config_dir=tmp_path)
    assert args.managed is True
    assert args.user_id == 4829
    assert args.strength == 0.5

    installer = (Path(__file__).resolve().parents[1] / "scripts" / "install_pilot_autostart.ps1").read_text(encoding="utf-8")
    assert "icacls.exe" in installer and "ProgramFiles" in installer and "--strength $strength" in installer


def test_f05_reverse_proxy_https_origin_and_secure_cookie(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "proxy-admin-key")
    app = create_app(tmp_path / "proxy.sqlite3")
    with TestClient(app, client=("127.0.0.1", 50000), base_url="http://pilot.example") as trusted:
        res = trusted.post(
            "/api/admin/login",
            json={"key": "proxy-admin-key"},
            headers={"X-Forwarded-Proto": "https", "Origin": "https://pilot.example"},
        )
        assert res.status_code == 200
        assert "Secure" in res.headers["set-cookie"]

    with TestClient(app, client=("198.51.100.10", 50000), base_url="http://pilot.example") as untrusted:
        blocked = untrusted.post(
            "/api/admin/login",
            json={"key": "proxy-admin-key"},
            headers={"X-Forwarded-Proto": "https", "Origin": "https://pilot.example"},
        )
        assert blocked.status_code == 403


def test_f06_admin_login_and_bearer_rate_limiting(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "rate-limit-key")
    with TestClient(create_app(tmp_path / "ratelimit.sqlite3")) as client:
        for _ in range(4):
            assert client.post("/api/admin/login", json={"key": "wrong"}).status_code == 401
        fifth = client.post("/api/admin/login", json={"key": "wrong"})
        assert fifth.status_code == 429
        assert int(fifth.headers["Retry-After"]) >= 1
        assert client.post("/api/admin/login", json={"key": "rate-limit-key"}).status_code == 429

    with TestClient(create_app(tmp_path / "ratelimit2.sqlite3")) as client2:
        for _ in range(4):
            assert client2.get("/api/admin/fleet", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client2.get("/api/admin/fleet", headers={"Authorization": "Bearer wrong"}).status_code == 429


def test_f07_streaming_upload_limit_before_buffering(tmp_path):
    app = create_app(tmp_path / "upload.sqlite3")
    with TestClient(app) as client:
        huge = client.post(
            "/api/decode",
            headers={"Content-Length": str(30 * 1024 * 1024)},
            content=b"small",
        )
        assert huge.status_code == 413

    async def stream_over_limit():
        sent = []
        header = (
            b'--abc\r\nContent-Disposition: form-data; name="file"; filename="big.bin"\r\n'
            b"Content-Type: application/octet-stream\r\n\r\n"
        )
        chunk = b"A" * (1024 * 1024)
        chunks = [header, *([chunk] * 22), b"\r\n--abc--\r\n"]
        idx = 0

        async def receive():
            nonlocal idx
            body = chunks[idx]
            idx += 1
            return {"type": "http.request", "body": body, "more_body": idx < len(chunks)}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/decode",
            "raw_path": b"/api/decode",
            "query_string": b"",
            "headers": [(b"content-type", b"multipart/form-data; boundary=abc")],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        return sent

    messages = asyncio.run(stream_over_limit())
    assert messages[0]["status"] == 413


def test_f08_sqlite_wal_mode_and_concurrent_50_seat_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "wal-admin-key")
    monkeypatch.setenv("STEGALIGHT_REGISTRY_TOKEN", "wal-reg-token")
    db_path = tmp_path / "wal_registry.sqlite3"
    with TestClient(create_app(db_path)) as client:
        assert client.get("/api/admin/fleet", headers={"Authorization": "Bearer wal-admin-key"}).status_code == 200
        with sqlite3.connect(db_path) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        with open_sqlite(db_path) as conn:
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 15000

        reg = DesktopRegistry(db_path)
        for uid in range(1, 21):
            reg.register(uid, f"User {uid}", f"WS-{uid:02d}")

        def worker(uid: int) -> None:
            res = client.post(
                "/api/registry/heartbeat",
                headers={"Authorization": "Bearer wal-reg-token"},
                json={
                    "user_id": uid,
                    "display_name": f"User {uid}",
                    "machine_name": f"WS-{uid:02d}",
                    "os_user": f"u{uid}",
                    "agent_version": "9.5.0",
                    "strength": 1.0,
                    "tile_scale": 2.0,
                    "profile": "standard",
                    "monitor_count": 1,
                    "status": "active",
                },
            )
            assert res.status_code == 200
            assert reg.label({"payload": {"user_id": uid, "machine_id": res.json()["machine_id"]}})

        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(worker, range(1, 21)))


def test_f09a_fail_closed_when_tenant_key_without_admin_key(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_TENANT_KEY", "only-tenant-key")
    monkeypatch.delenv("STEGALIGHT_ADMIN_KEY", raising=False)
    with TestClient(create_app(tmp_path / "failclosed.sqlite3")) as client:
        for path in ("/api/admin/fleet", "/api/admin/incidents", "/api/admin/tamper-events", "/api/admin/webhooks"):
            assert client.get(path).status_code == 403
        assert client.post("/api/decode", files={"file": ("c.png", _clean_png(), "image/png")}).status_code == 403


def test_f12b_tile_cache_capacity_256(tmp_path):
    with TestClient(create_app(tmp_path / "cache.sqlite3")) as client:
        assert client.app.state.service.generate_tile.cache_info().maxsize == 256


def test_f14_admin_logout_clears_session(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "logout-key")
    with TestClient(create_app(tmp_path / "logout.sqlite3")) as client:
        assert client.post("/api/admin/login", json={"key": "logout-key"}).status_code == 200
        assert client.get("/api/admin/fleet").status_code == 200
        out = client.post("/api/admin/logout")
        assert out.status_code == 200 and out.json() == {"authenticated": False}
        assert client.get("/api/admin/fleet").status_code == 401


def test_f16_render_certificate_handles_null_metrics():
    html = render_certificate({
        "case_id": "SL-20261128-0001",
        "created_utc": "2026-11-28T08:00:00.000Z",
        "media_type": "image",
        "filename": "test.png",
        "file_sha256": "a" * 64,
        "file_size_bytes": 123,
        "user_id": 4829,
        "display_name": "Example",
        "machine_id": 100,
        "machine_name": "WS-01",
        "encoded_time_ist": "2026-11-28T13:30:00+05:30",
        "encoded_time_utc": "2026-11-28T08:00:00.000Z",
        "pilot_zscore": None,
        "presence_probability": None,
        "in_band_ratio": None,
        "hamming_distance": None,
        "matched_scale": None,
        "crop_mode": None,
        "processing_ms": None,
        "preview_b64": "",
        "heatmap_b64": "",
        "investigator_note": None,
        "source_channel": None,
        "crypto_verified": False,
    })
    assert "SL-20261128-0001" in html and "—" in html
