"""Tenant sealing, managed endpoints, and signed security events."""

from datetime import datetime, timezone
from hashlib import sha256
import hmac
import io
import json
from pathlib import Path
from queue import Queue
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from core_crypto_ecc.payload import StegaPayload, encode_payload_to_bits, machine_name_to_id
from decoder_api.app import create_app
from decoder_api.crypto_tenant import (
    SEAL, pack_authenticated_payload, resolve_tenant_minute, tile_shift, unpack_authenticated_payload,
)
from desktop_agent.agent import Tile, TileClient
from desktop_agent.compositor import compose_overlay, premultiplied_tile, simulate_dwm_composite
from desktop_agent.watchdog import supervise
from run_desktop_agent import DesktopAgent, Settings, parse_agent_args
from tests.test_phase8_desktop import HEIGHT, WIDTH, _app_scene, _psnr, _whatsapp_photo

KEY = b"test-tenant-example-95"
ADMIN = {"Authorization": "Bearer test-admin-95"}
REGISTRY = {"Authorization": "Bearer registry-95"}
IDENTITY = {"user_id": 4829, "machine_name": "VANAM-LAPTOP"}
MACHINE_ID = machine_name_to_id(IDENTITY["machine_name"])
MINUTE = 46426
INTAKE = datetime(2026, 11, 28, 7, 22, 30, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def tenant(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("STEGALIGHT_TENANT_KEY", KEY.decode())
        patch.setenv("STEGALIGHT_ADMIN_KEY", "test-admin-95")
        patch.setenv("STEGALIGHT_REGISTRY_TOKEN", "registry-95")
        patch.delenv("STEGALIGHT_WEBHOOK_URL", raising=False)
        path = tmp_path_factory.mktemp("phase95-tenant") / "registry.sqlite3"
        with TestClient(create_app(path)) as client:
            registration = client.post("/api/admin/registry/register", headers=ADMIN,
                                       json={**IDENTITY, "display_name": "Example Reviewer"})
            assert registration.status_code == 200, registration.text
            token = client.post("/api/admin/registry/seat-token", headers=ADMIN, json=IDENTITY).json()["tile_token"]
            yield client, {"X-StegaLight-Seat-Token": token}


@pytest.fixture(autouse=True)
def fixed_intake(monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return INTAKE.astimezone(tz)

    monkeypatch.setattr("decoder_api.app.datetime", FixedClock)


def _residual(raw):
    return np.frombuffer(raw, dtype="<f4").reshape(256, 256, 3)


def _tenant_tile(client, seat):
    response = client.get("/api/tile", headers={**ADMIN, **seat},
                          params={**IDENTITY, "timestamp_min": MINUTE, "format": "f32"})
    assert response.status_code == 200, response.text
    return _residual(response.content)


def _jpeg_decode(client, marked):
    quad, jpeg, _ = _whatsapp_photo(marked)
    response = client.post("/api/decode", headers=ADMIN, files={"file": ("hardening.jpg", jpeg, "image/jpeg")},
                           data={"quad_points": json.dumps(quad)})
    assert response.status_code == 200, response.text
    return response.json(), len(jpeg)


def _tamper(client, seat=None):
    return client.post("/api/registry/tamper-event", headers={**REGISTRY, **(seat or {})}, json={
        **IDENTITY, "os_user": "reviewer", "event_type": "worker_terminated_restarted",
        "exit_code": 1, "utc_timestamp": INTAKE.isoformat(),
    })


def test_tenant_feistel_crypto_roundtrip_and_ciphertext_indistinguishability(tenant):
    client, seat = tenant
    original = StegaPayload(4829, MACHINE_ID, MINUTE)
    encrypted = pack_authenticated_payload(KEY, original.user_id, original.machine_id, original.timestamp_min)
    assert encrypted == StegaPayload(5898609, 13080, 41000)  # Stable format vector.
    assert unpack_authenticated_payload(KEY, encrypted) == StegaPayload(4829, MACHINE_ID & 0xFFF, MINUTE & 0x3FFF)
    changed = encode_payload_to_bits(encrypted) != encode_payload_to_bits(original)
    assert 40 < np.count_nonzero(changed) < 90
    assert np.any(changed[:24]) and np.any(changed[24:40]) and np.any(changed[40:56])
    wrapped = resolve_tenant_minute(MINUTE & 0x3FFF, INTAKE)
    assert wrapped == INTAKE.replace(second=0)
    assert client.get("/api/tile", params=IDENTITY).status_code == 401
    assert client.get("/api/tile", params={**IDENTITY, "user_id": 4830}, headers=seat).status_code == 401
    assert client.post("/api/registry/register", json={**IDENTITY, "display_name": "Replacement"},
                       headers=REGISTRY).status_code == 401
    residual = _tenant_tile(client, seat)
    original_tile = client.app.state.service.generate_tile(encrypted.user_id, encrypted.machine_id, encrypted.timestamp_min)
    dx, dy = tile_shift(KEY, MINUTE)
    assert (dx, dy) != (0, 0)
    np.testing.assert_array_equal(residual, np.roll(_residual(original_tile.residual), (dy, dx), (0, 1)))
    clean = _app_scene("excel")
    marked = simulate_dwm_composite(clean, compose_overlay(residual, WIDTH, HEIGHT))
    result, size = _jpeg_decode(client, marked)
    assert size <= 220_000 and result["detected"] and result["crypto_verified"], result
    assert result["payload"]["user_id"] == 4829 and result["payload"]["machine_id"] == MACHINE_ID
    assert result["payload"]["machine_name"] == IDENTITY["machine_name"] and result["payload"]["timestamp_min"] == MINUTE
    path = f"/api/admin/incidents/{result['case_id']}"
    assert client.get(path, headers=ADMIN).json()["crypto_verified"] is True
    certificate = client.get(path + "/report", headers=ADMIN)
    assert certificate.status_code == 200 and SEAL in certificate.text


def test_forged_or_wrong_tenant_watermark_rejected(tenant):
    client, _ = tenant
    before = client.get("/api/admin/incidents", headers=ADMIN).json()["total"]
    for forged in (StegaPayload(4829, MACHINE_ID, MINUTE),
                   pack_authenticated_payload(b"different test tenant", 4829, MACHINE_ID, MINUTE)):
        optical = client.app.state.service.generate_tile(forged.user_id, forged.machine_id, forged.timestamp_min)
        host = np.full((512, 512, 3), 128, dtype=np.uint8)
        marked = simulate_dwm_composite(host, compose_overlay(_residual(optical.residual), 512, 512, tile_scale=1.))
        content = io.BytesIO()
        Image.fromarray(marked).save(content, "PNG")
        response = client.post("/api/decode", headers=ADMIN, files={"file": ("untrusted.png", content.getvalue(), "image/png")})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["detected"] is False and result["crypto_status"] == "invalid_signature", result["metrics"]
        assert result["payload"] is None and "case_id" not in result
    assert client.get("/api/admin/incidents", headers=ADMIN).json()["total"] == before


def test_managed_mode_locks_tray_and_logs_tamper_event(tenant, tmp_path):
    client, seat = tenant
    config = tmp_path / "stegalight_agent.json"
    config.write_text('{"managed":true,"watchdog":true,"profile":"dark-stealth"}', encoding="utf-8")
    _, args = parse_agent_args([], config_dir=tmp_path)
    assert args.managed and args.watchdog and args.profile == "dark_stealth"
    endpoint = TileClient("http://agent.example", 4829, machine_name=IDENTITY["machine_name"],
                          cache_path=tmp_path / "unused.bin")
    runner = DesktopAgent(endpoint, Settings(1., 2., args.profile, False), primary_only=True, cli_only=True, managed=True)
    def item(text, action, **kwargs):
        return (text(None) if callable(text) else text, action, kwargs)
    menu = runner._tray_menu(lambda *items: items, item)
    assert len(menu) == 1 and menu[0][0].startswith("Protected by Corporate Policy")
    assert menu[0][1] is None and menu[0][2]["enabled"] is False
    runner.commands.put(("strength", 2.5))
    assert not runner._apply_changes() and runner.settings.strength == 1.

    class SimulatedWorker:
        def __init__(self, code):
            self.code = code

        def wait(self):
            return self.code

    actions = []
    workers = iter((SimulatedWorker(1), SimulatedWorker(0)))
    def spawn(command):
        actions.append(("spawn", command))
        return next(workers)
    command = ["StegaLightAgent.exe", "--worker"]
    assert supervise(command, lambda code, at: actions.append(("alert", code)),
                     restart_clean_exit=False, spawn=spawn,
                     sleep=lambda duration: actions.append(("delay", duration))) == 0
    assert actions == [("spawn", command), ("delay", 1), ("spawn", command), ("alert", 1)]
    assert _tamper(client).status_code == 401
    event = _tamper(client, seat)
    assert event.status_code == 201, event.text
    record = event.json()
    assert client.get("/api/admin/tamper-events", headers=ADMIN).json()["events"][0] == record
    with sqlite3.connect(client.app.state.admin_store.path) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM tamper_events WHERE id = ?", (record["id"],))


def test_signed_siem_webhook_on_leak_and_tamper(tenant, monkeypatch):
    client, seat = tenant
    seen = Queue()
    def receiver(config, body, headers):
        seen.put((config.url, body, headers))
        return 204
    monkeypatch.setattr("decoder_api.siem_webhook.post_webhook", receiver)
    assert client.put("/api/admin/webhooks", headers=ADMIN,
                      json={"url": "https://127.0.0.1/metadata", "secret": "secret-95"}).status_code == 422
    response = client.put("/api/admin/webhooks", headers=ADMIN, json={
        "url": "https://hooks.slack.com/services/test/pilot/mock", "secret": "secret-95",
    })
    assert response.status_code == 200, response.text
    assert response.json()["signed"] and "secret-95" not in response.text and "/services/" not in response.text
    try:
        residual = _tenant_tile(client, seat)
        clean = _app_scene("excel")
        result, _ = _jpeg_decode(client, simulate_dwm_composite(clean, compose_overlay(residual, WIDTH, HEIGHT)))
        assert result["crypto_verified"]
        assert _tamper(client, seat).status_code == 201
        assert client.post("/api/admin/webhooks/test", headers=ADMIN).status_code == 202
        for event in ("leak.confirmed", "endpoint.tamper", "webhook.test"):
            url, body, headers = seen.get(timeout=10)
            assert url.startswith("https://hooks.slack.com/")
            assert headers["X-StegaLight-Event"] == event
            assert headers["X-StegaLight-Signature"] == "sha256=" + hmac.new(b"secret-95", body, sha256).hexdigest()
            envelope = json.loads(body)
            assert envelope["event"] == event and event in envelope["text"]
            assert envelope["event_id"] and envelope["timestamp_utc"]
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            deliveries = client.get("/api/admin/webhooks", headers=ADMIN).json()["deliveries"]
            if len(deliveries) >= 3:
                break
            time.sleep(.02)
        assert [entry["event_type"] for entry in deliveries[:3]] == ["webhook.test", "endpoint.tamper", "leak.confirmed"]
        assert all(entry["status_code"] == 204 and entry["success"] for entry in deliveries[:3])
        variants = (
            ("https://hec.example/services/collector/event", "Splunk collector-key", lambda value: value["event"]),
            ("https://dce.example/dataCollectionRules/dcr-x/streams/Custom-Stega", "Bearer azure-key", lambda value: value[0]),
            ("https://tenant.logic.azure.com/workflows/receiver", "", lambda value: value["attachments"][0]["content"]),
        )
        for url, authorization, unwrap in variants:
            client.put("/api/admin/webhooks", headers=ADMIN, json={
                "url": url, "secret": "secret-95", "authorization": authorization,
            }).raise_for_status()
            assert client.post("/api/admin/webhooks/test", headers=ADMIN).status_code == 202
            destination, body, headers = seen.get(timeout=10)
            assert destination == url and headers.get("Authorization", "") == authorization
            assert headers["X-StegaLight-Signature"] == "sha256=" + hmac.new(b"secret-95", body, sha256).hexdigest()
            event = unwrap(json.loads(body))
            assert event.get("event") == "webhook.test" or event.get("type") == "AdaptiveCard"
        for _ in range(55):
            client.app.state.admin_store.record_webhook("webhook.test", 204, 1)
        assert len(client.get("/api/admin/webhooks", headers=ADMIN).json()["deliveries"]) == 50
    finally:
        client.put("/api/admin/webhooks", headers=ADMIN, json={"url": ""}).raise_for_status()


@pytest.mark.parametrize("scale", [1., 2.])
def test_dark_stealth_profile_fidelity_and_recovery(tenant, scale):
    client, seat = tenant
    residual = _tenant_tile(client, seat)
    samples = residual.reshape(-1, 3)
    peak = samples[np.argmax(np.abs(samples[:, 2]))]
    direction = peak / peak[2]
    def wave(side):
        return np.cos(2 * np.pi * 17 * (np.arange(side) + .5) / side)
    carrier = np.broadcast_to((6 / 255) * wave(256)[None, :, None] * direction, residual.shape)
    tile = premultiplied_tile(carrier, tile_scale=scale, profile="dark-stealth")
    side = tile.shape[0]
    levels = np.repeat(np.arange(256, dtype=np.uint8), int(scale))
    gray = np.broadcast_to(levels[:, None, None], (side, side, 3))
    signature = simulate_dwm_composite(gray, tile).astype(np.int16) - gray
    component = np.einsum("x,yxc->yc", wave(side), signature)
    assert np.all(component > 0), component.min(axis=0)
    np.testing.assert_allclose(component, np.broadcast_to(component[0], component.shape), atol=1e-6)
    clean = np.full((HEIGHT, WIDTH, 3), (11, 16, 22), dtype=np.uint8)
    marked = simulate_dwm_composite(clean, compose_overlay(residual, WIDTH, HEIGHT, tile_scale=scale, profile="dark_stealth"))
    fidelity = _psnr(clean, marked)
    result, jpeg_size = _jpeg_decode(client, marked)
    print(f"Dark Stealth {scale}x: {fidelity:.3f} dB, {jpeg_size} bytes, HD {result['metrics']['hamming_distance']}")
    assert fidelity >= 42.5
    assert jpeg_size <= 220_000 and result["detected"] and result["crypto_verified"], result["metrics"]
    assert result["payload"]["user_id"] == IDENTITY["user_id"] and result["payload"]["timestamp_min"] == MINUTE
    assert result["payload"]["machine_name"] == IDENTITY["machine_name"]


def test_rebuilt_exe_self_test_and_zero_pytorch():
    from PyInstaller.archive.readers import CArchiveReader

    executable = Path(__file__).resolve().parents[1] / "dist" / "StegaLightAgent.exe"
    archive = CArchiveReader(str(executable))
    names = [*archive.toc, *archive.open_embedded_archive("PYZ.pyz").toc]
    prohibited = re.compile(r"(^|[./\\])(torch|torchvision|scipy|cv2|fastapi|uvicorn|steganet_ml)([./\\]|$)")
    assert not [name for name in names if prohibited.search(name)]
    assert "desktop_agent.watchdog" in names
    completed = subprocess.run([str(executable), "--self-test"], capture_output=True, timeout=50)
    assert completed.returncode == 0 and b"1920" in completed.stderr and b"1200" in completed.stderr, completed


def test_packaged_agent_explains_missing_local_config(tmp_path):
    executable = Path(__file__).resolve().parents[1] / "dist" / "StegaLightAgent.exe"
    standalone = tmp_path / executable.name
    shutil.copyfile(executable, standalone)
    completed = subprocess.run([str(standalone)], capture_output=True, timeout=50)
    assert completed.returncode == 2, completed
    assert b"stegalight_agent.json next to the executable" in completed.stderr
    assert b"--user-id" in completed.stderr and b"Traceback" not in completed.stderr


def test_desktop_agent_reports_rejected_tile_request(tmp_path, monkeypatch):
    endpoint = TileClient("https://agent.example", 4829, cache_path=tmp_path / "tile.bin")
    runner = DesktopAgent(endpoint, Settings(1., 2., "standard", False), primary_only=True, cli_only=True)

    def rejected():
        raise HTTPError(endpoint.server, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(endpoint, "_fetch", rejected)
    assert endpoint.get_tile() is None
    assert "Waiting for tile (Tile request rejected (HTTP 401))" in runner.status()

    tile = Tile(np.zeros((256, 256, 3), dtype=np.float32), MINUTE, "server")
    monkeypatch.setattr(endpoint, "_fetch", lambda: tile)
    monkeypatch.setattr(endpoint, "_register", lambda: None)
    assert endpoint.get_tile() is tile
    assert endpoint.tile_error is None
