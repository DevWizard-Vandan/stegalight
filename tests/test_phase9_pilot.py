"""Pilot API, evidence custody, and lightweight endpoint configuration."""

import base64
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
from queue import Queue
import sqlite3
import subprocess
import sys
import threading

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from core_crypto_ecc.payload import machine_name_to_id
from decoder_api.app import create_app
from desktop_agent.compositor import compose_overlay, simulate_dwm_composite

IDENTITY = {"user_id": 9130, "machine_name": "FINANCE-WS-09", "display_name": "Pilot Reviewer"}


def _png(rgb):
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, "PNG")
    return output.getvalue()


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("pilot-decoder") / "registry.sqlite3")) as client:
        yield client


def _marked(client):
    r = client.get("/api/tile", params={"user_id": IDENTITY["user_id"], "machine_name": IDENTITY["machine_name"],
                                       "format": "f32"})
    assert r.status_code == 200
    residual = np.frombuffer(r.content, dtype="<f4").reshape(256, 256, 3)
    host = np.full((512, 512, 3), 127, dtype=np.uint8)
    return _png(simulate_dwm_composite(host, compose_overlay(residual, 512, 512, tile_scale=1.)))


def test_endpoint_heartbeat_and_fleet_status(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_REGISTRY_TOKEN", "fleet-test-key")
    path = tmp_path / "registry.sqlite3"
    app = create_app(path)
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer fleet-test-key"}
        r = client.post("/api/admin/registry/register", json=IDENTITY)
        assert r.status_code == 200 and r.json()["display_name"] == IDENTITY["display_name"]
        telem = {**IDENTITY, "display_name": "Windows Alias", "os_user": "FLEET-USER", "agent_version": "9.0.0",
                 "strength": .75, "tile_scale": 2., "profile": "stealth", "monitor_count": 2, "status": "active"}
        endpoint = "/api/registry/heartbeat"
        assert client.post(endpoint, json=telem).status_code == 401
        active = client.post(endpoint, json=telem, headers=headers)
        assert active.status_code == 200, active.text
        paused = client.post(endpoint, json={**telem, "status": "paused"}, headers=headers).json()
        assert paused["first_seen_utc"] == active.json()["first_seen_utc"]
        assert paused["last_seen_utc"] >= active.json()["last_seen_utc"]
        client.post(endpoint, json=telem, headers=headers).raise_for_status()
        client.post(endpoint, json={**telem, "user_id": 9131, "machine_name": "STALE-09"}, headers=headers).raise_for_status()
        client.post("/api/admin/registry/register", json={**IDENTITY, "user_id": 9132}).raise_for_status()
        stale = (datetime.now(timezone.utc) - timedelta(seconds=151)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE endpoint_heartbeats SET last_seen_utc = ? WHERE user_id = 9131", (stale,))
        fleet = client.get("/api/admin/fleet").json()
        assert fleet["summary"] == {"total_endpoints": 3, "online_now": 1, "active_protected": 1}
        assert fleet["checkpoint"]["verified"] is True
        items = {entry["user_id"]: entry for entry in fleet["endpoints"]}
        row = items[9130]
        assert all(row[key] == telem[key] for key in
                   ("strength", "tile_scale", "profile", "monitor_count", "status", "os_user", "agent_version"))
        assert row["display_name"] == IDENTITY["display_name"] and row["machine_name"] == IDENTITY["machine_name"]
        assert row["ip_address"] and row["endpoint_key"] == f'9130:{machine_name_to_id(row["machine_name"])}'
        assert items[9131]["online"] is False and items[9132]["last_seen_utc"] is None


def test_leak_decode_logs_chain_of_custody_incident_and_certificate(decoder):
    decoder.post("/api/admin/registry/register", json=IDENTITY).raise_for_status()
    content = _marked(decoder)
    expected = hashlib.sha256(content).hexdigest()
    response = decoder.post("/api/decode", files={"file": ("Forwarded evidence.png", content, "image/png")},
                            data={"investigator_note": "<verified intake>", "source_channel": "WhatsApp"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["detected"], result["metrics"]
    case_id = result["case_id"]
    assert case_id.startswith("SL-")
    base = "/api/admin/incidents"
    listing = decoder.get(base, params={"user_id": 9130, "machine_name": "finance-ws"}).json()
    assert listing["incidents"][0]["case_id"] == case_id and listing["incidents"][0]["file_sha256"] == expected
    assert "preview_b64" not in listing["incidents"][0]
    evidence = decoder.get(f"{base}/{case_id}").json()
    assert evidence["file_sha256"] == expected and evidence["file_size_bytes"] == len(content)
    assert evidence["heatmap_b64"] == result["residual_heatmap_b64"]
    assert evidence["display_name"] == IDENTITY["display_name"]
    assert evidence["source_channel"] == "WhatsApp" and evidence["investigator_note"] == "<verified intake>"
    assert evidence["encoded_time_ist"].endswith("+05:30") and evidence["encoded_time_utc"].endswith("Z")
    with Image.open(io.BytesIO(base64.b64decode(evidence["preview_b64"]))) as thumbnail:
        assert thumbnail.format == "JPEG" and thumbnail.width <= 640 and thumbnail.height <= 480

    report = decoder.get(f"{base}/{case_id}/report")
    assert report.status_code == 200 and "text/html" in report.headers["content-type"]
    assert all(value in report.text for value in (case_id, expected, IDENTITY["display_name"], IDENTITY["machine_name"],
               "STEGALIGHT FORENSIC ATTRIBUTION CERTIFICATE", "Print / Save as PDF", "&lt;verified intake&gt;",
               "data:image/png;base64," + evidence["heatmap_b64"], "data:image/jpeg;base64," + evidence["preview_b64"]))
    with closing(sqlite3.connect(decoder.app.state.admin_store.path)) as connection, connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE forensic_incidents SET filename = 'rewrite.png' WHERE case_id = ?", (case_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM forensic_incidents WHERE case_id = ?", (case_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("INSERT OR REPLACE INTO forensic_incidents SELECT * FROM forensic_incidents WHERE case_id = ?",
                               (case_id,))


def test_unmarked_capture_does_not_create_false_incident(decoder):
    endpoint = "/api/admin/incidents"
    before = decoder.get(endpoint).json()["total"]
    content = _png(np.full((512, 512, 3), 127, dtype=np.uint8))
    response = decoder.post("/api/decode", files={"file": ("Clean.png", content, "image/png")})
    assert response.status_code == 200
    assert response.json()["detected"] is False and "case_id" not in response.json()
    assert decoder.get(endpoint).json()["total"] == before


def test_confirmed_video_uses_original_uploaded_bytes(decoder, monkeypatch):
    from decoder_api.app import video_pipeline

    marked = _marked(decoder)
    verdict = decoder.post("/api/decode", files={"file": ("mark.png", marked, "image/png")}).json()
    assert verdict["detected"]
    # Isolate the video intake path. Earlier phase tests exercise the real video decoder.
    original = b"\x00\x00\x00\x18ftypmp42phase-9-video-intake"
    def video_result(content, *_):
        assert content == original
        return {**verdict, "preview_b64": base64.b64encode(marked).decode("ascii")}
    monkeypatch.setattr(video_pipeline, "decode_leaked_video", video_result)
    response = decoder.post("/api/decode-video", files={"file": ("clip.mp4", original, "video/mp4")})
    assert response.status_code == 200, response.text
    case_id = response.json()["case_id"]
    assert case_id != verdict["case_id"]
    evidence = decoder.get(f"/api/admin/incidents/{case_id}").json()
    assert evidence["media_type"] == "video" and evidence["file_sha256"] == hashlib.sha256(original).hexdigest()
    assert evidence["file_size_bytes"] == len(original)


def test_admin_key_protection_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "separate-admin-test-key")
    app = create_app(tmp_path / "registry.sqlite3")
    client = TestClient(app, base_url="https://pilot.example")
    paths = ("/api/admin/fleet", "/api/admin/incidents")
    for path in paths:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer separate-admin-test-key"}).status_code == 200
    locked = client.get("/api/admin/incidents/SL-20261123-0001/report", headers={"Accept": "text/html"})
    assert locked.status_code == 401 and "Sign in to view the certificate" in locked.text
    assert 'id="admin-login"' in client.get("/admin").text
    assert client.post("/api/admin/login", json={"key": "incorrect"}).status_code == 401
    login = client.post("/api/admin/login", json={"key": "separate-admin-test-key"})
    assert login.status_code == 200
    assert all(flag in login.headers["set-cookie"] for flag in ("HttpOnly", "Secure", "SameSite=strict"))
    assert all(client.get(path).status_code == 200 for path in paths)
    blocked = client.post("/api/admin/registry/register", json=IDENTITY, headers={"Origin": "https://elsewhere.example"})
    assert blocked.status_code == 403
    assert client.post("/api/admin/registry/register", json=IDENTITY).status_code == 200


def test_desktop_agent_json_config_loading(tmp_path):
    config = tmp_path / "stegalight_agent.json"
    config.write_text(json.dumps({"server_url": "https://pilot.example", "registry_token": "test-token",
                                  "user_id": 4829, "machine_name": "FIN-01", "strength": .75, "tile_scale": 2,
                                  "profile": "stealth", "primary_only": True}), encoding="utf-8")
    script = """
import importlib.abc
from pathlib import Path
import sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockTorch())
from run_desktop_agent import parse_agent_args
_, args = parse_agent_args(['--user-id','9001','--strength','1.5','--no-primary-only',
                            '--server','http://127.0.0.1:8000'], config_dir=Path(sys.argv[1]))
assert (args.machine, args.registry_token, args.profile, args.tile_scale) == ('FIN-01','test-token','stealth',2.)
assert (args.user_id, args.strength, args.primary_only, args.server) == (9001,1.5,False,'http://127.0.0.1:8000')
assert 'torch' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1], timeout=30)
    assert result.returncode == 0, result.stderr


def test_agent_heartbeat_transitions_and_silent_network_failure(tmp_path, monkeypatch):
    from urllib.error import URLError
    from desktop_agent.agent import TileClient
    from run_desktop_agent import DesktopAgent, Settings

    client = TileClient("https://pilot.example", 9130, machine_name="FIN-09", cache_path=tmp_path / "test-cache.bin",
                        registry_token="test-token")
    seen = Queue()
    def post(request, timeout):
        assert request.full_url.endswith("/api/registry/heartbeat")
        assert request.get_header("Authorization") == "Bearer test-token"
        seen.put(json.loads(request.data))
        raise URLError("offline")
    monkeypatch.setattr("desktop_agent.agent.urlopen", post)
    endpoint = DesktopAgent(client, Settings(.75, 2, "stealth", False), primary_only=True, cli_only=True)
    worker = threading.Thread(target=endpoint._heartbeat_loop, daemon=True)
    worker.start()
    try:
        endpoint._publish_heartbeat_state()
        assert seen.get(timeout=5)["status"] == "paused"
        endpoint.tile = object()
        endpoint.overlay.windows[object()] = object()
        endpoint._publish_heartbeat_state()
        active = seen.get(timeout=5)
        assert active["status"] == "active" and active["monitor_count"] == 1 and active["strength"] == .75
        endpoint.settings = Settings(.75, 2, "stealth", False, enabled=False)
        endpoint._publish_heartbeat_state()
        assert seen.get(timeout=5)["status"] == "paused"
    finally:
        endpoint.stop.set()
        endpoint.heartbeat_ready.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
