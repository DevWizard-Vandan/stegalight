"""Phase 11: Piecewise lens recovery, orientation fallback, lockdown, bundles, and 50-seat stress."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import io
import json
from pathlib import Path
from queue import Queue
import sqlite3
import subprocess
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import torch

from core_crypto_ecc.payload import StegaPayload, machine_name_to_id
from decoder_api.app import create_app
from decoder_api.crypto_tenant import pack_authenticated_payload, tile_shift
from decoder_api.display_fold import fold_display, fold_display_piecewise
from decoder_api.service import StegaLightService, read_rgb_image, rectify_screen
from decoder_api.siem_webhook import WebhookSettings, _validate_ip
from desktop_agent.compositor import compose_overlay, simulate_dwm_composite

WIDTH, HEIGHT = 1920, 1200
PAYLOAD = StegaPayload(4829, machine_name_to_id("BLR-FIN-09"), 2880)
ADMIN_KEY = "phase11-prod-admin-secret-key-24plus"
REG_TOKEN = "phase11-prod-registry-token-24plus"
TENANT_KEY = "phase11-prod-tenant-seal-key-24plus"
SIGNING_KEY = "phase11-prod-evidence-signing-24plus"


@pytest.fixture(scope="module")
def service():
    return StegaLightService()


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(rgb: np.ndarray, quality: int = 89) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg", rgb[:, :, ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420],
    )
    assert ok
    return encoded.tobytes()


def _adaptive_desktop(service: StegaLightService, payload: StegaPayload = PAYLOAD, *, dark: bool = True) -> np.ndarray:
    clean = np.full((HEIGHT, WIDTH, 3), (11, 16, 22), dtype=np.uint8)
    if not dark:
        clean[:, WIDTH // 2:] = 250
        clean[90:1050:28, 1040:1840] = 216
        clean[90:1050:32, 70:550] = (52, 61, 73)
    encoded = service.generate_tile(payload.user_id, payload.machine_id, payload.timestamp_min)
    residual = np.frombuffer(encoded.residual, dtype="<f4").reshape(256, 256, 3)
    grid = cv2.resize(clean, (32, 18), interpolation=cv2.INTER_AREA) @ np.float32([.2126, .7152, .0722]) / 255
    overlay = compose_overlay(residual, WIDTH, HEIGHT, profile="adaptive", tile_scale=1., luminance_grid=grid)
    return simulate_dwm_composite(clean, overlay)


def _apply_barrel_and_stretch(image: np.ndarray, *, k1: float = -0.08, aspect_stretch: float = 1.08) -> np.ndarray:
    h, w = image.shape[:2]
    stretched = cv2.resize(image, (w, round(h * aspect_stretch)), interpolation=cv2.INTER_LINEAR)
    sh, sw = stretched.shape[:2]
    y, x = np.mgrid[:sh, :sw].astype(np.float32)
    nx = (x - (sw - 1) / 2) / ((sw - 1) / 2)
    ny = (y - (sh - 1) / 2) / ((sh - 1) / 2)
    r2 = nx * nx + ny * ny
    factor = 1.0 + k1 * r2
    map_x = ((nx * factor) * ((sw - 1) / 2) + (sw - 1) / 2).astype(np.float32)
    map_y = ((ny * factor) * ((sh - 1) / 2) + (sh - 1) / 2).astype(np.float32)
    distorted = cv2.remap(stretched, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    gy, gx = np.ogrid[:sh, :sw]
    glare = 0.22 * np.exp(-(((gx / sw - 0.52) / 0.18) ** 2 + ((gy / sh - 0.45) / 0.22) ** 2))
    glared = np.clip(np.rint(distorted + (255 - distorted) * glare[..., None]), 0, 255).astype(np.uint8)
    return read_rgb_image(_jpeg_bytes(glared, quality=88))


def _camera_frame(image: np.ndarray, *, quality: int = 89) -> tuple[bytes, list[list[float]]]:
    shape = (2300, 1650)
    width, height = shape
    normalized = np.float32([[100 / 2299, 155 / 1649], [2190 / 2299, 215 / 1649],
                             [2120 / 2299, 1510 / 1649], [150 / 2299, 1470 / 1649]])
    quad = (normalized * np.float32([width - 1, height - 1])).astype(np.float32)
    source = np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]])
    transform = cv2.getPerspectiveTransform(source, quad)
    room = np.full((height, width, 3), (67, 49, 32), dtype=np.uint8)
    bezel = np.rint(quad.mean(0) + (quad - quad.mean(0)) * 1.026).astype(np.int32)
    cv2.fillConvexPoly(room, bezel, (8, 9, 11))
    cv2.warpPerspective(image, transform, shape, dst=room, borderMode=cv2.BORDER_TRANSPARENT)
    return _jpeg_bytes(room, quality=quality), normalized.tolist()


def test_radial_barrel_distortion_piecewise_recovery(service):
    marked = _adaptive_desktop(service, dark=False)
    warped = _apply_barrel_and_stretch(marked, k1=-0.08, aspect_stretch=1.08)

    rigid = fold_display(service.pipeline, warped, service.device)
    piecewise = fold_display_piecewise(service.pipeline, warped, service.device, rigid_scale=rigid.scale)
    assert piecewise is not None
    assert piecewise.result.decoded_payload == PAYLOAD
    assert piecewise.result.ecc_hamming_distance <= 20
    assert piecewise.result.pilot_zscore > rigid.result.pilot_zscore

    verdict = service.decode_image(warped, manual=True)
    assert verdict["detected"] is True
    assert verdict["payload"]["user_id"] == PAYLOAD.user_id

    # Verify zero false positives on 20 unmarked high-res distorted frames.
    false_positives = 0
    for idx in range(20):
        rng = np.random.default_rng(1100 + idx)
        clean = np.full((HEIGHT, WIDTH, 3), (14, 18, 24) if idx % 2 == 0 else (240, 242, 245), dtype=np.uint8)
        for _ in range(24):
            x, y = rng.integers([0, 0], [WIDTH - 220, HEIGHT - 60])
            color = tuple(int(v) for v in rng.integers(20, 240, size=3))
            cv2.putText(clean, f"Unmarked {idx}-{rng.integers(999)}", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv2.LINE_AA)
        distorted = _apply_barrel_and_stretch(clean, k1=-0.08, aspect_stretch=1.06)
        pw = fold_display_piecewise(service.pipeline, distorted, service.device)
        if pw is not None and pw.result.decoded_payload is not None:
            false_positives += 1
    assert false_positives == 0


@pytest.mark.parametrize("cw_angle,expected_fix", [(90, 270), (180, 180), (270, 90)])
def test_exif_stripped_90_180_270_rotations_and_unmarked_controls(service, cw_angle, expected_fix):
    marked = _adaptive_desktop(service, dark=False)
    jpeg, _ = _camera_frame(marked, quality=90)
    rgb = read_rgb_image(jpeg)
    cv_rot = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }[cw_angle]
    rotated_bytes = _png_bytes(cv2.rotate(rgb, cv_rot))

    verdict = service.decode_uploaded_image(rotated_bytes)
    assert verdict["detected"] is True, verdict["metrics"]
    assert verdict["payload"]["user_id"] == PAYLOAD.user_id
    assert verdict["metrics"]["applied_rotation_deg"] == expected_fix

    unmarked = np.full((HEIGHT, WIDTH, 3), 240, dtype=np.uint8)
    cv2.putText(unmarked, "Confidential Unmarked Control", (180, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 40, 40), 2)
    unmarked_jpeg, _ = _camera_frame(unmarked, quality=85)
    unmarked_rot = _png_bytes(cv2.rotate(read_rgb_image(unmarked_jpeg), cv_rot))
    neg = service.decode_uploaded_image(unmarked_rot)
    assert neg["detected"] is False
    assert neg["metrics"]["applied_rotation_deg"] == 0


def test_heavy_partial_screen_crops(service):
    marked = _adaptive_desktop(service, dark=False)
    # Crop ~36% area (60% width x 60% height) removing all screen borders and taskbars.
    cropped = marked[180:900, 320:1472]  # 1152 x 720 (36% of 1920 x 1200)
    verdict = service.decode_uploaded_image(_jpeg_bytes(cropped, quality=88))
    assert verdict["detected"] is True, verdict["metrics"]
    assert verdict["payload"]["user_id"] == PAYLOAD.user_id


def test_production_mode_lockdown_and_weak_key_rejection(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_PRODUCTION_MODE", "1")
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", "too-short")
    monkeypatch.setenv("STEGALIGHT_REGISTRY_TOKEN", REG_TOKEN)
    monkeypatch.setenv("STEGALIGHT_TENANT_KEY", TENANT_KEY)
    with pytest.raises(RuntimeError, match="24 characters"):
        create_app(tmp_path / "weak.sqlite3")

    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.delenv("STEGALIGHT_ENABLE_OPTIBRIDGE", raising=False)
    with TestClient(create_app(tmp_path / "prod.sqlite3")) as client:
        for route in ("/demo-screen", "/cinema-demo", "/web_sdk/stegalight-sdk.js",
                      "/api/cinema/reference", "/api/cinema/presets", "/optibridge"):
            assert client.get(route).status_code == 403
        assert client.post("/api/cinema/simulate-leak").status_code == 403
        assert client.post("/api/optibridge/encode", json={"message": "hello"}).status_code == 403
        assert client.post("/api/optibridge/decode").status_code == 403
        assert client.post("/api/registry/register", json={"user_id": 1, "display_name": "A", "machine_name": "M"}).status_code == 401
        assert client.post("/api/registry/heartbeat", json={
            "user_id": 1, "display_name": "A", "machine_name": "M", "os_user": "u",
            "agent_version": "10.0", "strength": 1.0, "tile_scale": 1.0, "profile": "adaptive",
            "monitor_count": 1, "status": "active",
        }).status_code == 401

    monkeypatch.setenv("STEGALIGHT_ENABLE_OPTIBRIDGE", "1")
    with TestClient(create_app(tmp_path / "prod_ob.sqlite3")) as client2:
        assert client2.get("/optibridge").status_code == 200
        assert client2.post("/api/optibridge/encode", json={"message": "hello"}).status_code == 200


def test_session_revocation_prevents_cookie_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("STEGALIGHT_TENANT_KEY", TENANT_KEY)
    app = create_app(tmp_path / "revocation.sqlite3")
    with TestClient(app) as client:
        res = client.post("/api/admin/login", json={"key": ADMIN_KEY})
        assert res.status_code == 200
        stolen_cookie = client.cookies.get("stegalight_admin")
        assert stolen_cookie
        assert client.get("/api/admin/fleet").status_code == 200

        assert client.post("/api/admin/logout").status_code == 200
        assert client.get("/api/admin/fleet", headers={"Cookie": f"stegalight_admin={stolen_cookie}"}).status_code == 401

        assert client.post("/api/admin/login", json={"key": ADMIN_KEY}).status_code == 200
        second_cookie = client.cookies.get("stegalight_admin")
        assert client.post("/api/admin/logout-all").status_code == 200
        assert client.get("/api/admin/fleet", headers={"Cookie": f"stegalight_admin={second_cookie}"}).status_code == 401


def test_offline_signed_evidence_bundle_and_tamper_detection(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("STEGALIGHT_TENANT_KEY", TENANT_KEY)
    monkeypatch.setenv("STEGALIGHT_EVIDENCE_SIGNING_KEY", SIGNING_KEY)
    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}

    with TestClient(create_app(tmp_path / "bundle.sqlite3")) as client:
        reg = client.post("/api/admin/registry/register", headers=admin_headers,
                          json={"user_id": 4829, "display_name": "Rohan S.", "machine_name": "BLR-FIN-09"})
        assert reg.status_code == 200
        seat_tok = client.post("/api/admin/registry/seat-token", headers=admin_headers,
                               json={"user_id": 4829, "machine_name": "BLR-FIN-09"}).json()["tile_token"]
        tile_res = client.get("/api/tile", headers={"X-StegaLight-Seat-Token": seat_tok},
                              params={"user_id": 4829, "machine_name": "BLR-FIN-09", "format": "f32"})
        assert tile_res.status_code == 200
        residual = np.frombuffer(tile_res.content, dtype="<f4").reshape(256, 256, 3)
        clean = np.full((512, 512, 3), 127, dtype=np.uint8)
        marked = simulate_dwm_composite(clean, compose_overlay(residual, 512, 512, tile_scale=1.))
        png = _png_bytes(marked)
        evidence_file = tmp_path / "leaked_photo.png"
        evidence_file.write_bytes(png)

        decode = client.post("/api/decode", headers=admin_headers, files={"file": ("leaked_photo.png", png, "image/png")})
        assert decode.status_code == 200
        case_id = decode.json()["case_id"]

        bundle_res = client.get(f"/api/admin/incidents/{case_id}/bundle", headers=admin_headers)
        assert bundle_res.status_code == 200
        bundle_data = bundle_res.json()
        assert bundle_data["bundle_signature"]
        bundle_file = tmp_path / f"{case_id}.json"
        bundle_file.write_text(json.dumps(bundle_data), encoding="utf-8")

        verifier = Path(__file__).resolve().parents[1] / "scripts" / "verify_evidence_bundle.py"
        ok_proc = subprocess.run(
            [sys.executable, str(verifier), "--bundle", str(bundle_file), "--evidence", str(evidence_file), "--key", SIGNING_KEY],
            capture_output=True, text=True, timeout=20,
        )
        assert ok_proc.returncode == 0 and "VALID" in ok_proc.stdout

        tampered = json.loads(bundle_file.read_text(encoding="utf-8"))
        tampered["evidence"]["display_name"] = "Rohan X."
        tampered_file = tmp_path / "tampered.json"
        tampered_file.write_text(json.dumps(tampered), encoding="utf-8")
        bad_proc = subprocess.run(
            [sys.executable, str(verifier), "--bundle", str(tampered_file), "--evidence", str(evidence_file), "--key", SIGNING_KEY],
            capture_output=True, text=True, timeout=20,
        )
        assert bad_proc.returncode != 0 and "TAMPERED" in bad_proc.stderr


def test_private_lan_siem_webhook_and_crlf_block(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("STEGALIGHT_WEBHOOK_ALLOW_PRIVATE", "1")
    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}

    with TestClient(create_app(tmp_path / "webhook.sqlite3")) as client:
        assert client.put("/api/admin/webhooks", headers=admin_headers,
                          json={"url": "https://10.20.30.40/siem", "secret": "s1"}).status_code == 200
        assert client.put("/api/admin/webhooks", headers=admin_headers,
                          json={"url": "https://192.168.1.50/siem", "secret": "s1"}).status_code == 200
        assert client.put("/api/admin/webhooks", headers=admin_headers,
                          json={"url": "https://169.254.169.254/latest/meta-data", "secret": "s1"}).status_code == 422
        assert client.put("/api/admin/webhooks", headers=admin_headers,
                          json={"url": "https://127.0.0.1/hook", "secret": "s1"}).status_code == 422

    with pytest.raises(ValueError, match="blocked"):
        _validate_ip("169.254.169.254", allow_private=True, trusted=False)
    with pytest.raises(ValueError, match="blocked"):
        _validate_ip("::ffff:169.254.169.254", allow_private=True, trusted=False)
    with pytest.raises(ValueError, match="blocked"):
        _validate_ip("fe80::1%12", allow_private=True, trusted=False)

    monkeypatch.setenv("STEGALIGHT_WEBHOOK_AUTHORIZATION", "Bearer ok\r\nX-Injected: evil")
    with pytest.raises(ValueError, match="printable ASCII"):
        create_app(tmp_path / "crlf.sqlite3")


def test_cuda_oom_recovery_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", ADMIN_KEY)
    with TestClient(create_app(tmp_path / "oom.sqlite3")) as client:
        def raise_oom(*_args, **_kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        monkeypatch.setattr(client.app.state.service, "decode_image", raise_oom)
        res = client.post(
            "/api/decode",
            headers={"Authorization": f"Bearer {ADMIN_KEY}"},
            files={"file": ("cap.png", _png_bytes(np.full((256, 256, 3), 128, dtype=np.uint8)), "image/png")},
        )
        assert res.status_code == 503
        assert res.headers["Retry-After"] == "5"


def test_50_seat_end_to_end_concurrent_stress_and_wal_backup(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_PRODUCTION_MODE", "1")
    monkeypatch.setenv("STEGALIGHT_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("STEGALIGHT_REGISTRY_TOKEN", REG_TOKEN)
    monkeypatch.setenv("STEGALIGHT_TENANT_KEY", TENANT_KEY)
    monkeypatch.setenv("STEGALIGHT_EVIDENCE_SIGNING_KEY", SIGNING_KEY)
    monkeypatch.delenv("STEGALIGHT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("STEGALIGHT_WEBHOOK_AUTHORIZATION", raising=False)

    seen_webhooks = Queue()
    monkeypatch.setattr(
        "decoder_api.siem_webhook.post_webhook",
        lambda config, body, headers: (seen_webhooks.put((config.url, body, headers)), 204)[1],
    )

    db_path = tmp_path / "stress50.sqlite3"
    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    reg_headers = {"Authorization": f"Bearer {REG_TOKEN}"}

    with TestClient(create_app(db_path)) as client:
        assert client.put("/api/admin/webhooks", headers=admin_headers,
                          json={"url": "https://siem.example.com/ingest", "secret": "stress-hmac-secret"}).status_code == 200
        seats = []
        for idx in range(50):
            uid = 1001 + idx
            machine = f"WIN-SEAT-{idx + 1:02d}"
            assert client.post("/api/admin/registry/register", headers=admin_headers,
                               json={"user_id": uid, "display_name": f"Employee {idx + 1}", "machine_name": machine}).status_code == 200
            token = client.post("/api/admin/registry/seat-token", headers=admin_headers,
                                json={"user_id": uid, "machine_name": machine}).json()["tile_token"]
            seats.append((uid, machine, token))

        # Pre-generate one sealed capture for seat #1 to decode under concurrent heartbeat/tamper load.
        u0, m0, t0 = seats[0]
        tile_raw = client.get("/api/tile", headers={"X-StegaLight-Seat-Token": t0},
                              params={"user_id": u0, "machine_name": m0, "format": "f32"})
        assert tile_raw.status_code == 200
        residual = np.frombuffer(tile_raw.content, dtype="<f4").reshape(256, 256, 3)
        leak_png = _png_bytes(simulate_dwm_composite(np.full((512, 512, 3), 127, dtype=np.uint8),
                                                     compose_overlay(residual, 512, 512, tile_scale=1.)))

        def seat_worker(seat):
            uid, machine, seat_token = seat
            hb = client.post(
                "/api/registry/heartbeat",
                headers={**reg_headers, "X-StegaLight-Seat-Token": seat_token},
                json={
                    "user_id": uid, "display_name": f"Employee {uid - 1000}", "machine_name": machine,
                    "os_user": f"emp{uid}", "agent_version": "11.0.0", "strength": 1.0,
                    "tile_scale": 1.0, "profile": "adaptive", "monitor_count": 1, "status": "active",
                },
            )
            assert hb.status_code == 200, hb.text
            tl = client.get("/api/tile", headers={"X-StegaLight-Seat-Token": seat_token},
                            params={"user_id": uid, "machine_name": machine, "format": "f32"})
            assert tl.status_code == 200
            if uid % 10 == 0:
                tm = client.post(
                    "/api/registry/tamper-event",
                    headers={**reg_headers, "X-StegaLight-Seat-Token": seat_token},
                    json={
                        "user_id": uid, "machine_name": machine, "os_user": f"emp{uid}",
                        "event_type": "worker_terminated_restarted", "exit_code": 1,
                        "utc_timestamp": "2026-11-30T08:00:00Z",
                    },
                )
                assert tm.status_code == 201

        def investigator_decode():
            dec = client.post("/api/decode", headers=admin_headers,
                              files={"file": ("leak50.png", leak_png, "image/png")})
            assert dec.status_code == 200 and dec.json()["detected"] is True
            cid = dec.json()["case_id"]
            assert client.get(f"/api/admin/incidents/{cid}/report", headers=admin_headers).status_code == 200
            assert client.get(f"/api/admin/incidents/{cid}/bundle", headers=admin_headers).status_code == 200

        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(seat_worker, s) for s in seats]
            futures.append(pool.submit(investigator_decode))
            for fut in futures:
                fut.result()

        fleet = client.get("/api/admin/fleet", headers=admin_headers).json()
        assert fleet["summary"]["total_endpoints"] == 50
        assert fleet["summary"]["online_now"] == 50
        assert fleet["summary"]["active_protected"] == 50

        # Online hot SQLite WAL backup while server is live.
        backup_path = tmp_path / "hot_backup.sqlite3"
        src = sqlite3.connect(db_path, timeout=15.0)
        dst = sqlite3.connect(backup_path)
        try:
            src.backup(dst)
            assert dst.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert dst.execute("SELECT count(*) FROM endpoint_heartbeats").fetchone()[0] == 50
            assert dst.execute("SELECT count(*) FROM forensic_incidents").fetchone()[0] >= 1
        finally:
            dst.close()
            src.close()

        # Verify signed webhook delivery fired.
        url, body, headers = seen_webhooks.get(timeout=5)
        assert url == "https://siem.example.com/ingest"
        expected_sig = "sha256=" + hmac.new(b"stress-hmac-secret", body, hashlib.sha256).hexdigest()
        assert headers["X-StegaLight-Signature"] == expected_sig
