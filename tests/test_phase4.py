"""Integration checks for the frozen-model web portal and visible packet exchange."""

import base64
import io
import json
import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_crypto_ecc.payload import machine_name_to_id
from decoder_api.app import app
from decoder_api.service import read_rgb_image
from tests.synthetic_dashboard import render_dashboard

CHECKPOINT_SHA256 = "f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6"
IDENTITY = {"user_id": 4829, "machine_name": "BLR-FIN-09", "timestamp_min": 23014}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as session:
        yield session


@pytest.fixture(scope="module")
def residual(client):
    response = client.get("/api/tile", params={**IDENTITY, "format": "f32"})
    assert response.status_code == 200
    return np.frombuffer(response.content, dtype="<f4").reshape(256, 256, 3)


def _dashboard(dark, seed=17, side=1024):
    return cv2.resize(render_dashboard(dark, seed), (side, side), interpolation=cv2.INTER_AREA)


def _composite(screen, tile, strength=1.0):
    """Match the SDK's per-layer byte quantization and final screen/multiply blend."""
    h, w = screen.shape[:2]
    delta = np.tile(tile.astype(np.float64), (math.ceil(h / 256), math.ceil(w / 256), 1))[:h, :w]
    p = np.floor(255 * np.clip(1.5 * strength * delta, 0, 1) + .5) / 255
    n = np.floor(255 * (1 - np.clip(-1.5 * strength * delta, 0, 1)) + .5) / 255
    b = screen.astype(np.float64) / 255
    return np.floor(255 * (b + (1 - b) * p) * n + .5).astype(np.uint8)


def _encoded(pixels, quality=None):
    with io.BytesIO() as stream:
        Image.fromarray(pixels).save(stream, format="PNG" if quality is None else "JPEG",
                                    **({} if quality is None else {"quality": quality, "subsampling": 2}))
        return stream.getvalue()


def _decode(client, pixels, *, quality=None, corners=None, target=None):
    data = {}
    if corners is not None:
        data["quad_points"] = json.dumps(corners)
    if target is not None:
        data["target_size"] = json.dumps(target)
    filename = "capture.png" if quality is None else "capture.jpg"
    response = client.post("/api/decode", files={"file": (filename, _encoded(pixels, quality))}, data=data)
    assert response.status_code == 200, response.text
    return response.json()


def _assert_payload(result):
    assert result["detected"], result["metrics"]
    assert {name: result["payload"][name] for name in IDENTITY} == IDENTITY
    assert result["payload"]["user_name"] == "Rohan S. (VP Corporate Finance)"
    assert "IST" in result["payload"]["formatted_time_ist"]
    assert 0 <= result["metrics"]["hamming_distance"] <= 20
    assert result["metrics"]["processing_ms"] > 0
    heatmap = Image.open(io.BytesIO(base64.b64decode(result["residual_heatmap_b64"])))
    assert heatmap.size == (256, 256)


def test_routes_and_health(client):
    for path, marker in {
        "/": "Command Center", "/demo-screen": "Confidential Data Room", "/verify-leak": "Forensic leak investigation",
        "/optibridge": "OptiBridge", "/web_sdk/stegalight-sdk.js": "window.StegaLight",
        "/static/styles.css": "color-scheme",
    }.items():
        response = client.get(path)
        assert response.status_code == 200
        assert marker in response.text
    response = client.get("/api/health")
    assert response.status_code == 200
    health = response.json()
    assert health["status"] == "ok"
    assert health["device"] in {"cpu", "cuda"}
    assert health["checkpoint_format"] == 5
    assert health["checkpoint_sha256"] == CHECKPOINT_SHA256
    assert health["phase3"]["severity_1_holdout_predicted_pct"] == 90


def test_tile_api_psnr_and_format(client, residual):
    png = client.get("/api/tile", params=IDENTITY)
    assert png.status_code == 200
    assert png.headers["content-type"] == "image/png"
    assert float(png.headers["x-tile-psnr-db"]) >= 40.05
    image = Image.open(io.BytesIO(png.content))
    assert image.mode == "RGB" and image.size == (256, 256)
    np.testing.assert_array_equal(np.asarray(image), 128 + np.rint(residual * 255).astype(np.int16))

    result = client.get("/api/tile", params={**IDENTITY, "format": "json"})
    assert result.status_code == 200
    metadata = result.json()
    assert (metadata["width"], metadata["height"], metadata["channels"]) == (256, 256, 3)
    assert metadata["encoding"] == "f32le-rgb-base64"
    assert metadata["machine_id"] == machine_name_to_id(IDENTITY["machine_name"])
    assert metadata["psnr_db"] >= 40.05
    assert 0 < metadata["peak_delta"] <= 6 / 255 + 1e-8
    assert base64.b64decode(metadata["residual_b64"]) == residual.tobytes()


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_css_screen_multiply_compositor_roundtrip(client, residual, dark):
    screen = _composite(_dashboard(dark), residual)
    _assert_payload(_decode(client, screen[211:723, 189:701], quality=60))


def _camera_capture(screen):
    size = screen.shape[0]
    extent = size - 1
    quad = np.float32([[12, 21], [extent - 22, 8], [extent - 7, extent - 22], [25, extent - 7]])
    box = np.float32([[0, 0], [extent, 0], [extent, extent], [0, extent]])
    camera = cv2.warpPerspective(screen, cv2.getPerspectiveTransform(box, quad), (size, size),
                                 borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    y, x = np.ogrid[:size, :size]
    glare = 12 * np.exp(-((x - size * .68)**2 + (y - size * .36)**2) / (2 * (size * .17)**2))
    moire = 1.8 * np.sin(.68 * x + 1.31 * y) + .9 * np.sin(1.0 * x - .38 * y)
    return np.clip(camera + (glare + moire)[..., None], 0, 255).astype(np.uint8)


def test_forensic_decode_multiscale_and_quad_crop(client, residual):
    dashboard = _dashboard(True)
    clean = _composite(dashboard, residual)
    result = _decode(client, clean)
    _assert_payload(result)
    assert result["metrics"]["matched_scale"] == 1.0

    calibrated = _composite(dashboard, residual, strength=3.0)
    camera = _camera_capture(calibrated)
    for factor in (.72, 1.35, 1.92):
        shot = cv2.resize(camera, None, fx=factor, fy=factor,
                          interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
        result = _decode(client, shot, quality=60)
        _assert_payload(result)
        if factor == 1.92:
            # The two milder resizes can already succeed through Phase 3 registration.
            assert result["metrics"]["matched_scale"] != 1.0

    h, w = 1400, 1720
    source = np.float32([[0, 0], [1023, 0], [1023, 1023], [0, 1023]])
    quad = np.float32([[315, 190], [1400, 153], [1486, 1180], [238, 1222]])
    warp = cv2.getPerspectiveTransform(source, quad)
    desk = np.full((h, w, 3), (25, 21, 20), dtype=np.uint8)
    cv2.rectangle(desk, (0, 1200), (w, h), (81, 58, 44), -1)
    monitor = cv2.warpPerspective(calibrated, warp, (w, h), dst=desk, borderMode=cv2.BORDER_TRANSPARENT)
    _assert_payload(_decode(client, monitor, quality=60, corners=(quad / [w - 1, h - 1]).tolist(), target=[1024, 1024]))


def test_unmarked_photos_zero_false_positives(client):
    rng = np.random.default_rng(5791)
    for i in range(20):
        if i < 10:
            image = _dashboard(i % 2 == 0, seed=100 + i, side=544)
            if i % 3 == 1:
                image = _camera_capture(image)
            if i == 9:
                image = cv2.resize(image, (1500, 850))
        else:
            scene = rng.integers(10, 245, size=(16 + i, 21 + i, 3), dtype=np.uint8)
            image = cv2.resize(scene, (512 + (i % 3) * 37, 526), interpolation=cv2.INTER_CUBIC)
            for _ in range(7):
                color = tuple(int(v) for v in rng.integers(0, 256, size=3))
                center = tuple(int(v) for v in rng.integers(0, 510, size=2))
                cv2.ellipse(image, center, (90, 30), float(i * 3), 0, 360, color, -1)
        result = _decode(client, image, quality=60 + (i % 3) * 10)
        assert result["detected"] is False, (i, result["payload"], result["metrics"])
        assert result["payload"] is None


def _bridge_scenes(client, message):
    encoded = client.post("/api/optibridge/encode", json={"message": message, "stream_id": 37})
    assert encoded.status_code == 200
    frames = encoded.json()["frames"]
    for frame in frames:
        code = Image.open(io.BytesIO(base64.b64decode(frame["png_b64"]))).convert("RGB")
        screen = np.full((480, 640, 3), (31, 44, 58), dtype=np.uint8)
        screen[112:368, 192:448] = np.asarray(code)
        yield screen


def test_optibridge_end_to_end_message_transfer(client):
    message = "STEGALIGHT-OPTICAL-DEMO-2026 · Packet integrity test"
    files = [("files", (f"packet-{i}.jpg", _encoded(scene, 65), "image/jpeg"))
             for i, scene in enumerate(_bridge_scenes(client, message))]
    assert len(files) > 1
    partial = client.post("/api/optibridge/decode", files=files[1:]).json()
    assert partial["missing_indices"] == [0]
    assert partial["integrity_verified"] is False

    decoded = client.post("/api/optibridge/decode", files=list(reversed(files)) + [files[0]])
    assert decoded.status_code == 200
    result = decoded.json()
    assert result == {"integrity_verified": True, "message_utf8": message, "message_hex": message.encode().hex(),
                      "stream_id": 37, "chunks_received": len(files), "total_chunks": len(files), "missing_indices": []}

    unrelated = list(_bridge_scenes(client, "X" * len(message.encode())))[0]
    mismatched = [("files", ("wrong.jpg", _encoded(unrelated, 65), "image/jpeg")), *files[1:]]
    invalid = client.post("/api/optibridge/decode", files=mismatched).json()
    assert invalid["missing_indices"] == []
    assert invalid["integrity_verified"] is False
    assert invalid["message_utf8"] is None


def test_optibridge_video_receiver(client, tmp_path):
    message = "STEGALIGHT optical video verification · UTF-8"
    path = tmp_path / "burst.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (640, 480))
    assert writer.isOpened()
    try:
        for scene in _bridge_scenes(client, message):
            frame = cv2.cvtColor(scene, cv2.COLOR_RGB2BGR)
            for _ in range(6):
                writer.write(frame)
    finally:
        writer.release()
    response = client.post("/api/optibridge/decode", files={"video": ("burst.mp4", path.read_bytes(), "video/mp4")})
    assert response.status_code == 200, response.text
    assert response.json()["integrity_verified"] is True
    assert response.json()["message_utf8"] == message


def test_invalid_api_inputs_and_exif_orientation(client):
    assert client.get("/api/tile", params={**IDENTITY, "user_id": -1}).status_code == 422
    assert client.post("/api/decode", files={"file": ("bad.jpg", b"garbage")}).status_code == 422
    data = {"quad_points": "[[0,0],[1,1],[0,1],[1,0]]"}
    pixels = np.zeros((320, 512, 3), dtype=np.uint8)
    assert client.post("/api/decode", files={"file": ("test.png", _encoded(pixels))}, data=data).status_code == 422
    with io.BytesIO() as stream:
        image = Image.fromarray(pixels)
        exif = image.getexif()
        exif[274] = 6
        image.save(stream, format="JPEG", exif=exif)
        assert read_rgb_image(stream.getvalue()).shape == (512, 320, 3)
