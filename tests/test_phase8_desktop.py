"""Native desktop compositing and forensic endpoint integration."""

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.error import URLError
from urllib.parse import urlsplit

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pytest

from cinema_engine.video_pipeline import render_cinematic_clip
from core_crypto_ecc.payload import machine_name_to_id
from decoder_api.app import create_app
from desktop_agent import agent
from desktop_agent.compositor import (
    CHANNEL_GAINS, OPTICAL_GAIN, compose_overlay, premultiplied_tile, simulate_dwm_composite,
)

WIDTH, HEIGHT = 1920, 1080
USER, MACHINE, MINUTE = 4829, "BLR-FIN-09", 2880


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    path = tmp_path_factory.mktemp("desktop-registration") / "registry.sqlite3"
    with TestClient(create_app(path)) as client:
        yield client, path


def _api_tile(client, user=USER, machine=MACHINE, minute=MINUTE):
    response = client.get("/api/tile", params={"user_id": user, "machine_name": machine,
                                               "timestamp_min": minute, "format": "f32"})
    assert response.status_code == 200
    return np.frombuffer(response.content, dtype="<f4").reshape(256, 256, 3)


@pytest.mark.parametrize("scale", [1., 2.])
@pytest.mark.parametrize("strength", [.7, 1., 1.5, 2.5])
@pytest.mark.parametrize("profile", CHANNEL_GAINS)
def test_premultiplied_alpha_invariants(strength, scale, profile):
    residual = np.zeros((256, 256, 3), dtype=np.float32)
    residual[80:160, 16:90] = (-6, 3, -1)
    residual[80:160, 160:240] = (6, -3, 1)
    residual[180:240, 16:90] = (-120, 120, 0)
    residual /= 255
    pixels = premultiplied_tile(residual, strength=strength, tile_scale=scale, profile=profile)
    side = int(256 * scale)
    assert pixels.shape == (side, side, 4)
    assert pixels.flags.c_contiguous and pixels.dtype == np.uint8
    assert np.all(pixels[:, :, :3] <= pixels[:, :, 3:])
    assert not pixels[0, 0].any()
    assert pixels[int(200 * scale), int(60 * scale), 3] == 64
    assert not premultiplied_tile(residual, strength=0., tile_scale=scale, profile=profile).any()
    samples = (100, [60, 200])
    scaled = (int(samples[0] * scale), [int(x * scale) for x in samples[1]])
    delta = residual[samples] * (255 * strength * OPTICAL_GAIN) * CHANNEL_GAINS[profile]
    negative = np.maximum(-delta.min(axis=1, keepdims=True), 0)
    alpha = np.minimum(np.maximum(delta.max(axis=1, keepdims=True), 0) + negative, .25 * 255)
    premultiplied = np.clip(delta + negative, 0, alpha)
    np.testing.assert_allclose(pixels[scaled][:, 3:], alpha, atol=.50001)
    np.testing.assert_allclose(pixels[scaled][:, 2::-1], premultiplied, atol=.50001)
    for level in (0, 20, 128, 255):
        host = np.full((side, side, 3), level, dtype=np.uint8)
        result = simulate_dwm_composite(host, pixels)
        np.testing.assert_array_equal(result[pixels[:, :, 3] == 0], host[pixels[:, :, 3] == 0])
        np.testing.assert_allclose(result[scaled], premultiplied + level * (1 - alpha / 255), atol=1.5)


@pytest.mark.parametrize("scale", [1., 2.])
@pytest.mark.parametrize("profile", CHANNEL_GAINS)
def test_first_harmonic_stays_in_phase_at_every_gray_level(api, scale, profile):
    residual = _api_tile(api[0]).reshape(-1, 3)
    direction = residual[np.argmax(np.abs(residual[:, 2]))]
    direction = direction / direction[2]
    # A single carrier isolates the fundamental from the even harmonics of alpha.
    def carrier(side):
        return np.cos(2 * np.pi * 17 * (np.arange(side) + .5) / side)

    wave = (6 / 255) * carrier(256)[None, :, None] * direction
    wave = np.broadcast_to(wave, (256, 256, 3))
    pixels = premultiplied_tile(wave, tile_scale=scale, profile=profile)
    side = pixels.shape[0]
    gray_levels = np.repeat(np.arange(256, dtype=np.uint8), int(scale))
    host = np.broadcast_to(gray_levels[:, None, None], (side, side, 3))
    modulation = simulate_dwm_composite(host, pixels).astype(np.int16) - host
    reference = carrier(side)
    in_phase = np.einsum("x,yxc->yc", reference, modulation) / np.sum(reference ** 2)
    assert np.all(in_phase > 0), in_phase.min(axis=0)
    np.testing.assert_allclose(in_phase, np.broadcast_to(in_phase[0], in_phase.shape), atol=1e-6)


def test_monitor_tiles_preserve_physical_period_and_partial_edges():
    residual = np.random.default_rng(83).uniform(-6/255, 6/255, (256, 256, 3)).astype(np.float32)
    tile = premultiplied_tile(residual)
    pixels = compose_overlay(residual, 1367, 799)
    assert pixels.shape == (799, 1367, 4) and pixels.flags.c_contiguous
    np.testing.assert_array_equal(pixels, np.tile(tile, (2, 3, 1))[:799, :1367])


def _app_scene(name):
    if name == "vlc":
        path = Path(os.getenv("STEGALIGHT_THOR_CLIP", Path.home() / "Downloads" / "Thor Arrives In Wakanda.mp4"))
        if path.is_file():
            capture = cv2.VideoCapture(str(path))
            try:
                capture.set(cv2.CAP_PROP_POS_MSEC, 3000)
                ok, bgr = capture.read()
                assert ok, path
                frame = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            finally:
                capture.release()
        return next(render_cinematic_clip(frame_count=1, width=WIDTH, height=HEIGHT))

    white = name == "excel"
    image = Image.new("RGB", (WIDTH, HEIGHT), (250, 250, 250) if white else (28, 30, 33))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 60), fill="#e7ece9" if white else "#242a36")
    draw.text((24, 20), "Quarterly Financial Forecast   |   Review Copy" if white else "StegaLight   /   workspace.py",
              fill="#263c35" if white else "#aedde7")
    if white:
        for x in range(48, WIDTH, 144):
            draw.line((x, 60, x, HEIGHT), fill="#dedede")
        for y in range(60, HEIGHT, 34):
            draw.line((0, y, WIDTH, y), fill="#e0e0e0")
            for x in range(65, 1400, 288):
                draw.text((x, y + 9), f"{x * y / 71.0:,.2f}", fill="#343434")
    else:
        draw.rectangle((0, 61, 228, HEIGHT), fill="#212530")
        for index, y in enumerate(range(85, HEIGHT - 48, 21)):
            draw.text((249, y), f"{index + 1:02}    def composite(frame, overlay):", fill="#779ed5")
            draw.text((555, y), "return screen.apply(frame, overlay)", fill="#94bdac")
    return np.asarray(image)


@pytest.fixture(scope="module", params=["excel", "dark_ide", "vlc"])
def scene(request):
    return request.param, _app_scene(request.param)


def _psnr(clean, result):
    error = clean.astype(np.float32) - result
    return -10 * np.log10(np.mean(np.square(error), dtype=np.float64) / 255**2)


def _whatsapp_photo(frame):
    width, height = 1600, 1200
    quad = np.float32([[.052, .175], [.947, .149], [.938, .835], [.066, .849]])
    corners = quad * np.float32([width - 1, height - 1])
    source = np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    room = np.full((height, width, 3), (54, 57, 62), dtype=np.uint8)
    cv2.fillConvexPoly(room, np.rint(corners.mean(0) + (corners - corners.mean(0)) * 1.04).astype(np.int32),
                      (12, 15, 17))
    cv2.warpPerspective(frame, matrix, (width, height), dst=room, borderMode=cv2.BORDER_TRANSPARENT)
    y, x = np.ogrid[:height, :width]
    glare = .045 * np.exp(-((x / width - .73) ** 2 / .045 + (y / height - .25) ** 2 / .10))
    photo = np.rint(room + (255 - room) * glare[..., None]).astype(np.uint8)
    bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    for quality in range(95, 24, -1):
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality,
                                             cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
        assert ok
        if jpeg.size <= 220_000:
            return quad.tolist(), jpeg.tobytes(), quality
    raise AssertionError("Phone simulation did not fit within the forwarded JPEG budget")


@pytest.mark.parametrize("scale", [1., 2.])
def test_desktop_dwm_roundtrip_excel_pdf_and_dark_ide(api, scene, scale):
    client, _ = api
    name, clean = scene
    residual = _api_tile(client)
    overlay = compose_overlay(residual, WIDTH, HEIGHT, tile_scale=scale)
    marked = simulate_dwm_composite(clean, overlay)
    quad, jpeg, quality = _whatsapp_photo(marked)
    response = client.post("/api/decode", data={"quad_points": json.dumps(quad)},
                           files={"file": ("windows.jpg", jpeg, "image/jpeg")})
    assert response.status_code == 200, response.text
    answer = response.json()
    print(name, scale, "max alpha", int(overlay[:, :, 3].max()), "PSNR", float(_psnr(clean, marked)),
          "JPEG", len(jpeg), "quality", quality, "metrics", answer["metrics"])
    assert answer["detected"], answer["metrics"]
    payload = answer["payload"]
    assert (payload["user_id"], payload["machine_id"], payload["timestamp_min"]) == (USER, machine_name_to_id(MACHINE), MINUTE)
    assert len(jpeg) <= 220_000
    assert answer["metrics"]["hamming_distance"] <= 4, answer["metrics"]


@pytest.mark.parametrize("scale", [1., 2.])
def test_clean_desktop_psnr_gate(api, scale):
    client, _ = api
    residual = _api_tile(client)
    overlay = compose_overlay(residual, WIDTH, HEIGHT, tile_scale=scale)
    measurements = {}
    for name in ("excel", "dark_ide", "vlc"):
        clean = _app_scene(name)
        measurements[name] = float(_psnr(clean, simulate_dwm_composite(clean, overlay)))
    assert min(measurements.values()) >= 38.0, measurements


def test_dynamic_registry_registration_and_decode(api, monkeypatch):
    monkeypatch.delenv("STEGALIGHT_REGISTRY_TOKEN", raising=False)
    app_client, path = api
    machine = "VFX-MUM-WS42"
    user = 25481
    identity = {"user_id": user, "display_name": "Aarav M.", "machine_name": machine}

    def open_in_process(request, timeout):
        if isinstance(request, str):
            route = urlsplit(request)
            response = app_client.get(f"{route.path}?{route.query}")
        else:
            response = app_client.post(urlsplit(request.full_url).path, content=request.data, headers=request.headers)
            assert response.json() == {**identity, "machine_id": machine_name_to_id(machine)}
        assert response.status_code == 200
        handle = io.BytesIO(response.content)
        handle.headers = response.headers
        return handle

    monkeypatch.setattr(agent, "urlopen", open_in_process)
    monkeypatch.setattr(agent.socket, "gethostname", lambda: machine.lower())
    monkeypatch.setattr(agent.getpass, "getuser", lambda: "Aarav M.")
    endpoint = agent.TileClient("http://server", user, cache_path=path.parent / "tile.bin")
    tile = endpoint.get_tile()
    assert endpoint.registered and tile.source == "server"
    host = np.full((512, 512, 3), 128, dtype=np.uint8)
    marked = simulate_dwm_composite(host, compose_overlay(tile.residual, 512, 512, tile_scale=1.))
    output = io.BytesIO()
    Image.fromarray(marked).save(output, format="PNG")
    # A new app instance represents a server restart, reusing the SQLite registry.
    restarted = TestClient(create_app(path))
    restarted.app.state.service = app_client.app.state.service
    page = restarted.get(endpoint.portal_url)
    assert page.status_code == 200 and "/static/verify.js" in page.text
    assert "/api/decode" in restarted.get("/static/verify.js").text
    response = restarted.post("/api/decode", files={"file": ("desktop.png", output.getvalue(), "image/png")})
    assert response.status_code == 200
    answer = response.json()
    assert answer["detected"], answer["metrics"]
    assert answer["payload"]["user_name"] == "Aarav M."
    assert answer["payload"]["machine_name"] == machine
    assert answer["payload"]["timestamp_min"] == tile.minute
    assert answer["metrics"]["hamming_distance"] <= 6
    if node := shutil.which("node"):
        script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const contents = [];
const document = {createElement: () => ({
    set textContent(text) { contents.push(text); },
    append() {}
})};
vm.runInNewContext(input.script + '\nrenderVerdict({replaceChildren() {}}, answer);', {document, answer: input.answer});
process.stdout.write(contents.join('\n'));
"""
        portal = subprocess.run([node, "-e", script], capture_output=True, timeout=20,
                                input=json.dumps({"script": restarted.get("/static/common.js").text, "answer": answer}),
                                text=True, encoding="utf-8")
        assert portal.returncode == 0, portal.stderr
        assert f"User ID #{user} (Aarav M.) | Machine {machine}" in portal.stdout


def test_registration_auth_and_machine_crc_collision(tmp_path, monkeypatch):
    monkeypatch.setenv("STEGALIGHT_REGISTRY_TOKEN", "test-token")
    client = TestClient(create_app(tmp_path / "registry.sqlite3"))
    identity = {"user_id": 100, "display_name": "First", "machine_name": "HOST-1623"}
    route = "/api/registry/register"
    assert client.post(route, json=identity).status_code == 401
    headers = {"Authorization": "Bearer test-token"}
    assert client.post(route, json=identity, headers=headers).status_code == 200
    # A different account may own a distinct 16-bit-colliding hostname.
    first, second = "VFX-LAB-2885", "VFX-LAB-8660"
    assert machine_name_to_id(first) == machine_name_to_id(second)
    assert client.post(route, json={**identity, "machine_name": first}, headers=headers).status_code == 200
    competitor = {**identity, "machine_name": second}
    assert client.post(route, json=competitor, headers=headers).status_code == 409
    assert client.post(route, json={**competitor, "user_id": 101}, headers=headers).status_code == 200


def test_offline_tile_cache_and_zero_pytorch_import(tmp_path, monkeypatch):
    subprocess.run([sys.executable, "-B", "-c", """
import sys
import importlib.abc
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoTorch())
import desktop_agent.compositor
import desktop_agent.agent
import run_desktop_agent
assert 'torch' not in sys.modules
"""], check=True, cwd=Path(__file__).resolve().parents[1])

    cache = tmp_path / "tile_cache.bin"
    endpoint = agent.TileClient("http://server", 17, machine_name="OFFLINE", cache_path=cache)
    data = np.full((256, 256, 3), .01, dtype="<f4")

    def available(request, timeout):
        stream = io.BytesIO(data.tobytes() if isinstance(request, str) else b"{}")
        stream.headers = {"X-Timestamp-Min": "2910"}
        return stream

    monkeypatch.setattr(agent, "urlopen", available)
    assert endpoint.get_tile().source == "server"

    def unreachable(request, timeout):
        raise URLError("offline")

    monkeypatch.setattr(agent, "urlopen", unreachable)
    restarted = agent.TileClient("http://server", 17, machine_name="OFFLINE", cache_path=cache)
    fallback = restarted.get_tile()
    assert fallback.source == "cached" and fallback.minute == 2910
    np.testing.assert_array_equal(fallback.residual, data)
    assert agent.TileClient("http://server", 18, machine_name="OFFLINE", cache_path=cache).get_tile() is None
    cache.write_bytes(cache.read_bytes()[:-1])
    assert restarted.cached_tile() is None


@pytest.mark.skipif(sys.platform != "win32", reason="Requires an interactive Windows monitor and GDI")
def test_win32_overlay_lifecycle_and_monitor_enum():
    from desktop_agent.win32_overlay import enumerate_monitors, self_test

    monitors = self_test()
    assert monitors and all(monitor.width > 0 and monitor.height > 0 for monitor in monitors)
    assert enumerate_monitors(primary_only=True) == tuple(monitor for monitor in monitors if monitor.primary)
    assert len(enumerate_monitors(primary_only=True)) == 1
