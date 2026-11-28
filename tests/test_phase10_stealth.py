"""Desktop adaptation, full-glass recovery, and negative controls."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core_crypto_ecc.payload import StegaPayload, machine_name_to_id
from decoder_api.display_fold import fold_display
from decoder_api.screen_detector import detect_screen_quad
from decoder_api.service import StegaLightService, center_window, read_rgb_image, rectify_screen
from desktop_agent import win32_overlay
from desktop_agent.compositor import (
    ADAPTIVE_DARK_GAIN, DARK_STEALTH_GAINS, OPTICAL_GAIN, _quantize_overlay, _scaled_residual, compose_overlay,
    premultiplied_tile, simulate_dwm_composite,
)
from run_desktop_agent import parse_agent_args


WIDTH, HEIGHT = 1920, 1200
DARK = (11, 16, 22)
PAYLOAD = StegaPayload(4829, machine_name_to_id("BLR-FIN-09"), 2880)
REAL_CAPTURE = Path(__file__).resolve().parents[1] / "artifacts" / "real_captures" / "20261128_141421.jpg"


@pytest.fixture(scope="module")
def service():
    return StegaLightService()


@pytest.fixture(scope="module")
def residual(service):
    encoded = service.generate_tile(PAYLOAD.user_id, PAYLOAD.machine_id, PAYLOAD.timestamp_min)
    return np.frombuffer(encoded.residual, np.float32).reshape(256, 256, 3)


def _psnr(clean, marked):
    delta = (clean.astype(np.float32) - marked) / 255
    return -10 * np.log10(np.square(delta).mean())


def _desktop(mode):
    clean = np.full((HEIGHT, WIDTH, 3), DARK, dtype=np.uint8)
    if mode == "mixed":
        clean[:, WIDTH // 2:] = 255
        clean[88:1050:26, 1040:1840] = 218
        clean[93:1050, 1040:1840:84] = 218
        clean[90:1050:32, 70:550] = (52, 61, 73)
    if mode == "white":
        clean[:] = 255
    return clean


def _luminance(image):
    grid = cv2.resize(image, (32, 18), interpolation=cv2.INTER_AREA)
    return grid @ np.float32([.2126, .7152, .0722]) / 255


def _camera(image, *, seed=93, quality=89, brightness=3.2, spread=(320, 250), shape=(2300, 1650)):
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
    y, x = np.ogrid[:height, :width]
    glare = np.minimum(.99, brightness * np.exp(-(((x * 2300 / width - 1160) / spread[0])**2
                                                  + ((y * 1650 / height - 870) / spread[1])**2)))
    exposure = room + (255 - room) * glare[..., None]
    noise = np.random.default_rng(seed).normal(0, .55, room.shape[:2])[..., None]
    photo = np.clip(np.rint(exposure + noise), 0, 255).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", photo[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality,
                           cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
    assert ok
    return jpeg.tobytes(), normalized.tolist()


def test_bayer_preserves_sub_lsb_first_harmonic_and_premultiplication(residual):
    # Sub-half-byte blue carrier: nearest rounding has no possible vote.
    phase = 2 * np.pi * 17 * np.arange(256) / 256
    tone = np.cos(phase)
    wave = np.zeros((256, 256, 3), dtype=np.float32)
    wave[:, :, 2] = .43 * tone / (255 * OPTICAL_GAIN * ADAPTIVE_DARK_GAIN * DARK_STEALTH_GAINS[2])
    bayer = premultiplied_tile(wave, profile="adaptive", tile_scale=1.)
    rounded = _quantize_overlay(_scaled_residual(wave, 1., 1., "adaptive"), dither=False)
    assert not rounded.any()
    assert np.all(bayer[:, :, :3] <= bayer[:, :, 3:])
    harmonic = 2 * np.mean(bayer[:, :, 0] * tone)
    assert harmonic == pytest.approx(.43 / 2, rel=.12)
    assert not premultiplied_tile(np.zeros_like(wave), profile="adaptive", tile_scale=1.).any()

    planes = _scaled_residual(residual, 1., 1., "adaptive")
    host = np.full((256, 256, 3), DARK, dtype=np.uint8)
    alpha = np.maximum(planes.max(2), 0) + np.maximum(-planes.min(2), 0)
    ideal = (planes + np.maximum(-planes.min(2), 0)[..., None]) * 255 - host * alpha[..., None]
    y, x = np.fft.fftfreq(256) * 256, np.fft.fftfreq(256) * 256
    band = (np.hypot(y[:, None], x) >= 13) & (np.hypot(y[:, None], x) <= 19.5)
    errors = []
    for dither in (False, True):
        pixels = _quantize_overlay(planes, dither=dither)
        marked = simulate_dwm_composite(host, pixels)
        difference = marked.astype(np.float32) - host - ideal
        errors.append(np.sum(np.abs(np.fft.fft2(difference, axes=(0, 1))[band])**2))
        assert 46.5 <= _psnr(host, marked) <= 49
    assert errors[1] < errors[0], errors


@pytest.mark.parametrize("mode", ["dark", "mixed"])
def test_adaptive_display_folds_all_tiles_after_tilt_glare_and_jpeg(service, residual, mode):
    clean = _desktop(mode)
    overlay = compose_overlay(residual, WIDTH, HEIGHT, profile="adaptive", tile_scale=1.,
                              luminance_grid=_luminance(clean))
    marked = simulate_dwm_composite(clean, overlay)
    left_psnr = _psnr(clean[:, :WIDTH // 2], marked[:, :WIDTH // 2])
    right_psnr = _psnr(clean[:, WIDTH // 2:], marked[:, WIDTH // 2:])
    assert left_psnr >= 45.5
    assert right_psnr >= (45.5 if mode == "dark" else 39.5)
    jpeg, corners = _camera(marked)
    rectified = rectify_screen(read_rgb_image(jpeg), corners, (WIDTH, HEIGHT))
    center = service._attempt(center_window(rectified, 512, 512), 1.).result
    full = fold_display(service.pipeline, rectified, service.device)
    assert center.decoded_payload is None
    assert full.result.decoded_payload == PAYLOAD and full.result.ecc_hamming_distance <= 4
    assert full.tiles == 40 and full.tile_equivalents == pytest.approx(35.15625, rel=.02)
    gain_db = 20 * np.log10(full.result.pilot_zscore / center.pilot_zscore)
    assert gain_db >= 5
    print(mode, "PSNR", left_psnr, right_psnr, "center Z", center.pilot_zscore, "full Z", full.result.pilot_zscore,
          "Z ratio dB", gain_db, "HD", full.result.ecc_hamming_distance, "denoising ms", full.denoise_ms)


def test_unmarked_display_fold_rejects_twenty_high_resolution_photos(service):
    verdicts = []
    for index in range(20):
        rng = np.random.default_rng(799 + index)
        image = _desktop(("dark", "mixed", "white")[index % 3])
        for _ in range(28):
            x, y = rng.integers([0, 0], [WIDTH - 250, HEIGHT - 80])
            color = tuple(int(value) for value in rng.integers(18, 245, size=3))
            cv2.putText(image, f"Workspace {rng.integers(1000):03}", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, color, 1, cv2.LINE_AA)
        jpeg, corners = _camera(image, seed=index, quality=71 + index % 4 * 6, brightness=(.1, .4, 1.6, 3.2)[index % 4])
        glass = rectify_screen(read_rgb_image(jpeg), corners, (WIDTH, HEIGHT))
        fold = fold_display(service.pipeline, glass, service.device)
        assert fold.tiles >= 12
        verdicts.append(fold.result.decoded_payload is not None)
    assert sum(verdicts) == 0


def test_live_invisible_capture_enters_the_full_display_path(service):
    if not REAL_CAPTURE.is_file():
        pytest.skip("Local ROG Strix capture is unavailable")
    raw = REAL_CAPTURE.read_bytes()
    detector = detect_screen_quad(read_rgb_image(raw))
    assert detector is not None and detector.target_size == (1920, 1200)
    assert detector.points[1][1] == pytest.approx(.101, abs=.012)
    verdict = service.decode_uploaded_image(raw)
    metrics = verdict["metrics"]["display_fold"]
    assert metrics["raster_size_px"] == (1920, 1200) and metrics["tiles_folded"] >= 32
    assert 30 < metrics["tile_equivalents"] <= 40
    if verdict["detected"]:
        assert verdict["metrics"]["hamming_distance"] <= 20
    else:
        assert verdict["payload"] is None and metrics["hamming_distance"] is None
    print("real replay", verdict["detected"], verdict["metrics"])


def test_adaptive_default_and_secure_desktop_fallback(tmp_path, monkeypatch, residual):
    _, settings = parse_agent_args([], config_dir=tmp_path)
    assert (settings.profile, settings.tile_scale, settings.strength) == ("adaptive", 1., 1.)
    for profile in ("standard", "stealth", "dark-stealth"):
        _, explicit = parse_agent_args(["--profile", profile, "--tile-scale", "2"], config_dir=tmp_path)
        assert explicit.profile == profile.replace("-", "_") and explicit.tile_scale == 2.

    # Failure to open the input desktop must exit before acquiring a DC.
    api = SimpleNamespace(user=SimpleNamespace(OpenInputDesktop=lambda *_args: None))
    monkeypatch.setattr(win32_overlay, "win32", lambda: api)
    monitor = win32_overlay.Monitor(1, -1920, 0, WIDTH, HEIGHT, True)
    grid = win32_overlay.sample_screen_luminance_grid(monitor)
    assert grid is None
    supplied = compose_overlay(residual, 256, 256, profile="adaptive", tile_scale=1., luminance_grid=grid)
    expected = premultiplied_tile(residual, profile="adaptive", tile_scale=1.)
    np.testing.assert_array_equal(supplied, expected)
