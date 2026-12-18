"""Regression tests for periodic Excel/UI axis-gridline suppression in display_fold."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from core_crypto_ecc.payload import StegaPayload, machine_name_to_id
from decoder_api.display_fold import _suppress_ui_axes, fold_display, fold_display_piecewise
from decoder_api.service import StegaLightService, read_rgb_image, rectify_screen
from desktop_agent.compositor import compose_overlay, simulate_dwm_composite

WIDTH, HEIGHT = 1920, 1200
PAYLOAD = StegaPayload(4829, machine_name_to_id("BLR-FIN-09"), 2880)
REAL_EXCEL_CAPTURE = Path("artifacts/real_captures/casual_excel_portrait.jpeg")

# Measured monitor bezel corners on the 1200x1600 casual_excel_portrait.jpeg capture.
MANUAL_EXCEL_QUAD = [
    [94.7426 / 1199.0, 421.6687 / 1599.0],
    [1102.7631 / 1199.0, 466.0216 / 1599.0],
    [1077.1761 / 1199.0, 1022.2570 / 1599.0],
    [122.8815 / 1199.0, 1068.5403 / 1599.0],
]


@pytest.fixture(scope="module")
def service() -> StegaLightService:
    return StegaLightService()


def _high_contrast_excel_desktop() -> np.ndarray:
    """Render a crisp 1920x1200 white Excel sheet with 20 px row and 64 px col gridlines."""
    image = Image.new("RGB", (WIDTH, HEIGHT), (252, 252, 253))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 165), fill=(48, 52, 58))
    draw.rectangle((0, HEIGHT - 60, WIDTH, HEIGHT), fill=(32, 36, 42))
    draw.rectangle((0, 165, 52, HEIGHT - 60), fill=(235, 238, 240))
    draw.rectangle((0, 165, WIDTH, 190), fill=(235, 238, 240))
    for y in range(190, HEIGHT - 60, 20):
        draw.line((0, y, WIDTH, y), fill=(95, 102, 110), width=1)
    for x in range(52, WIDTH, 64):
        draw.line((x, 165, x, HEIGHT - 60), fill=(95, 102, 110), width=1)
    for r_idx, y in enumerate(range(193, HEIGHT - 70, 40)):
        for c_idx, x in enumerate(range(60, WIDTH - 80, 128)):
            if (r_idx + c_idx) % 3 == 0:
                draw.text((x, y), f"{(r_idx * 137 + c_idx * 41) % 9999}", fill=(24, 26, 30))
    return np.asarray(image)


def _portrait_excel_photo(
    screen: np.ndarray,
    *,
    k1: float = -0.02,
    blur: float = 0.55,
    quality: int = 78,
    seed: int = 42,
) -> tuple[bytes, list[list[float]]]:
    """Render a dim-room vertical portrait capture of a laptop display with barrel warp."""
    yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    nx = (xx - (WIDTH - 1) / 2) / ((WIDTH - 1) / 2)
    ny = (yy - (HEIGHT - 1) / 2) / ((HEIGHT - 1) / 2)
    fac = 1.0 + k1 * (nx * nx + ny * ny)
    dist = cv2.remap(
        screen,
        (nx * fac * ((WIDTH - 1) / 2) + (WIDTH - 1) / 2).astype(np.float32),
        (ny * fac * ((HEIGHT - 1) / 2) + (HEIGHT - 1) / 2).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    dist = np.clip(dist.astype(np.float32) * 0.90, 0, 255).astype(np.uint8)
    room = np.full((1600, 1200, 3), (36, 34, 28), dtype=np.uint8)
    quad = np.float32([[95, 422], [1103, 466], [1077, 1022], [123, 1069]])
    bezel = np.rint(quad.mean(0) + (quad - quad.mean(0)) * 1.035).astype(np.int32)
    cv2.fillConvexPoly(room, bezel, (12, 14, 16))
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]]),
        quad,
    )
    cv2.warpPerspective(dist, transform, (1200, 1600), dst=room, borderMode=cv2.BORDER_TRANSPARENT)
    room = cv2.GaussianBlur(room, (0, 0), blur)
    noisy = np.clip(np.rint(room + np.random.default_rng(seed).normal(0, 1.0, room.shape)), 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(
        ".jpg",
        noisy[:, :, ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420],
    )
    assert ok
    return encoded.tobytes(), (quad / [1199.0, 1599.0]).tolist()


def test_suppress_ui_axes_attenuates_gridlines_and_preserves_off_axis_carriers():
    yy, xx = torch.meshgrid(torch.arange(256, dtype=torch.float32), torch.arange(256, dtype=torch.float32), indexing="ij")
    diag_carrier = 0.12 * torch.cos(2 * np.pi * (11 * xx + 12 * yy) / 256.0)
    grid_rows = 1.2 * torch.cos(2 * np.pi * 13 * yy / 256.0)
    grid_cols = 1.0 * torch.cos(2 * np.pi * 16 * xx / 256.0)
    noise = 0.02 * torch.sin(2 * np.pi * (7 * xx - 15 * yy) / 256.0)
    field = (diag_carrier + grid_rows + grid_cols + noise)[None, None]

    base_spec = torch.fft.fft2(field)
    soft_field, excess = _suppress_ui_axes(field, hard=False)
    hard_field, _ = _suppress_ui_axes(field, hard=True)
    soft_spec = torch.fft.fft2(soft_field)
    hard_spec = torch.fft.fft2(hard_field)

    assert excess >= 4.0
    assert abs(soft_spec[0, 0, 12, 11] - base_spec[0, 0, 12, 11]) < 1e-5 * base_spec[0, 0, 12, 11].abs()
    assert abs(hard_spec[0, 0, 12, 11] - base_spec[0, 0, 12, 11]) < 1e-5 * base_spec[0, 0, 12, 11].abs()
    assert soft_spec[0, 0, 13, 0].abs() < base_spec[0, 0, 13, 0].abs() * 0.25
    assert hard_spec[0, 0, 13, 0].abs() < 1e-3
    assert hard_spec[0, 0, 0, 16].abs() < 1e-3


def test_synthetic_20px_excel_portrait_recovery_and_zero_false_positives(service: StegaLightService):
    clean = _high_contrast_excel_desktop()
    encoded = service.generate_tile(PAYLOAD.user_id, PAYLOAD.machine_id, PAYLOAD.timestamp_min)
    residual = np.frombuffer(encoded.residual, dtype="<f4").reshape(256, 256, 3)
    luma_grid = cv2.resize(clean, (32, 18), interpolation=cv2.INTER_AREA) @ np.float32([0.2126, 0.7152, 0.0722]) / 255.0
    marked = simulate_dwm_composite(
        clean,
        compose_overlay(residual, WIDTH, HEIGHT, profile="adaptive", tile_scale=1.0, luminance_grid=luma_grid),
    )

    marked_jpg, quad = _portrait_excel_photo(marked, k1=-0.02, blur=0.55, quality=78, seed=42)
    rect_marked = rectify_screen(read_rgb_image(marked_jpg), quad_points=quad, target_size=(1024, 640))
    piecewise_marked = fold_display_piecewise(service.pipeline, rect_marked, service.device)
    assert piecewise_marked is not None
    assert piecewise_marked.result.decoded_payload == PAYLOAD
    assert piecewise_marked.result.ecc_hamming_distance is not None
    assert piecewise_marked.result.ecc_hamming_distance <= 20

    marked_verdict = service.decode_uploaded_image(marked_jpg, quad_points=quad)
    assert marked_verdict["detected"] is True
    assert marked_verdict["payload"]["user_id"] == PAYLOAD.user_id
    assert marked_verdict["payload"]["machine_id"] == PAYLOAD.machine_id
    assert marked_verdict["payload"]["timestamp_min"] == PAYLOAD.timestamp_min
    assert marked_verdict["metrics"]["hamming_distance"] <= 20

    for k1, seed in ((-0.02, 99), (-0.03, 101)):
        unmarked_jpg, _ = _portrait_excel_photo(clean, k1=k1, blur=0.55, quality=78, seed=seed)
        unmarked_rgb = read_rgb_image(unmarked_jpg)
        for target_size in ((1024, 640), (1920, 1200)):
            rect_unmarked = rectify_screen(unmarked_rgb, quad_points=quad, target_size=target_size)
            rigid = fold_display(service.pipeline, rect_unmarked, service.device)
            pw = fold_display_piecewise(service.pipeline, rect_unmarked, service.device, rigid_scale=rigid.scale)
            assert rigid.result.decoded_payload is None
            assert pw is not None and pw.result.decoded_payload is None

        unmarked_verdict = service.decode_uploaded_image(unmarked_jpg, quad_points=quad)
        assert unmarked_verdict["detected"] is False
        assert unmarked_verdict["payload"] is None
        df = unmarked_verdict["metrics"]["display_fold"]
        assert df is not None and df["hamming_distance"] is None


def test_real_casual_excel_portrait_suppresses_axis_inflation(service: StegaLightService):
    if REAL_EXCEL_CAPTURE.is_file():
        raw = REAL_EXCEL_CAPTURE.read_bytes()
        auto_verdict = service.decode_uploaded_image(raw)
        assert auto_verdict["detected"] is False
        assert auto_verdict["payload"] is None
        assert auto_verdict["metrics"]["display_fold"] is not None
        assert auto_verdict["metrics"]["display_fold"]["in_band_ratio"] < 1.0

        manual_verdict = service.decode_uploaded_image(raw, quad_points=MANUAL_EXCEL_QUAD)
        assert manual_verdict["detected"] is False
        assert manual_verdict["payload"] is None
        assert manual_verdict["metrics"]["display_fold"] is not None
        assert manual_verdict["metrics"]["display_fold"]["in_band_ratio"] < 1.0
