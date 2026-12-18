"""Phase 11.5 optical edge cases on the frozen encoder and decoder."""
import time

import cv2
import numpy as np
import pytest

from decoder_api.display_fold import fold_display_piecewise
from desktop_agent.compositor import compose_overlay, simulate_dwm_composite
from tests.test_phase10_stealth import PAYLOAD, _desktop, _luminance, _psnr, residual, service


@pytest.fixture(scope="module")
def marked(residual):
    def render(mode):
        clean = _desktop(mode)
        overlay = compose_overlay(residual, 1920, 1200, profile="adaptive", tile_scale=1.,
                                  luminance_grid=_luminance(clean))
        return simulate_dwm_composite(clean, overlay)
    return render


def jpeg(image, quality):
    ok, data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return data.tobytes()


def exact(result):
    assert result["detected"], result["metrics"]
    for key in ("user_id", "machine_id", "timestamp_min"):
        assert result["payload"][key] == getattr(PAYLOAD, key)


def tilt(image, degrees):
    # Pinhole projection of a screen yawed about its vertical axis.
    corners = np.float32([[0, 0], [1919, 0], [1919, 1199], [0, 1199]])
    xy = corners - [959.5, 599.5]
    angle = np.deg2rad(degrees)
    depth = 1 + xy[:, :1] * np.sin(angle) / 4900
    target = np.float32(xy * [np.cos(angle), 1] / depth + [1120, 800])
    room = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target),
                               (2240, 1600), borderValue=(74, 52, 39))
    cv2.ellipse(room, (850, 520), (195, 90), 17, 0, 360, (255, 255, 255), -1)
    return room


def test_bezel_free_heavy_partial_crop_25_to_40_percent(service, marked):
    patch = marked("mixed")[163:1003, 417:1457]
    exact(service.decode_uploaded_image(jpeg(patch, 65)))


def test_extreme_tilt_35_deg_and_sideways_90_deg_exif_stripped(service, marked):
    photo = np.rot90(tilt(marked("mixed"), 35))
    result = service.decode_uploaded_image(jpeg(photo, 94))
    exact(result)
    assert result["metrics"]["applied_rotation_deg"] == 90


def test_severe_glare_half_screen_blinded_piecewise_recovery(service, marked):
    image = marked("dark")
    assert _psnr(_desktop("dark"), image) >= 47.5
    image[:, :864] = 255
    fold = fold_display_piecewise(service.pipeline, image, service.device, rigid_scale=1.)
    assert fold.result.decoded_payload == PAYLOAD


def test_12mp_real_scale_053x_fast_latency(service, marked):
    photo = np.full((3000, 4000, 3), 72, np.uint8)
    photo[368:2632, 189:3812] = cv2.resize(marked("mixed"), (3623, 2264))
    data = jpeg(photo, 92)
    started = time.perf_counter()
    result = service.decode_uploaded_image(data)
    elapsed = time.perf_counter() - started
    exact(result)
    if service.device.type == "cuda":
        assert elapsed < 3.5, elapsed


def test_edge_cases_unmarked_zero_false_positives(service):
    positives = []
    for i in range(25):
        image = _desktop(("mixed", "white", "dark")[i % 3])
        cv2.putText(image, f"Control {i}", (550, 455), 0, 3, (120, 120, 120), 4)
        if i % 5 == 0:
            image = np.rot90(image, 1 if i % 2 else 3)
        elif i % 5 == 1:
            image[:, :800 + i * 10] = 255
        elif i % 5 == 2:
            image = image[149:989, 377:1417]
        elif i % 5 == 3:
            image = tilt(image, 40)
        else:
            image = cv2.resize(image, (848, 530), interpolation=cv2.INTER_AREA)
        if service.decode_uploaded_image(jpeg(image, 32 + i))["detected"]:
            positives.append(i)
    assert positives == []
