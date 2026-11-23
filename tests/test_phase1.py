"""Objective Phase 1 checks; decoder never receives expected bits or crops."""

from datetime import datetime, timedelta
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest
from reedsolo import RSCodec
from scipy import fft

from core_crypto_ecc.payload import (
    IST, UTC, StegaPayload, crc8, machine_name_to_id,
    timestamp_min_from_datetime, timestamp_min_to_datetime,
    encode_payload_to_bits, decode_bits_to_payload,
)
from core_crypto_ecc.optical_dsss import (
    TILE_SIZE, apply_watermark_to_screen, decode_screen_capture,
    generate_watermark_tile, get_optical_basis, estimate_capture_geometry,
)
from tests.synthetic_dashboard import render_dashboard

PAYLOAD = StegaPayload(4829, machine_name_to_id("BLR-FIN-09"), 31415)
METRICS: list[dict] = []


def psnr(original: np.ndarray, modified: np.ndarray) -> float:
    mse = np.mean((original.astype(np.float64) - modified.astype(np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / mse)) if mse else float("inf")


def whatsapp(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
    output = io.BytesIO()
    Image.fromarray(blurred).save(output, format="JPEG", quality=60, subsampling=2)
    output.seek(0)
    return np.asarray(Image.open(output).convert("RGB"))


def test_payload_ecc_roundtrip() -> None:
    rng = np.random.default_rng(42)
    assert crc8(b"123456789") == 0xF4
    assert machine_name_to_id("123456789") == 0x29B1
    assert StegaPayload(0x123456, 0x789A, 0xBCDE).to_bytes()[:7] == bytes.fromhex("123456789abcde")
    for _ in range(40):
        payload = StegaPayload(int(rng.integers(1 << 24)), int(rng.integers(1 << 16)), int(rng.integers(1 << 16)))
        bits = encode_payload_to_bits(payload)
        assert bits.shape == (128,) and bits.dtype == np.uint8
        assert len(payload.to_bytes()) == 8
        assert decode_bits_to_payload(bits) == payload
        assert StegaPayload.from_bytes(payload.to_bytes()) == payload
        # A 25-bit burst confined to four bytes is within the RS guarantee.
        byte_indices = rng.choice(16, 4, replace=False)
        available = (byte_indices[:, None] * 8 + np.arange(8)).ravel()
        for flip_count in (1, 8, 16, 25, 32):
            corrupted = bits.copy()
            corrupted[rng.choice(available, flip_count, replace=False)] ^= 1
            assert decode_bits_to_payload(corrupted) == payload
    # RS-valid codeword with a wrong CRC must still be rejected.
    raw = bytearray(PAYLOAD.to_bytes())
    raw[-1] ^= 1
    invalid_crc = np.unpackbits(np.frombuffer(bytes(RSCodec(8).encode(raw)), dtype=np.uint8))
    assert decode_bits_to_payload(invalid_crc) is None
    for _ in range(256):
        assert decode_bits_to_payload(rng.integers(0, 2, 128, dtype=np.uint8)) is None


def test_scattered_25_bit_errors_are_not_guaranteed() -> None:
    # This explicitly tests the requested random-bit scenario without claiming
    # an impossible RS(16,8) guarantee or constraining it to favorable seeds.
    rng = np.random.default_rng(2026)
    failures = 0
    for _ in range(32):
        bits = encode_payload_to_bits(PAYLOAD)
        bits[rng.choice(128, 25, replace=False)] ^= 1
        failures += decode_bits_to_payload(bits) != PAYLOAD
    assert failures > 0


def test_soft_confidence_erasures() -> None:
    bits = encode_payload_to_bits(PAYLOAD)
    confidence = np.ones(128)
    for byte in [0, 2, 4, 6, 8, 10, 12, 14]:
        bits[byte * 8] ^= 1
        confidence[byte * 8] = 0.01
    assert decode_bits_to_payload(bits, confidence) == PAYLOAD


@pytest.mark.parametrize("field,value,error", [
    ("user_id", -1, ValueError), ("user_id", 1 << 24, ValueError),
    ("machine_id", 65536, ValueError), ("timestamp_min", 65536, ValueError),
    ("user_id", True, TypeError), ("machine_id", 1.2, TypeError),
])
def test_payload_validation(field: str, value: int, error: type) -> None:
    values = dict(user_id=0, machine_id=0, timestamp_min=0)
    values[field] = value
    with pytest.raises(error):
        StegaPayload(**values)


def test_timestamp_helpers() -> None:
    reference = datetime(2026, 11, 12, 9, 12, 37, tzinfo=UTC)
    encoded = timestamp_min_from_datetime(reference)
    assert timestamp_min_from_datetime(reference.astimezone(IST)) == encoded
    assert timestamp_min_to_datetime(encoded, reference) == reference.replace(second=0)
    assert timestamp_min_to_datetime(encoded, reference, IST).hour == 14
    assert timestamp_min_to_datetime(0, datetime(1970, 1, 1, tzinfo=UTC) + timedelta(minutes=65535)) == (
        datetime(1970, 1, 1, tzinfo=UTC) + timedelta(minutes=65536))
    assert 0 <= timestamp_min_from_datetime() < 65536
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    assert timestamp_min_to_datetime(0, epoch + timedelta(minutes=32768)) == epoch
    assert timestamp_min_to_datetime(0, epoch + timedelta(minutes=32768, seconds=1)) == (
        epoch + timedelta(minutes=65536))
    with pytest.raises(ValueError):
        timestamp_min_from_datetime(datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        timestamp_min_to_datetime(0, datetime(2026, 1, 1))


def test_carrier_orthogonality_band_and_tile() -> None:
    basis = get_optical_basis()
    flat = basis.carriers.reshape(128, -1)
    np.testing.assert_allclose(flat @ flat.T / TILE_SIZE ** 2, np.eye(128), atol=2e-6)
    np.testing.assert_allclose(np.mean(basis.carriers, axis=(1, 2)), 0, atol=1e-7)
    for pattern in [*basis.carriers, basis.pilot, basis.synchronization_template]:
        energy = np.abs(fft.fft2(pattern)) ** 2
        assert energy[~basis.band_mask].sum() / energy.sum() < 1e-12
    assert abs(float(np.mean(basis.carriers[0] * basis.pilot))) < 1e-7
    tile = generate_watermark_tile(PAYLOAD)
    assert tile.shape == (256, 256, 3) and tile.dtype == np.float32
    assert np.max(np.abs(tile)) <= 6.0
    energy = np.abs(fft.fft2(tile[..., 2])) ** 2
    assert energy[~basis.band_mask].sum() / energy.sum() < 1e-12
    # Tone reservation must preserve every data coefficient, not merely the
    # original carriers' orthogonality.
    coefficients = flat @ tile[..., 2].ravel() / TILE_SIZE ** 2
    symbols = encode_payload_to_bits(PAYLOAD).astype(float) * 2 - 1
    np.testing.assert_allclose(coefficients / symbols, np.mean(coefficients / symbols), rtol=2e-5)
    np.testing.assert_array_equal(tile, generate_watermark_tile(PAYLOAD))
    assert np.std(tile @ np.array([0.299, 0.587, 0.114])) > 0
    screen = np.full((259, 517, 3), 128, dtype=np.uint8)
    marked = apply_watermark_to_screen(screen, PAYLOAD)
    np.testing.assert_array_equal(marked[:3, :5], marked[256:259, 512:517])
    assert np.max(np.abs(marked.astype(int) - screen)) <= 6


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_clean_screen_recovery(dark: bool) -> None:
    screen = render_dashboard(dark)
    marked = apply_watermark_to_screen(screen, PAYLOAD, max_delta=6.0)
    quality = psnr(screen, marked)
    result = decode_screen_capture(marked)
    ber = float(np.mean(result.hard_bits != encode_payload_to_bits(PAYLOAD)))
    METRICS.append(dict(scenario=f"clean_{'dark' if dark else 'light'}", psnr_db=quality,
                        ber=ber, snr_db=result.snr_db, confidence=result.confidence_score,
                        pilot_zscore=result.pilot_zscore))
    assert quality > 38
    assert result.decoded_payload == PAYLOAD
    assert ber == 0.0
    assert result.bit_error_rate == 0.0


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
@pytest.mark.parametrize("seed", [4, 19, 73, 148, 256])
def test_whatsapp_and_crop_survival(dark: bool, seed: int) -> None:
    screen = render_dashboard(dark)
    marked = apply_watermark_to_screen(screen, PAYLOAD, max_delta=6.0)
    rng = np.random.default_rng(seed)
    x, y = int(rng.integers(0, 961)), int(rng.integers(0, 541))
    crop = marked[y:y + 540, x:x + 960]
    assert crop.shape == (540, 960, 3)
    result = decode_screen_capture(whatsapp(crop))
    ber = float(np.mean(result.hard_bits != encode_payload_to_bits(PAYLOAD)))
    METRICS.append(dict(scenario=f"whatsapp_{'dark' if dark else 'light'}_{seed}",
                        crop_xy=[x, y], ber=ber, snr_db=result.snr_db,
                        confidence=result.confidence_score, pilot_zscore=result.pilot_zscore))
    assert result.decoded_payload == PAYLOAD, (x, y, result)
    assert result.bit_error_rate == ber


def test_no_watermark_rejected() -> None:
    rng = np.random.default_rng(91)
    for image in [render_dashboard(), render_dashboard(True), np.full((540, 960, 3), 128, dtype=np.uint8),
                  rng.integers(0, 256, (540, 960, 3), dtype=np.uint8)]:
        assert decode_screen_capture(image).decoded_payload is None


@pytest.mark.parametrize("scale,angle", [(0.9, 4.0), (1.15, -7.0), (0.8, 12.0), (1.0, 180.0)])
def test_scale_rotation_acquisition(scale: float, angle: float) -> None:
    marked = apply_watermark_to_screen(render_dashboard(), PAYLOAD)
    matrix = cv2.getRotationMatrix2D((960, 540), angle, scale)
    transformed = cv2.warpAffine(marked, matrix, (1920, 1080), flags=cv2.INTER_CUBIC,
                                 borderValue=(128, 128, 128))[200:900, 400:1500]
    geometry = estimate_capture_geometry(transformed)
    assert geometry is not None
    assert abs(geometry.scale - scale) < 0.005
    result = decode_screen_capture(transformed)
    assert result.decoded_payload == PAYLOAD
    assert abs(result.scale - scale) < 0.005
    assert abs((result.rotation_deg - angle + 180) % 360 - 180) < 0.15


@pytest.mark.parametrize("seed", [10, 20, 30, 40, 50, 60, 70, 80])
def test_unseen_payloads_and_crop_phases(seed: int) -> None:
    rng = np.random.default_rng(seed)
    payload = StegaPayload(int(rng.integers(1 << 24)), int(rng.integers(1 << 16)), int(rng.integers(1 << 16)))
    marked = apply_watermark_to_screen(render_dashboard(dark=bool(seed % 3)), payload)
    x, y = int(rng.integers(0, 961)), int(rng.integers(0, 541))
    clean = decode_screen_capture(marked[y:y + 540, x:x + 960])
    assert clean.decoded_payload == payload
    assert clean.phase_offset == (x % 256, y % 256)
    damaged = decode_screen_capture(whatsapp(marked[y:y + 540, x:x + 960]))
    assert damaged.decoded_payload == payload
    METRICS.append(dict(scenario=f"unseen_payload_{seed}", crop_xy=[x, y],
                        ber=float(np.mean(damaged.hard_bits != encode_payload_to_bits(payload))),
                        snr_db=damaged.snr_db, confidence=damaged.confidence_score))


@pytest.mark.parametrize("bits,confidences", [
    (np.zeros(127), None), (np.full(128, 2), None),
    (np.zeros(128), np.zeros(127)), (np.zeros(128), np.full(128, np.nan)),
])
def test_malformed_bit_inputs(bits: np.ndarray, confidences: np.ndarray | None) -> None:
    with pytest.raises(ValueError):
        decode_bits_to_payload(bits, confidences)


def test_optical_limits_and_invalid_images() -> None:
    for strength in [-1, 256, float("nan")]:
        with pytest.raises(ValueError):
            generate_watermark_tile(PAYLOAD, max_delta=strength)
    assert np.count_nonzero(generate_watermark_tile(PAYLOAD, strength=0)) == 0
    assert np.max(np.abs(generate_watermark_tile(PAYLOAD, strength=15))) <= 15
    for image in [np.zeros((32, 32)), np.zeros((0, 32, 3)), np.full((32, 32, 3), 256)]:
        with pytest.raises(ValueError):
            decode_screen_capture(image)
    for level in [0, 255]:
        screen = np.full((257, 519, 3), level, dtype=np.uint8)
        marked = apply_watermark_to_screen(screen, PAYLOAD)
        assert marked.dtype == np.uint8 and marked.min() >= 0 and marked.max() <= 255
        assert np.max(np.abs(marked.astype(int) - screen)) <= 6


def teardown_module() -> None:
    folder = Path(__file__).resolve().parents[1] / "artifacts"
    folder.mkdir(exist_ok=True)
    (folder / "phase1_metrics.json").write_text(json.dumps(METRICS, indent=2), encoding="utf-8")
