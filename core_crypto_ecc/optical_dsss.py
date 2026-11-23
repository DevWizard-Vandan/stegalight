"""Phase 1 periodic mid-frequency DSSS optical modem.

All data carriers have disjoint conjugate Fourier supports: orthogonality is exact
(up to float32 roundoff), and every wavelength is strictly in (6, 20) pixels.
The same periodic basis is used for embedding, pilot alignment and decoding.
This is a deterministic prototype, not a guarantee for arbitrary camera scenes.
Images passed to this module are RGB, never OpenCV's default BGR.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
from scipy import fft, ndimage

from .payload import StegaPayload, decode_bits_to_payload, encode_payload_to_bits

TILE_SIZE = 256
BIT_COUNT = 128
SEED = 42
# Blue-yellow [-.5, -.5, 1] plus secondary achromatic [.7, .7, .7].
# Normalization makes strength a strict per-channel RGB bound in 0..255 units.
RGB_DIRECTION = np.array([0.2, 0.2, 1.7], dtype=np.float32) / 1.7
SYNC_FREQUENCIES = ((21, 7), (-9, 27))  # (kx, ky), plus their conjugates


@dataclass(frozen=True)
class OpticalBasis:
    carriers: np.ndarray
    pilot: np.ndarray
    synchronization_template: np.ndarray
    band_mask: np.ndarray
    noise_mask: np.ndarray


@dataclass(frozen=True)
class DecodeResult:
    """Decode diagnostics; confidence is heuristic, not a probability.

    bit_error_rate is pre-ECC disagreement with a recovered codeword, or None
    on failure. snr_db estimates per-bit correlation SNR from reserved modes.
    phase_offset is relative to the rectified image when geometry is applied.
    """

    decoded_payload: Optional[StegaPayload]
    bit_error_rate: Optional[float]
    confidence_score: float
    snr_db: float
    hard_bits: np.ndarray
    bit_confidences: np.ndarray
    phase_offset: tuple[int, int]  # source tile origin (dx, dy), modulo 256
    pilot_zscore: float
    scale: float = 1.0
    rotation_deg: float = 0.0


@dataclass(frozen=True)
class CaptureGeometry:
    """Observed screen scale and OpenCV-positive rotation in capture pixels."""

    scale: float
    rotation_deg: float
    peak_score: float


def _pattern(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.complex64)
    # Equal spectral magnitudes avoid carriers dominated by one frequency.
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, len(points)))
    yy, xx = points.T
    spectrum[yy % TILE_SIZE, xx % TILE_SIZE] = phases
    spectrum[-yy % TILE_SIZE, -xx % TILE_SIZE] = phases.conj()
    pattern = fft.ifft2(spectrum).real.astype(np.float32)
    pattern /= np.sqrt(np.mean(pattern ** 2))
    return pattern


@lru_cache(maxsize=1)
def get_optical_basis() -> OpticalBasis:
    """Build immutable, seeded orthogonal RMS-one carriers and a pilot."""
    n = TILE_SIZE
    freq = fft.fftfreq(n) * n
    yy, xx = np.meshgrid(freq, freq, indexing="ij")
    radius = np.hypot(xx, yy)
    band = (radius > n / 20) & (radius < n / 6)
    # Favor the longer wavelengths for the data. Unused mid-band degrees of
    # freedom are reserved for peak reduction, still strictly within (6,20).
    data_band = band & (radius < 30)
    half = (yy > 0) | ((yy == 0) & (xx > 0))
    sync_set = {(ky, kx) for kx, ky in SYNC_FREQUENCIES}
    points = np.array([(int(y), int(x)) for y, x in zip(yy[data_band & half], xx[data_band & half])
                       if (int(y), int(x)) not in sync_set])
    rng = np.random.default_rng(SEED)
    rng.shuffle(points)
    pilot_points, noise_points = points[:96], points[96:160]
    data_points = points[160:]
    per_bit = len(data_points) // BIT_COUNT
    carriers = np.stack([_pattern(data_points[i * per_bit:(i + 1) * per_bit], rng)
                         for i in range(BIT_COUNT)])
    pilot = _pattern(pilot_points, rng)
    y, x = np.indices((n, n))
    sync = sum(np.cos(2 * np.pi * (kx * x + ky * y) / n)
               for kx, ky in SYNC_FREQUENCIES).astype(np.float32)
    noise_mask = np.zeros((n, n), dtype=bool)
    ny, nx = noise_points.T
    noise_mask[ny % n, nx % n] = True
    noise_mask[-ny % n, -nx % n] = True
    for array in (carriers, pilot, sync, band, noise_mask):
        array.setflags(write=False)
    return OpticalBasis(carriers, pilot, sync, band, noise_mask)


@lru_cache(maxsize=1)
def _protected_spectra() -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    basis = get_optical_basis()
    protected = []
    for pattern in (*basis.carriers, basis.pilot):
        spectrum = fft.fft2(pattern).ravel()
        indices = np.flatnonzero(np.abs(spectrum) > 1)
        protected.append((indices, spectrum[indices]))
    return tuple(protected)


@lru_cache(maxsize=16)
def _unit_wave(payload: StegaPayload) -> np.ndarray:
    basis = get_optical_basis()
    symbols = encode_payload_to_bits(payload).astype(np.float32) * 2 - 1
    wave = np.einsum("i,iyx->yx", symbols, basis.carriers, optimize=True) / np.sqrt(BIT_COUNT)
    wave += 0.7 * basis.pilot + 0.45 * basis.synchronization_template
    # Tone reservation: reduce rare large peaks using only the nullspace of
    # the data, pilot, synchronization and noise-measurement subspaces. Unlike
    # clipping/tanh, every added frequency remains in the specified band and
    # every encoded coefficient is preserved. This lets weak luminance energy
    # cross JPEG's quantization threshold without exceeding max_delta.
    reservation_band = basis.band_mask & ~basis.noise_mask
    reservation_band = reservation_band.copy()
    for kx, ky in SYNC_FREQUENCIES:
        reservation_band[ky % TILE_SIZE, kx % TILE_SIZE] = False
        reservation_band[-ky % TILE_SIZE, -kx % TILE_SIZE] = False
    protected = _protected_spectra()
    for _ in range(180):
        excess = wave - np.clip(wave, -2.2, 2.2)
        correction = (fft.fft2(excess) * reservation_band).ravel()
        for indices, weights in protected:
            correction[indices] -= weights * (
                np.vdot(weights, correction[indices]) / np.vdot(weights, weights))
        wave -= 0.95 * fft.ifft2(correction.reshape(TILE_SIZE, TILE_SIZE)).real
    wave = (wave / np.max(np.abs(wave))).astype(np.float32)
    wave.setflags(write=False)
    return wave


def generate_watermark_tile(
    payload: StegaPayload, max_delta: float = 6.0, *, strength: Optional[float] = None,
) -> np.ndarray:
    """Return a seamless (256,256,3) float32 tile bounded by ±max_delta.

    `strength` is an alias for max_delta, in pixel levels out of 255, not an
    opacity. Peak normalization avoids payload-dependent clipping distortion.
    """
    if strength is not None:
        max_delta = strength
    if not np.isfinite(max_delta) or not 0 <= max_delta <= 255:
        raise ValueError("max_delta must be finite and between 0 and 255")
    wave = _unit_wave(payload)
    return (wave[..., None] * RGB_DIRECTION * np.float32(max_delta)).astype(np.float32)


def _validate_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("image must be a nonempty HxWx3 RGB array")
    if not np.isfinite(image).all() or np.min(image) < 0 or np.max(image) > 255:
        raise ValueError("image values must be finite in [0,255]")
    return image


def apply_watermark_to_screen(
    screen: np.ndarray, payload: StegaPayload, max_delta: float = 6.0,
    *, strength: Optional[float] = None,
) -> np.ndarray:
    """Tile the residual across arbitrary RGB dimensions, round, and clip."""
    screen = _validate_image(screen)
    tile = generate_watermark_tile(payload, max_delta, strength=strength)
    h, w = screen.shape[:2]
    residual = tile[np.arange(h)[:, None] % TILE_SIZE, np.arange(w)[None, :] % TILE_SIZE]
    return np.clip(np.rint(screen.astype(np.float32) + residual), 0, 255).astype(np.uint8)


def _fold(image: np.ndarray) -> np.ndarray:
    """Average complete and partial tiles without discarding edge pixels."""
    n = TILE_SIZE
    total = np.zeros((n, n), dtype=np.float64)
    count = np.zeros((n, n), dtype=np.float64)
    for y in range(0, image.shape[0], n):
        for x in range(0, image.shape[1], n):
            block = image[y:y + n, x:x + n]
            h, w = block.shape
            total[:h, :w] += block
            count[:h, :w] += 1
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0).astype(np.float32)


def _extract_channel(image: np.ndarray, luminance: bool = False) -> np.ndarray:
    rgb = image.astype(np.float32)
    if luminance:
        channel = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    else:
        channel = rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1])
    high_pass = channel - cv2.GaussianBlur(channel, (0, 0), 3.0)
    # A high-pass alone amplifies text edges. Local contrast weighting removes
    # that host interference while retaining quiet UI surfaces and watermark.
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean = cv2.GaussianBlur(luma, (0, 0), 3.0)
    variance = np.maximum(cv2.GaussianBlur(luma * luma, (0, 0), 3.0) - mean * mean, 0)
    return high_pass / (1 + variance / 25) ** 3


def _decode_aligned(image: np.ndarray, luminance: bool = False) -> DecodeResult:
    basis = get_optical_basis()
    folded = _fold(_extract_channel(image, luminance))
    spectrum = fft.fft2(folded) * basis.band_mask
    correlation = fft.ifft2(spectrum * np.conj(fft.fft2(basis.pilot))).real
    py, px = np.unravel_index(np.argmax(correlation), correlation.shape)
    spread = float(np.std(correlation))
    pilot_z = float(correlation[py, px] / max(spread, 1e-12))
    aligned = np.roll(fft.ifft2(spectrum).real, (-int(py), -int(px)), axis=(0, 1))
    soft = np.einsum("iyx,yx->i", basis.carriers, aligned, optimize=True) / TILE_SIZE ** 2
    hard = (soft > 0).astype(np.uint8)
    # Unoccupied band frequencies estimate host/codec interference, not pilot
    # or data energy. Parseval gives the variance of a carrier coefficient.
    noise_power = float(np.mean(np.abs(spectrum[basis.noise_mask]) ** 2))
    noise_sigma = np.sqrt(max(noise_power, 1e-20)) / TILE_SIZE ** 2
    signal_power = max(float(np.mean(soft ** 2)) - noise_sigma ** 2, 1e-20)
    snr_db = float(10 * np.log10(signal_power / max(noise_sigma ** 2, 1e-20)))
    reliability = (soft / max(noise_sigma, 1e-10)).astype(np.float32)
    payload = decode_bits_to_payload(hard, reliability) if pilot_z >= 7.0 else None
    # Without a reference payload, this is disagreement with the recovered RS
    # codeword (pre-ECC BER estimate), never a ground-truth BER measurement.
    ber = float(np.mean(hard != encode_payload_to_bits(payload))) if payload else None
    confidence = float(np.mean(1 - np.exp(-0.5 * np.minimum(np.abs(reliability), 12) ** 2)))
    if payload is None:
        confidence = 0.0
    return DecodeResult(payload, ber, confidence, snr_db, hard, reliability,
                        ((-int(px)) % TILE_SIZE, (-int(py)) % TILE_SIZE), pilot_z)


def _geometry_candidates(image: np.ndarray) -> list[CaptureGeometry]:
    """Acquire conjugate sync peak pairs using a windowed 2D spectrum.

    Two non-collinear vectors constrain an isotropic scale and rotation.
    Conjugate peaks leave a 180-degree ambiguity; the known pilot and CRC
    disambiguate the candidate orientations in decode_screen_capture.
    """
    h, w = image.shape[:2]
    if min(h, w) < TILE_SIZE:
        return []
    candidates: list[CaptureGeometry] = []
    base = np.array([complex(kx, ky) / TILE_SIZE for kx, ky in SYNC_FREQUENCIES])
    for luminance in (False, True):
        channel = _extract_channel(image, luminance)
        window = np.hanning(h)[:, None] * np.hanning(w)[None, :]
        magnitude = np.abs(fft.fftshift(fft.fft2(channel * window)))
        fy, fx = fft.fftshift(fft.fftfreq(h)), fft.fftshift(fft.fftfreq(w))
        radius = np.hypot(fy[:, None], fx[None, :])
        allowed = (radius > 0.025) & (radius < 0.24)
        # Local spectral contrast keeps large UI bars and table lines from
        # crowding out the narrow synchronization peaks.
        background = ndimage.gaussian_filter(magnitude, 4.0) + 1e-6
        contrast = magnitude / background
        maxima = (magnitude == ndimage.maximum_filter(magnitude, size=5)) & allowed
        locations = np.argwhere(maxima)
        if not len(locations):
            continue
        scores = contrast[locations[:, 0], locations[:, 1]]
        locations = locations[np.argsort(scores)[-80:]]
        peaks: list[complex] = []
        strengths: list[float] = []
        for y, x in locations:
            if not (1 <= y < h - 1 and 1 <= x < w - 1):
                continue
            # Log-parabolic Hann-peak interpolation gives sub-bin accuracy.
            patch = np.log(np.maximum(magnitude[y - 1:y + 2, x - 1:x + 2], 1e-10))
            dy = float(np.clip(0.5 * (patch[0, 1] - patch[2, 1]) /
                                  min(patch[0, 1] - 2 * patch[1, 1] + patch[2, 1], -1e-10), -0.5, 0.5))
            dx = float(np.clip(0.5 * (patch[1, 0] - patch[1, 2]) /
                                  min(patch[1, 0] - 2 * patch[1, 1] + patch[1, 2], -1e-10), -0.5, 0.5))
            peaks.append(complex(fx[x] + dx / w, fy[y] + dy / h))
            strengths.append(float(contrast[y, x]))
        observed = np.array(peaks)
        if not len(observed):
            continue
        for first, first_score in zip(observed, strengths):
            transform = first / base[0]
            scale = 1 / abs(transform)
            if not 0.5 <= scale <= 2.0:
                continue
            expected_second = transform * base[1]
            distance = np.abs(observed - expected_second)
            second_index = int(np.argmin(distance))
            if distance[second_index] > 1.5 / min(h, w):
                continue
            pair = np.array([first, observed[second_index]])
            fitted = np.vdot(base, pair) / np.vdot(base, base)
            score = min(first_score, strengths[second_index])
            if score < 5.0:
                continue
            candidates.append(CaptureGeometry(float(1 / abs(fitted)),
                                               float(-np.angle(fitted, deg=True)), score))
    candidates.sort(key=lambda candidate: candidate.peak_score, reverse=True)
    distinct: list[CaptureGeometry] = []
    for candidate in candidates:
        if all(abs(candidate.scale - other.scale) > 0.003 or
               abs((candidate.rotation_deg - other.rotation_deg + 180) % 360 - 180) > 0.3
               for other in distinct):
            distinct.append(candidate)
    return distinct[:6]


def estimate_capture_geometry(image: np.ndarray) -> Optional[CaptureGeometry]:
    """Estimate scale in [0.5,2] and rotation from four Fourier peaks.

    Returns None when a consistent pair cannot be acquired. Peak symmetry
    makes rotation ambiguous by 180 degrees until the pilot is decoded.
    This estimates a similarity transform, never perspective or lens warps.
    """
    candidates = _geometry_candidates(_validate_image(image))
    return candidates[0] if candidates else None


def _rectify_similarity(image: np.ndarray, geometry: CaptureGeometry) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -geometry.rotation_deg, 1 / geometry.scale)
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]]) @ matrix.T
    minimum, maximum = corners.min(axis=0), corners.max(axis=0)
    matrix[:, 2] -= minimum
    out_w, out_h = np.ceil(maximum - minimum).astype(int)
    return cv2.warpAffine(image, matrix, (int(out_w), int(out_h)),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(128, 128, 128))


def decode_screen_capture(image: np.ndarray, *, estimate_geometry: bool = True) -> DecodeResult:
    """Recover a payload from a native-scale RGB screen or arbitrary crop.

    Arbitrary integer cyclic translations are handled without a source image.
    No reference bits or expected payload enter the decoder. When native-scale
    decoding fails, acquire scale/rotation from the four synchronization peaks
    and rectify before pilot alignment. Perspective correction is out of scope.
    """
    image = _validate_image(image)
    result = _decode_aligned(image)
    if result.decoded_payload is not None:
        return result
    luma_result = _decode_aligned(image, luminance=True)
    if luma_result.decoded_payload is not None:
        return luma_result
    best = max((result, luma_result), key=lambda item: item.pilot_zscore)
    if estimate_geometry:
        for geometry in _geometry_candidates(image):
            rectified = _rectify_similarity(image, geometry)
            for luminance in (False, True):
                candidate = _decode_aligned(rectified, luminance)
                candidate = replace(candidate, scale=geometry.scale, rotation_deg=geometry.rotation_deg)
                if candidate.decoded_payload is not None:
                    return candidate
                if candidate.pilot_zscore > best.pilot_zscore:
                    best = candidate
    return best
