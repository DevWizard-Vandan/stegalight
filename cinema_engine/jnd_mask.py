"""Spatial masking and quality measurements for normalized RGB frames."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch.nn import functional as F

LUMA = (.2126, .7152, .0722)
M1, M2 = 2610 / 16384, 2523 / 32
C1, C2, C3 = 3424 / 4096, 2413 / 128, 2392 / 128
TARGET_PSNR = {'studio': 46., 'hybrid': 42.5, 'calibration': 39.5}
MASK_RESPONSE = 1.65
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                  dtype=np.float32) - 7.5) / 16


def compute_jnd_mask(frame_rgb_float: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Estimate visibility from code-value luminance and local RMS activity."""
    if frame_rgb_float.ndim != 3 or frame_rgb_float.shape[-1] != 3 or not all(frame_rgb_float.shape[:2]):
        raise ValueError('Expected a nonempty H × W × 3 RGB frame')
    if isinstance(frame_rgb_float, torch.Tensor):
        frame = frame_rgb_float.float()
        y = (frame * frame.new_tensor(LUMA)).sum(-1)
        def local_mean(values: torch.Tensor) -> torch.Tensor:
            return F.avg_pool2d(F.pad(values[None, None], (1, 1, 1, 1), mode='replicate'), 3, stride=1)[0, 0]
        std = (local_mean(y.square()) - local_mean(y).square()).clamp_min(0).sqrt()
        return _mask(y, std, torch.clamp)
    frame = np.asarray(frame_rgb_float, dtype=np.float32)
    y = cv2.transform(frame, np.float32([LUMA]))
    mean = cv2.blur(y, (3, 3), borderType=cv2.BORDER_REPLICATE)
    variance = cv2.blur(y * y, (3, 3), borderType=cv2.BORDER_REPLICATE) - mean * mean
    return _mask(y, np.sqrt(np.maximum(0, variance)), np.clip)


def _mask(y, std, clip):
    midtone = clip(y / .18, 0, 1) * clip((1 - y) / .18, 0, 1)
    activity = clip((std - .015) / .024, 0, 1)
    return .15 + midtone * (.10 + 1.10 * activity)


@lru_cache(maxsize=1)
def _broadcast_coordinates() -> tuple[np.ndarray, np.ndarray]:
    # Match linear texture sampling at the output pixel centers, across tile seams.
    coordinates = (np.arange(512, dtype=np.float32) + .5) / 2 - .5
    return tuple(np.meshgrid(coordinates, coordinates))


def periodic_tile(tile: np.ndarray, tile_scale: float) -> np.ndarray:
    if tile_scale == 1.:
        return tile
    if tile_scale == 2.:
        return cv2.remap(tile, *_broadcast_coordinates(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    raise ValueError('Tile scale must be 1 or 2')


def apply_cinema_watermark(frame_rgb: np.ndarray, tile_256: np.ndarray, cinema_strength: float = .38,
                           use_jnd: bool = True, *, target_psnr: float | None = None,
                           tile_scale: float | None = None) -> np.ndarray:
    """Blend a frozen signed residual in normalized RGB code space."""
    frame = np.asarray(frame_rgb, dtype=np.float32)
    tile = np.asarray(tile_256, dtype=np.float32)
    if frame.ndim != 3 or frame.shape[-1] != 3 or not all(frame.shape[:2]):
        raise ValueError('Expected a nonempty H × W × 3 RGB frame')
    if tile.shape != (256, 256, 3) or not np.isfinite(tile).all():
        raise ValueError('Expected a finite 256 × 256 × 3 signed RGB tile')
    if not math.isfinite(cinema_strength) or not 0 <= cinema_strength <= 2:
        raise ValueError('Cinema strength must be between 0 and 2')
    height, width = frame.shape[:2]
    if tile_scale is None:
        tile_scale = 2. if width >= 1920 and height >= 1080 else 1.
    tile = periodic_tile(tile, tile_scale)
    period = tile.shape[0]
    mask = compute_jnd_mask(frame)[..., None] if use_jnd else 1.
    repeated = tile[np.arange(height)[:, None] % period, np.arange(width) % period]
    if target_psnr is None:
        return np.clip(frame + repeated * mask * cinema_strength, 0, 1)
    if not math.isfinite(target_psnr) or not 35 <= target_psnr <= 60:
        raise ValueError('Target PSNR must be between 35 and 60 dB')

    # Calibrate against the actual 8-bit output, including clipping and dither.
    original = np.rint(frame * 255)
    dither = BAYER[np.arange(height)[:, None] % 4, np.arange(width) % 4, None]
    perceptual = np.power(mask, MASK_RESPONSE)
    carrier = repeated * (perceptual / max(.25, float(np.sqrt(np.mean(np.square(perceptual))))))
    rms = float(np.sqrt(np.mean(np.square(carrier))))
    if rms < 1e-8:
        return original / 255
    target_rms = 10 ** (-target_psnr / 20)
    gain = target_rms / rms
    for _ in range(4):
        marked = np.clip(original + np.floor(carrier * (gain * 255) + dither + .5), 0, 255)
        achieved = float(np.sqrt(np.mean(np.square((marked - original) / 255))))
        if abs(achieved / target_rms - 1) < .007 or achieved == 0:
            break
        gain *= target_rms / achieved
    return marked / 255


def linear_to_pq(linear: np.ndarray) -> np.ndarray:
    """Encode relative linear light where 1.0 represents 10,000 cd/m²."""
    power = np.clip(np.asarray(linear, np.float64), 0, 1) ** M1
    return ((C1 + C2 * power) / (1 + C3 * power)) ** M2


def pq_to_linear(pq: np.ndarray) -> np.ndarray:
    """Decode ST 2084 code values to relative linear light."""
    power = np.clip(np.asarray(pq, np.float64), 0, 1) ** (1 / M2)
    return (np.maximum(power - C1, 0) / (C2 - C3 * power)) ** (1 / M1)


def apply_hdr_pq_watermark(frame_rgb: np.ndarray, tile_256: np.ndarray, cinema_strength: float = .38,
                           *, bit_depth: int = 10, input_is_linear: bool = False) -> np.ndarray:
    """Return integer PQ RGB samples, retaining the caller's RGB primaries."""
    if bit_depth not in (10, 12):
        raise ValueError('Use 10-bit or 12-bit PQ samples')
    levels = (1 << bit_depth) - 1
    source = np.asarray(frame_rgb)
    if input_is_linear:
        pq = linear_to_pq(source)
    elif np.issubdtype(source.dtype, np.integer):
        pq = source / levels
    else:
        pq = source
    marked = apply_cinema_watermark(pq, tile_256, cinema_strength, tile_scale=1.)
    return np.rint(marked * levels).astype(np.uint16)


def compute_studio_quality_metrics(original_rgb: np.ndarray, watermarked_rgb: np.ndarray) -> dict:
    """Compare two normalized sRGB frames using Gaussian SSIM and ΔE76."""
    original = np.asarray(original_rgb, dtype=np.float32)
    marked = np.asarray(watermarked_rgb, dtype=np.float32)
    if original.shape != marked.shape or original.ndim != 3 or original.shape[-1] != 3:
        raise ValueError('Quality measurement needs two RGB frames of the same size')
    delta = marked - original
    mse = float(np.mean(np.square(delta), dtype=np.float64))

    def gaussian(values: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(values, (11, 11), 1.5)

    a, b = gaussian(original), gaussian(marked)
    var_a, var_b = gaussian(original * original) - a * a, gaussian(marked * marked) - b * b
    cov = gaussian(original * marked) - a * b
    ssim = ((2 * a * b + .01**2) * (2 * cov + .03**2)) / ((a * a + b * b + .01**2) * (var_a + var_b + .03**2))
    lab = cv2.cvtColor(original, cv2.COLOR_RGB2LAB) - cv2.cvtColor(marked, cv2.COLOR_RGB2LAB)
    lab_distance = np.linalg.norm(lab, axis=-1)
    dark_flat = (cv2.transform(original, np.float32([LUMA])) < .08) & (compute_jnd_mask(original) < .27)
    return {
        'psnr_db': -10 * math.log10(mse) if mse else None,
        'ssim': float(np.clip(ssim.mean(), -1, 1)),
        'mean_delta_e': float(lab_distance.mean()),
        'p99_delta_e': float(np.percentile(lab_distance, 99)),
        'dark_flat_max_delta_255': float(np.abs(delta[dark_flat]).max(initial=0) * 255),
    }
