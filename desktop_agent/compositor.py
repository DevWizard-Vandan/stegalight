"""Build premultiplied BGRA8 surfaces for Win32 AC_SRC_OVER."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

TILE_SIDE = 256
TILE_SHAPE = (TILE_SIDE, TILE_SIDE, 3)
OPTICAL_GAIN = 1.5
CHANNEL_GAINS = {
    "standard": (1.0, 1.0, 1.0),
    # Keep red and green above half the blue amplitude for the frozen RGB carrier.
    "stealth": (0.99, 0.98, 1.05),
}
DARK_STEALTH_GAINS = (0.97, 0.97, 1.035)
DARK_STEALTH_GAIN = 0.60
ADAPTIVE_DARK_GAIN = .54 * DARK_STEALTH_GAIN
ADAPTIVE_LIGHT_GAIN = .89
PROFILES = ("adaptive", "standard", "stealth", "dark_stealth", "dark-stealth")
BAYER_BIAS = (np.float32(15.5) - np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32,
)) / 16


def premultiplied_tile(
    residual: np.ndarray, *, strength: float = 1.0, tile_scale: float = 2.0,
    profile: str = "standard",
) -> np.ndarray:
    """Encode signed RGB deltas with per-pixel opacity in a top-down BGRA8 tile."""
    planes = _scaled_residual(residual, strength, tile_scale, profile)
    return _quantize_overlay(planes, dither=profile == "adaptive")


def _scaled_residual(residual: np.ndarray, strength: float, tile_scale: float, profile: str) -> np.ndarray:
    residual = np.asarray(residual, dtype=np.float32)
    if residual.shape != TILE_SHAPE or not np.isfinite(residual).all():
        raise ValueError("Expected a finite 256 × 256 × 3 RGB residual")
    if not math.isfinite(strength) or strength < 0 or strength > np.finfo(np.float32).max / 2:
        raise ValueError("Strength must be a finite nonnegative float32 value")
    if tile_scale not in (1.0, 2.0):
        raise ValueError("Tile scale must be 1 or 2")
    if profile not in PROFILES:
        raise ValueError(f"Unknown optical profile {profile!r}")
    dark = profile in ("adaptive", "dark_stealth", "dark-stealth")
    gains = DARK_STEALTH_GAINS if dark else CHANNEL_GAINS[profile]
    gain = ADAPTIVE_DARK_GAIN if profile == "adaptive" else DARK_STEALTH_GAIN if dark else 1.
    optical_gain = OPTICAL_GAIN * gain

    side = int(TILE_SIDE * tile_scale)
    planes = []
    for channel, gain in enumerate(gains):
        plane = residual[:, :, channel]
        if side != TILE_SIDE:
            plane = np.asarray(Image.fromarray(plane).resize((side, side), Image.Resampling.BILINEAR))
        planes.append(plane * np.float32(gain * strength * optical_gain))
    return np.stack(planes, axis=-1)


def _quantize_overlay(planes: np.ndarray, *, dither: bool) -> np.ndarray:
    positive = np.maximum(planes.max(axis=2), 0)
    negative = np.maximum(-planes.min(axis=2), 0)
    alpha = np.minimum(positive + negative, 0.25)

    def quantize(values):
        values *= 255
        if dither:
            # The same monotone quantizer for each channel preserves P <= alpha,
            # and every bias is in (0, 1), so transparent pixels stay exactly zero.
            for row, biases in enumerate(BAYER_BIAS):
                for col, bias in enumerate(biases):
                    values[row::4, col::4] += bias
            np.floor(values, out=values)
        else:
            np.rint(values, out=values)
        return values

    result = np.empty((*alpha.shape, 4), dtype=np.uint8)
    for channel in range(3):
        plane = np.clip(planes[:, :, 2 - channel] + negative, 0, alpha)
        result[:, :, channel] = quantize(plane)
    result[:, :, 3] = quantize(alpha)
    return result


def tile_to_monitor(tile: np.ndarray, width: int, height: int) -> np.ndarray:
    """Repeat a BGRA tile into one contiguous, unpadded monitor surface."""
    if width < 1 or height < 1:
        raise ValueError("Monitor dimensions must be positive")
    tile_height, tile_width = tile.shape[:2]
    rows = np.tile(tile[:height], (1, math.ceil(width / tile_width), 1))[:, :width]
    result = np.empty((height, width, *tile.shape[2:]), dtype=tile.dtype)
    full, tail = divmod(height, tile_height)
    if full:
        result[:full * tile_height].reshape(full, tile_height, width, *tile.shape[2:])[:] = rows
    if tail:
        result[full * tile_height:] = rows[:tail]
    return result


def compose_overlay(
    residual: np.ndarray, width: int, height: int, *, strength: float = 1.0,
    tile_scale: float = 2.0, profile: str = "standard", luminance_grid: np.ndarray | None = None,
) -> np.ndarray:
    if profile == "adaptive" and luminance_grid is not None:
        luma = np.asarray(luminance_grid, dtype=np.float32)
        if luma.ndim != 2 or not luma.size or not np.isfinite(luma).all():
            raise ValueError("Expected a finite luminance grid")
        # A smooth visibility curve bounded by the optically calibrated dark
        # and office strengths. Work in normalized display-code luminance.
        luma = np.clip((luma - .15) / .5, 0, 1)
        luma = luma**2 * (3 - 2 * luma)
        if np.any(luma):
            planes = _scaled_residual(residual, strength, tile_scale, profile)
            bright_gain = (ADAPTIVE_LIGHT_GAIN * np.array(CHANNEL_GAINS["standard"], dtype=np.float32)
                           / (ADAPTIVE_DARK_GAIN * np.array(DARK_STEALTH_GAINS, dtype=np.float32)))
            if np.all(luma == luma[0, 0]):
                tile = _quantize_overlay(planes * (1 + luma[0, 0] * (bright_gain - 1)), dither=True)
                return tile_to_monitor(tile, width, height)
            bright_fraction = np.asarray(Image.fromarray(luma).resize((width, height), Image.Resampling.BILINEAR))
            return _quantize_overlay(tile_to_monitor(planes, width, height) *
                                     (1 + bright_fraction[:, :, None] * (bright_gain - 1)), dither=True)
    return tile_to_monitor(premultiplied_tile(residual, strength=strength, tile_scale=tile_scale,
                                             profile=profile), width, height)


def simulate_dwm_composite(desktop_rgb_uint8: np.ndarray, bgra_overlay: np.ndarray) -> np.ndarray:
    """Apply byte-domain SrcOver with nearest-integer output rounding."""
    desktop, overlay = desktop_rgb_uint8, bgra_overlay
    if (desktop.dtype != np.uint8 or overlay.dtype != np.uint8 or
            desktop.ndim != 3 or desktop.shape[2] != 3 or overlay.shape != (*desktop.shape[:2], 4)):
        raise ValueError("Expected equally sized uint8 RGB desktop and BGRA overlay")
    remaining = 255 - overlay[:, :, 3:4].astype(np.uint16)
    # The largest intermediate is 255² + 127, which fits uint16.
    background = (desktop.astype(np.uint16) * remaining + 127) // 255
    return np.minimum(255, overlay[:, :, 2::-1] + background).astype(np.uint8)
