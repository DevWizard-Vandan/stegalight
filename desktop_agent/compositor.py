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
PROFILES = ("standard", "stealth", "dark_stealth", "dark-stealth")


def premultiplied_tile(
    residual: np.ndarray, *, strength: float = 1.0, tile_scale: float = 2.0,
    profile: str = "standard",
) -> np.ndarray:
    """Encode signed RGB deltas with per-pixel opacity in a top-down BGRA8 tile."""
    residual = np.asarray(residual, dtype=np.float32)
    if residual.shape != TILE_SHAPE or not np.isfinite(residual).all():
        raise ValueError("Expected a finite 256 × 256 × 3 RGB residual")
    if not math.isfinite(strength) or strength < 0 or strength > np.finfo(np.float32).max / 2:
        raise ValueError("Strength must be a finite nonnegative float32 value")
    if tile_scale not in (1.0, 2.0):
        raise ValueError("Tile scale must be 1 or 2")
    if profile not in PROFILES:
        raise ValueError(f"Unknown optical profile {profile!r}")
    dark = profile in ("dark_stealth", "dark-stealth")
    gains = DARK_STEALTH_GAINS if dark else CHANNEL_GAINS[profile]
    optical_gain = OPTICAL_GAIN * DARK_STEALTH_GAIN if dark else OPTICAL_GAIN

    side = int(TILE_SIDE * tile_scale)
    planes = []
    for channel, gain in enumerate(gains):
        plane = residual[:, :, channel]
        if side != TILE_SIDE:
            plane = np.asarray(Image.fromarray(plane).resize((side, side), Image.Resampling.BILINEAR))
        planes.append(plane * np.float32(gain * strength * optical_gain))
    positive = np.maximum(np.maximum(np.maximum(planes[0], planes[1]), planes[2]), 0)
    negative = np.maximum(-np.minimum(np.minimum(planes[0], planes[1]), planes[2]), 0)
    alpha = np.minimum(positive + negative, 0.25)
    result = np.empty((side, side, 4), dtype=np.uint8)
    for channel, plane in enumerate(reversed(planes)):
        plane += negative
        np.clip(plane, 0, alpha, out=plane)
        plane *= 255
        np.rint(plane, out=plane)
        result[:, :, channel] = plane
    result[:, :, 3] = np.rint(alpha * 255)
    return result


def tile_to_monitor(tile: np.ndarray, width: int, height: int) -> np.ndarray:
    """Repeat a BGRA tile into one contiguous, unpadded monitor surface."""
    if width < 1 or height < 1:
        raise ValueError("Monitor dimensions must be positive")
    tile_height, tile_width = tile.shape[:2]
    rows = np.tile(tile[:height], (1, math.ceil(width / tile_width), 1))[:, :width]
    result = np.empty((height, width, 4), dtype=np.uint8)
    full, tail = divmod(height, tile_height)
    if full:
        result[:full * tile_height].reshape(full, tile_height, width, 4)[:] = rows
    if tail:
        result[full * tile_height:] = rows[:tail]
    return result


def compose_overlay(
    residual: np.ndarray, width: int, height: int, *, strength: float = 1.0,
    tile_scale: float = 2.0, profile: str = "standard",
) -> np.ndarray:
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
