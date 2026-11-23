"""Bounded scale estimation and frozen-model watermark screening."""

from functools import lru_cache

import cv2
import numpy as np
import torch
from scipy.fft import rfft2
from torch import Tensor
from torch.nn import functional as F

from core_crypto_ecc.payload import decode_soft_bits_to_payload
from steganet_ml.capture_geometry import register_repeated_pilot, unwarp_capture_tiles
from steganet_ml.model import DecodeResult, StegaNetPipeline, _window_origins, high_pass


FAST_SCALES = (1., 1.35, .74, .54, 1.62, 1.95, .50, .9375, 2., 1.85, 2.08, 2.1)
BROADCAST_SCALES = (.62, .84, .90, 1.08, 1.15, 1.23, 1.40)
MIN_VISIBLE_TILE_SIDE = 208
EXTENDED_SCALES = (2.12, 2.25, 2.4, 2.55, 2.7, 2.85, 3., 3.2)
EXTENDED_PRESENCE = .35
FAST_SCALE_LIMIT = 2.1
SCALE_REFINEMENTS = (1., .9875, 1.0125)


def rectified_scale_anchors(width: int) -> tuple[float, ...]:
    """Cover the nominal 1080p-display periods and small glass-sizing errors."""
    broadcast = 960 / width
    return 1., broadcast, 2 * broadcast, *(broadcast * factor for factor in SCALE_REFINEMENTS[1:])


def scale_schedule(hints: tuple[float, ...], anchors: tuple[float, ...], *, extended: bool = False) -> tuple[float, ...]:
    candidates = []
    for hint in hints:
        nearest = min(anchors, key=lambda scale: abs(np.log(scale / hint)))
        if abs(np.log(nearest / hint)) < .015:
            candidates.append(nearest)
        candidates.extend(hint * factor for factor in SCALE_REFINEMENTS)
    candidates.extend(anchors)
    return tuple(dict.fromkeys(scale for scale in candidates
                               if (scale > FAST_SCALE_LIMIT) == extended and .44 <= scale <= 3.2))


@lru_cache(maxsize=8)
def _radial_layout(side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    taper = cv2.createHanningWindow((side, side), cv2.CV_32F)
    fy = np.fft.fftfreq(side)[:, None] * 256
    fx = np.fft.rfftfreq(side)[None, :] * 256
    radius = np.hypot(fy, fx)
    valid = (np.abs(fy) > 2) & (fx > 2) & (radius < 80)
    bins = np.rint(radius[valid] * 2).astype(int)
    counts = np.bincount(bins)
    scales = np.concatenate((np.geomspace(.45, 2, 65), np.geomspace(2, 3.2, 34)[1:]))
    scaled = (np.arange(len(counts)) / 2)[None, :] / scales[:, None]
    band = (scaled >= 13) & (scaled <= 19.5)
    shoulders = ((scaled >= 9) & (scaled < 13)) | ((scaled > 19.5) & (scaled <= 24))
    contrast = band / band.sum(axis=1, keepdims=True) - shoulders / shoulders.sum(axis=1, keepdims=True)
    inverse_counts = np.divide(1., counts, out=np.zeros_like(counts, dtype=float), where=counts > 0)
    return taper, valid, bins, scales, contrast * inverse_counts, radius[valid] < 65


def radial_scale_hints(image: np.ndarray, direction: np.ndarray) -> tuple[float, ...]:
    """Keep independent peaks for the original and the newly covered periods."""
    side = min(512, *image.shape[:2])
    y, x = ((n - side) // 2 for n in image.shape[:2])
    patch = image[y:y + side, x:x + side].astype(np.float32)
    residual = patch - cv2.GaussianBlur(patch, (0, 0), 3)
    taper, valid, bins, scales, contrast, legacy = _radial_layout(side)
    direction = direction / np.linalg.norm(direction)
    ref1 = np.float32([1, -1, 0]) / np.sqrt(np.float32(2))
    colors = np.stack((direction, ref1, np.cross(direction, ref1)))
    planes = cv2.transform(residual, colors).transpose(2, 0, 1).copy()
    spectrum = rfft2(planes * taper)[:, valid]
    projected, perpendicular1, perpendicular2 = np.abs(spectrum) ** 2
    orthogonal = perpendicular1 + perpendicular2
    peaks = []
    for low_period in (False, True):
        region = np.flatnonzero((scales > 2.0) == low_period)
        floor = max(float(np.median(orthogonal if low_period else orthogonal[legacy])), 1)
        whitened = np.log1p(projected / (orthogonal + floor))
        scores = contrast[region] @ np.bincount(bins, weights=whitened, minlength=contrast.shape[1])
        peak = int(np.argmax(scores))
        if scores[peak] > .12 and 0 < peak < len(region) - 1:
            peaks.append(float(scales[region[peak]]))
    return tuple(peaks)


def radial_scale_hint(image: np.ndarray, direction: np.ndarray) -> float | None:
    return next(iter(radial_scale_hints(image, direction)), None)


def _decision(pipeline: StegaNetPipeline, logits: Tensor, confidences: Tensor, homography: Tensor,
              probability: float, pilot: float, energy: float, *, folded: bool, decide: bool = True) -> DecodeResult:
    logits_np, confidence_np = logits.cpu().numpy(), confidences.cpu().numpy()
    hard = (logits_np > 0).astype(np.uint8)
    allowed = (probability >= pipeline.presence_threshold and pilot >= pipeline.pilot_threshold
               and energy >= pipeline.in_band_threshold)
    decision = None
    stats: dict[str, int] = {}
    if allowed and decide:
        decision = decode_soft_bits_to_payload(hard, confidence_np, bit_logits=logits_np, statistics=stats,
                                               max_hamming_distance=20, chase_bits=0, max_chase_flips=0,
                                               primary_phase=False)
    if decision is not None and decision.hamming_distance >= 16:
        supported = (pipeline._has_fused_soft_support(logits_np, decision.corrected_bits) if folded
                     else pipeline._codeword_logit_z(logits_np, decision.corrected_bits) >= 7.5)
        if not supported:
            decision = None
    return DecodeResult(
        decision.payload if decision else None, decision.hamming_distance / 128 if decision else None,
        float(confidence_np.mean()) if decision else 0., probability, pilot, hard, confidence_np,
        homography[0].cpu().numpy(), in_band_ratio=energy,
        ecc_hamming_distance=decision.hamming_distance if decision else None, ecc_trials=stats.get("trials", 0),
    )


@torch.no_grad()
def fast_scale_probe(pipeline: StegaNetPipeline, capture: Tensor, *, register: bool = False,
                     decide: bool = True) -> DecodeResult:
    """Reuse Phase 3 readout and gates, with a bounded registration and ECC budget."""
    pipeline._sync_references()
    image = capture.unsqueeze(0)
    identity = torch.eye(3, dtype=image.dtype, device=image.device)[None]
    if capture.shape[-2:] == (256, 256):
        _, hidden, _ = pipeline.rectifier.coarse_geometry(image)
        presence = float(pipeline.rectifier.presence_head(hidden).sigmoid()[0])
        decoded = pipeline.decoder(image)
        return _decision(pipeline, decoded.bit_logits[0], decoded.bit_confidences[0], identity,
                         presence, float(decoded.pilot_zscore[0]),
                         float(decoded.in_band_ratio[0]), folded=False, decide=decide)

    height, width = capture.shape[-2:]
    partial = min(height, width) < 256
    # The presence head requires a full input window. The folded readout below
    # still uses the original raster and only votes with observed pixels.
    presence_input = F.pad(image, (0, max(0, 256 - width), 0, max(0, 256 - height)),
                           mode='replicate')[0] if partial else capture
    offsets = _window_origins(*presence_input.shape[-2:])
    origins = image.new_tensor([(x, y) for y, x in offsets])
    windows = torch.stack([presence_input[:, y:y + 256, x:x + 256] for y, x in offsets])
    coarse, hidden, _ = pipeline.rectifier.coarse_geometry(windows)
    probability = float(pipeline.rectifier.presence_head(hidden).sigmoid().mean())
    matrix = identity
    if register and not partial:
        residual = high_pass(image)
        luma = (residual * image.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        contrast = F.avg_pool2d(luma.square(), 9, 1, 4)
        field = (luma + .35 * residual.mean(1, keepdim=True)) * (image.amin(1, keepdim=True) < .995)
        field = F.avg_pool2d(F.pad(field / (1 + contrast / (.035 ** 2)), (1, 1, 1, 1), mode="replicate"), 3, 1)
        decoder = pipeline.decoder
        pairs = torch.stack((decoder.pair1_indices, decoder.pair2_indices))
        proposals = register_repeated_pilot(field, coarse, origins, decoder.pilot_spectrum,
                                            field.new_empty(0, 6), pairs, decoder.pair_phases)
        matrix = proposals[:1]
    try:
        tiles, visible = unwarp_capture_tiles(image, matrix)
    except ValueError:
        matrix = identity
        tiles, visible = unwarp_capture_tiles(image, matrix)
    readout = pipeline._folded_readout(tiles, visible)
    return _decision(pipeline, readout.logits, readout.confidences, matrix, probability, readout.pilot,
                     readout.energy, folded=True, decide=decide)
