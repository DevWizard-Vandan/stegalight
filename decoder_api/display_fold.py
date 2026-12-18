"""Coherent period folding across a rectified monitor, using the frozen optical readout."""

from dataclasses import dataclass
from functools import lru_cache
import math
import time

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from steganet_ml.capture_geometry import paired_phase_map
from steganet_ml.model import DecodeResult, StegaNetPipeline, high_pass

from .scale_probe import _decision

PERIOD = 256
MIN_GLASS_WIDTH = 768
MAX_COLUMNS = 8
MAX_ROWS = 5
PREVIEW_PERIOD = 64
AXIS_EXCESS_THRESHOLD = 4.0


@dataclass(frozen=True)
class DisplayFold:
    result: DecodeResult
    scale: float
    field: np.ndarray
    tiles: int
    tile_equivalents: float
    denoise_ms: float


def _glare_weight(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, (128, 80), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    luma = small @ np.float32([.299, .587, .114])
    illumination = cv2.GaussianBlur(luma, (0, 0), 1.4)
    weights = np.ones_like(illumination)
    if np.percentile(illumination, 65) < .46:
        # On dark glass, broad departures from the quiet background are often
        # reflected light. Keep their vote continuous, including at halo edges.
        flare = np.maximum(illumination - np.percentile(illumination, 30) - .055, 0)
        weights /= 1 + (flare / .075)**2
        white = np.clip((small.min(2) - .88) / .12, 0, 1)
        weights *= 1 - cv2.dilate(white, np.ones((3, 3), np.uint8))
    return cv2.resize(weights, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def _pose_grid(points: Tensor, poses: Tensor) -> Tensor:
    """Project through the shared two scales, two shears, and two perspective terms."""
    a, b, c, d, p, q = poses.unbind(1)
    one = torch.ones_like(a)
    linear = torch.stack((1 + a, b, c, 1 + d), dim=1).reshape(-1, 2, 2)
    divisor = 1 + torch.stack((p, q), dim=1) @ points.T
    mapped = points @ linear.transpose(1, 2)
    return mapped / torch.maximum(divisor[:, :, None], .5 * one[:, None, None])


def _canvas_points(image: Tensor, period: int, rows: int = MAX_ROWS, cols: int = MAX_COLUMNS) -> Tensor:
    height, width = image.shape[-2:]
    step = PERIOD / period
    y = (torch.arange(period * rows, device=image.device, dtype=image.dtype) + .5) * step
    x = (torch.arange(period * cols, device=image.device, dtype=image.dtype) + .5) * step
    y, x = torch.meshgrid((2 * y - rows * PERIOD) / height,
                          (2 * x - cols * PERIOD) / width, indexing="ij")
    return torch.stack((x, y), dim=-1)


def _choose_pose(pipeline: StegaNetPipeline, source: Tensor, glare: Tensor, scales: tuple[float, ...],
                 *, rows: int = MAX_ROWS, cols: int = MAX_COLUMNS, anisotropic: bool = False) -> Tensor:
    decoder = pipeline.decoder
    luma = (source * source.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    colors = torch.cat((luma, source[:, 2:] - luma), dim=1)
    blur = F.avg_pool2d(F.pad(colors, (4, 4, 4, 4), mode="replicate"), 9, 1)
    signal = (colors - blur) * glare
    # Smooth before preview subsampling, while leaving all carrier modes below
    # the 64-sample Nyquist frequency available to the pose scorer.
    signal = F.avg_pool2d(F.pad(signal, (1, 1, 1, 1), mode="replicate"), 3, 1)
    preview = torch.cat((signal, glare), dim=1)
    points = _canvas_points(source, PREVIEW_PERIOD, rows=rows, cols=cols)
    freqs = torch.arange(-24, 25, device=source.device)
    py, px = freqs[:, None] % PREVIEW_PERIOD, freqs % PREVIEW_PERIOD
    ky, kx = freqs[:, None] % PERIOD, freqs % PERIOD
    template = decoder.pilot_spectrum.new_zeros(PREVIEW_PERIOD, PREVIEW_PERIOD)
    template[py, px] = decoder.pilot_spectrum[ky, kx]
    pairs = torch.stack((decoder.pair1_indices, decoder.pair2_indices))
    pairs = (pairs + PERIOD // 2) % PERIOD - PERIOD // 2
    axes = torch.fft.fftfreq(PREVIEW_PERIOD, device=source.device) * PREVIEW_PERIOD
    radii = torch.hypot(axes[:, None], axes[None, :])
    band = (radii >= 9) & (radii <= 24) & (axes[:, None].abs() > 1) & (axes[None, :].abs() > 1)
    pilot_sites = template.abs() > 0
    carrier_sites = pilot_sites.clone()
    carrier_sites[pairs[..., 0] % PREVIEW_PERIOD, pairs[..., 1] % PREVIEW_PERIOD] = True
    carrier_sites[-pairs[..., 0] % PREVIEW_PERIOD, -pairs[..., 1] % PREVIEW_PERIOD] = True
    carrier_sites &= band
    noise_sites = band & ~carrier_sites

    def scores(poses: Tensor) -> Tensor:
        ranks = []
        for batch in poses.split(6):
            grid = _pose_grid(points.flatten(0, 1), batch).reshape(-1, *points.shape)
            sampled = F.grid_sample(preview.expand(len(batch), -1, -1, -1), grid, align_corners=False)
            folded = sampled.reshape(len(batch), 3, rows, PREVIEW_PERIOD, cols, PREVIEW_PERIOD).sum((2, 4))
            field = folded[:, :2] / folded[:, 2:].clamp_min(.2)
            spectrum = torch.fft.fft2(field)
            power = spectrum.abs().square()
            floor = power[..., noise_sites].mean(-1)
            strength = power[..., carrier_sites].mean(-1) / floor.clamp_min(1e-6)
            spectrum = spectrum * band / (power + 4 * floor[..., None, None]).sqrt().clamp_min(.002)
            corr = torch.fft.ifft2(spectrum * template.conj()).real.flatten(-2)
            z = corr / corr.std(-1, keepdim=True).clamp_min(1e-6)
            pair = paired_phase_map(spectrum, pairs, decoder.pair_phases)
            ranks.append(((z + .35 * pair).amax(2) + 1.6 * strength.log1p()).amax(1))
        return torch.cat(ranks)

    anchors = source.new_zeros((len(scales), 6))
    offsets = source.new_tensor(scales).reciprocal() - 1
    anchors[:, 0] = anchors[:, 3] = offsets
    if anisotropic:
        aspect_pairs = []
        for s in scales[:3]:
            base = 1.0 / s - 1.0
            for da, dd in ((0.0, 0.0), (0.0, -0.07), (0.0, 0.07), (-0.07, 0.0), (0.07, 0.0)):
                aspect_pairs.append((base + da, base + dd))
        extra = source.new_zeros((len(aspect_pairs), 6))
        for i, (va, vd) in enumerate(aspect_pairs):
            extra[i, 0] = va
            extra[i, 3] = vd
        anchors = torch.cat((anchors, extra), dim=0)
    chosen = anchors[scores(anchors).argmax()][None]
    directions = torch.cat((
        torch.eye(6, device=source.device),
        source.new_tensor([[1, 0, 0, 1, 0, 0], [1, 0, 0, -1, 0, 0]]),
    ))
    directions = torch.cat((directions[:1] * 0, directions, -directions))
    radii = (.035, .014, .005, .002) if anisotropic else (.012, .005, .002)
    for radius in radii:
        candidates = chosen + radius * directions
        rank = scores(candidates)
        rank[0] += .22
        chosen = candidates[rank.argmax()][None]
    return chosen


def _tiles(canvas: Tensor) -> Tensor:
    return (canvas[0].unfold(1, PERIOD, PERIOD).unfold(2, PERIOD, PERIOD)
            .permute(1, 2, 0, 3, 4).flatten(0, 1))


def _sample_region(pipeline: StegaNetPipeline, image: Tensor, glare: Tensor, scales: tuple[float, ...],
                   *, rows: int = MAX_ROWS, cols: int = MAX_COLUMNS, refine: bool = True,
                   anisotropic: bool = False
                   ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float]:
    pose = (_choose_pose(pipeline, image, glare, scales, rows=rows, cols=cols, anisotropic=anisotropic)
            if refine else image.new_zeros((1, 6)))
    points = _canvas_points(image, PERIOD, rows=rows, cols=cols)
    grid = _pose_grid(points.flatten(0, 1), pose).reshape(1, *points.shape)
    visible = (grid.abs() < 1).all(-1, keepdim=True).permute(0, 3, 1, 2)
    # Rectified glass is a rectangle in the source raster. Replication supplies
    # filter padding, while the visibility mask prevents it from contributing.
    sampled = F.grid_sample(torch.cat((image, glare), dim=1), grid, align_corners=False, padding_mode="border")
    mask = _tiles(visible)
    keep = mask.flatten(1).any(1)
    mask = mask[keep].float()
    tiles, soft_weight = _tiles(sampled)[keep].split((3, 1), dim=1)
    field, weight, orthogonal, raw, quiet = _denoise(pipeline, tiles, mask, soft_weight)
    scale = 1 / math.sqrt(float((1 + pose[0, 0]) * (1 + pose[0, 3]) - pose[0, 1] * pose[0, 2]))
    return field, weight, orthogonal, raw, quiet, tiles, mask, soft_weight, scale


@lru_cache(maxsize=4)
def _axis_masks(device_key: str) -> tuple[Tensor, Tensor, Tensor]:
    """Build 256x256 Fourier axis (|kx|<=1 or |ky|<=1) and reference annulus masks."""
    device = torch.device(device_key)
    freqs = torch.fft.fftfreq(PERIOD, device=device) * PERIOD
    radii = torch.hypot(freqs[:, None], freqs[None, :])
    axis_mask = (freqs[None, :].abs() <= 1) | (freqs[:, None].abs() <= 1)
    band = (radii >= 9) & (radii <= 24)
    return axis_mask, band & ~axis_mask, band & axis_mask


def _suppress_ui_axes(tensor: Tensor, *, hard: bool = False) -> tuple[Tensor, float]:
    """Attenuate or notch periodic axis-aligned UI gridlines in a folded 256x256 field."""
    axis_mask, off_band, axis_band = _axis_masks(str(tensor.device))
    spectrum = torch.fft.fft2(tensor)
    power = spectrum.abs().square()
    off_power = power[..., off_band]
    med = off_power.median(-1).values.clamp_min(1e-8)
    excess = float((power[..., axis_band].mean(-1) / med).max())
    if hard:
        return torch.fft.ifft2(spectrum.masked_fill(axis_mask, 0)).real, excess
    q90 = torch.quantile(off_power, 0.90, dim=-1, keepdim=True)[..., None].clamp_min(1e-8)
    threshold = 4.0 * q90
    gain = torch.where(
        axis_mask & (power > threshold),
        (threshold / power.clamp_min(1e-8)).sqrt(),
        torch.ones_like(power),
    )
    return torch.fft.ifft2(spectrum * gain).real, excess


def _is_accepted_fold(result: DecodeResult) -> bool:
    return (
        result.decoded_payload is not None
        and result.ecc_hamming_distance is not None
        and 0 <= result.ecc_hamming_distance <= 20
    )


def _prefer_clean_fold(primary: DisplayFold, clean: DisplayFold) -> DisplayFold:
    """Keep hard axis-notched fold when it decodes or lowers spurious axis inflation."""
    if _is_accepted_fold(clean.result):
        return clean
    if (
        clean.result.pilot_zscore < primary.result.pilot_zscore
        or clean.result.in_band_ratio < primary.result.in_band_ratio
    ):
        return clean
    return primary


def _decode_folded_pass(
    pipeline: StegaNetPipeline,
    field: Tensor,
    weight: Tensor,
    orthogonal: Tensor,
    raw: Tensor,
    quiet: Tensor,
    presence: float,
    tile_count: int,
    tile_equivalents: float,
    scale: float,
    device: torch.device,
    denoise_ms: float,
    *,
    hard: bool,
    votes: list | None = None,
) -> tuple[DisplayFold, float]:
    decoder = pipeline.decoder
    folded, excess = _suppress_ui_axes(field / weight.clamp_min(.15), hard=hard)
    orth_clean, _ = _suppress_ui_axes(orthogonal / weight.clamp_min(.15), hard=hard)
    raw_clean, _ = _suppress_ui_axes(raw / quiet.clamp_min(.15), hard=hard)
    reliability = weight.clamp(max=1.)
    fperp1, fperp2 = torch.fft.fft2(orth_clean).split(1, 1)
    neural = decoder.spectral_whiten(torch.fft.fft2(folded), fperp1, fperp2)
    optical = torch.fft.fft2(raw_clean)
    power = optical.abs().square()
    noise = power[..., decoder.noise_mode_mask & ~decoder.ui_axis_mask].median(-1).values
    optical = optical / (power + 4 * noise[..., None, None]).sqrt().clamp_min(.01)

    spectra = torch.cat((neural + .5 * optical[:, :1], neural, optical), dim=1).transpose(0, 1)
    lag = pipeline._multitile_phase(spectra)
    neural = pipeline._shift_spectra(neural, lag)
    optical = pipeline._shift_spectra(optical, lag)[0]
    raw_pilot = torch.fft.ifft2(optical * decoder.pilot_spectrum.conj()).real
    color_z = (raw_pilot[:, 0, 0] / raw_pilot.flatten(1).std(-1).clamp_min(1e-5)).clamp_min(0)
    coefficients = color_z.square()
    optical = (optical * coefficients[:, None, None]).sum(0) / coefficients.sum().clamp_min(.01)
    combined = .6 * optical + .4 * neural[0, 0]
    aligned = decoder.shift(folded, lag)
    reliability = decoder.shift(reliability, lag).clamp(0, 1)
    carrier = decoder.carrier_readout(aligned * reliability, reliability, detailed=True)
    raw_logits = pipeline._coherent_carrier_logits(combined)
    neural_logits = pipeline._coherent_carrier_logits(neural[0, 0])

    def normalize(logits: Tensor) -> Tensor:
        return logits / logits.square().mean().sqrt().clamp_min(.001)

    logits = .75 * normalize(raw_logits) + .15 * normalize(neural_logits) + .10 * normalize(carrier.logits[0])
    if votes and len(votes) > 1:
        # Compare signed agreement with independent regional carrier measurements.
        support = sum(w * normalize(v) for w, v in votes) / sum(w for w, _ in votes)
        # Include the whole-field readout as a separate optical observation.
        reference = support + normalize(raw_logits)
        if (support.sign() * reference).sum() > (logits.sign() * reference).sum():
            logits = support
    confidences = .85 * logits.abs().sigmoid() + .15 * carrier.confidences[0]
    pilot_spectrum = .6 * neural + .4 * optical[None, None]
    pilot = float(decoder.acquisition_scores(folded, pilot_spectrum)[1][0, 0, 0, 0])
    energy = float(decoder.in_band_energy_ratio(folded, pilot_spectrum))

    identity = torch.eye(3, device=device)[None]
    result = _decision(pipeline, logits, confidences, identity, presence, pilot, energy, folded=True)
    return DisplayFold(result, scale, aligned[0, 0].cpu().numpy(), tile_count, tile_equivalents, denoise_ms), excess


def _readout_folded(
    pipeline: StegaNetPipeline,
    field: Tensor,
    weight: Tensor,
    orthogonal: Tensor,
    raw: Tensor,
    quiet: Tensor,
    presence: float,
    tile_count: int,
    tile_equivalents: float,
    scale: float,
    device: torch.device,
    denoise_ms: float,
) -> DisplayFold:
    primary, excess = _decode_folded_pass(
        pipeline, field, weight, orthogonal, raw, quiet,
        presence, tile_count, tile_equivalents, scale, device, denoise_ms, hard=False,
    )
    if _is_accepted_fold(primary.result) or excess < AXIS_EXCESS_THRESHOLD:
        return primary
    clean, _ = _decode_folded_pass(
        pipeline, field, weight, orthogonal, raw, quiet,
        presence, tile_count, tile_equivalents, scale, device, denoise_ms, hard=True,
    )
    return _prefer_clean_fold(primary, clean)


@torch.no_grad()
def fold_display(pipeline: StegaNetPipeline, rgb: np.ndarray, device: torch.device,
                 hints: tuple[float, ...] = (), *, refine: bool = True) -> DisplayFold:
    """Select geometry optically, then make one gated payload decision at the winning pose."""
    height, width = rgb.shape[:2]
    if width < MIN_GLASS_WIDTH or height < 384:
        raise ValueError("Display footprint is too small for a full-monitor fold")
    pipeline._sync_references()
    raster = np.array(rgb, copy=True)
    image = torch.from_numpy(raster).to(device).permute(2, 0, 1)[None].float() / 255
    glare = torch.from_numpy(_glare_weight(raster)).to(device)[None, None]
    scales = [1., 1920 / width, 960 / width]
    scales.extend(s for s in hints if s <= 2.1)
    scales = tuple(dict.fromkeys(round(scale * factor, 5) for scale in scales for factor in (1., .98, 1.02, .96, 1.04)
                                if 640 <= width * scale * factor <= MAX_COLUMNS * PERIOD
                                and height * scale * factor <= MAX_ROWS * PERIOD))
    if not scales:
        scales = (min(MAX_COLUMNS * PERIOD / width, MAX_ROWS * PERIOD / height),)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    field, weight, orthogonal, raw, quiet, tiles, mask, soft_weight, scale = _sample_region(
        pipeline, image, glare, scales, rows=MAX_ROWS, cols=MAX_COLUMNS, refine=refine,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    denoise_ms = 1000 * (time.perf_counter() - started)

    # Use well-observed tiles for the frozen presence head; pad and glare
    # cannot inflate its score. The optical decision still sees every tile.
    support = (mask * soft_weight).mean((1, 2, 3))
    indices = support.topk(min(6, len(tiles))).indices
    _, hidden, _ = pipeline.rectifier.coarse_geometry(tiles[indices])
    presence = float(pipeline.rectifier.presence_head(hidden).sigmoid().mean())
    return _readout_folded(
        pipeline, field, weight, orthogonal, raw, quiet, presence,
        len(tiles), float(mask.mean((1, 2, 3)).sum()), scale, device, denoise_ms,
    )


def _fuse_piecewise_regions(
    pipeline: StegaNetPipeline,
    region_data: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]],
    presence: float,
    total_tiles: int,
    unique_equiv: float,
    avg_scale: float,
    device: torch.device,
    denoise_ms: float,
    *,
    hard: bool,
) -> tuple[DisplayFold, float]:
    """Align and fuse sub-region fields after UI-axis suppression."""
    decoder = pipeline.decoder
    candidates = []
    max_excess = 0.0
    for field_r, weight_r, orth_r, raw_r, quiet_r, glare_mean in region_data:
        w_safe = weight_r.clamp_min(.15)
        q_safe = quiet_r.clamp_min(.15)
        folded_r, excess_r = _suppress_ui_axes(field_r / w_safe, hard=hard)
        orth_d, _ = _suppress_ui_axes(orth_r / w_safe, hard=hard)
        raw_d, _ = _suppress_ui_axes(raw_r / q_safe, hard=hard)
        max_excess = max(max_excess, excess_r)
        fperp1, fperp2 = torch.fft.fft2(orth_d).split(1, 1)
        neural_r = decoder.spectral_whiten(torch.fft.fft2(folded_r), fperp1, fperp2)
        optical_r = torch.fft.fft2(raw_d)
        power_r = optical_r.abs().square()
        noise_r = power_r[..., decoder.noise_mode_mask & ~decoder.ui_axis_mask].median(-1).values
        optical_r = optical_r / (power_r + 4 * noise_r[..., None, None]).sqrt().clamp_min(.01)
        spectra_r = torch.cat((neural_r + .5 * optical_r[:, :1], neural_r, optical_r), dim=1).transpose(0, 1)
        lag_r = pipeline._multitile_phase(spectra_r)
        aligned_spec = pipeline._shift_spectra(neural_r, lag_r)
        pilot_r = float(decoder.acquisition_scores(folded_r, aligned_spec)[1][0, 0, 0, 0])
        candidates.append((
            pilot_r, glare_mean, lag_r, aligned_spec[0, 0],
            folded_r * w_safe, weight_r, orth_d * w_safe, raw_d * q_safe, quiet_r,
        ))

    locked = [item for item in candidates if item[0] >= 3.8]
    # Without a strong lock, a few similar weak peaks cannot identify glare.
    if max(item[0] for item in candidates) < 5.5:
        locked = []
    usable = [item for item in candidates if item[0] >= 2.2]
    chosen = locked or (usable if len(usable) >= 2 else candidates)
    fused = None
    votes = []
    weight_total = 0.0
    for pilot_r, glare_mean, lag_r, spec, field_r, weight_r, orth_r, raw_r, quiet_r in chosen:
        strength = pilot_r - 3.6 if locked else max(.25, pilot_r)
        region_weight = strength ** 2 * glare_mean
        if locked:
            votes.append((region_weight, pipeline._coherent_carrier_logits(spec)))
        aligned_parts = tuple(
            decoder.shift(tensor, lag_r) * region_weight
            for tensor in (field_r, weight_r, orth_r, raw_r, quiet_r)
        )
        fused = aligned_parts if fused is None else tuple(a + b for a, b in zip(fused, aligned_parts))
        weight_total += region_weight
    fused = tuple(tensor / max(weight_total, 1e-6) for tensor in fused)
    fold, out_excess = _decode_folded_pass(
        pipeline, *fused, presence, total_tiles, unique_equiv,
        avg_scale, device, denoise_ms, hard=hard, votes=votes,
    )
    return fold, max(max_excess, out_excess)


@torch.no_grad()
def fold_display_piecewise(
    pipeline: StegaNetPipeline,
    rgb: np.ndarray,
    device: torch.device,
    hints: tuple[float, ...] = (),
    *,
    rigid_scale: float | None = None,
) -> DisplayFold | None:
    """Lock overlapping local sub-regions separately to overcome radial lens curvature and aspect drift."""
    height, width = rgb.shape[:2]
    if width < 1024 or height < 512:
        return None
    pipeline._sync_references()
    raster = np.array(rgb, copy=True)
    image = torch.from_numpy(raster).to(device).permute(2, 0, 1)[None].float() / 255
    glare = torch.from_numpy(_glare_weight(raster)).to(device)[None, None]
    pw = min(width, min(768, max(512, round(width * .45))))
    ph = min(height, min(640, max(512, round(height * .56))))
    regions = list(dict.fromkeys((
        (0, 0),
        (width - pw, 0),
        (0, height - ph),
        (width - pw, height - ph),
        ((width - pw) // 2, (height - ph) // 2),
        ((width - pw) // 2, 0),
    )))
    # On 1024px-wide rectifications, allow 1920/width (~1.875x) so 1x 256px tiles remain searchable.
    high_scale = (1920 / width) * 1.05 if width <= 1024 else 1.15
    max_grid = 5 if width <= 1024 else 4
    sub_cols = min(max_grid, max(2, math.ceil(pw * max(1.15, high_scale) / PERIOD)))
    sub_rows = min(max_grid, max(2, math.ceil(ph * max(1.15, high_scale) / PERIOD)))
    base_scales = [1., 1920 / width, 960 / width]
    if rigid_scale is not None:
        base_scales.insert(0, rigid_scale)
    base_scales.extend(s for s in hints if s <= 2.1)
    scales = tuple(dict.fromkeys(
        round(scale * factor, 5)
        for scale in base_scales
        for factor in (1., .98, 1.02, .96, 1.04)
        if .45 <= scale * factor <= 2.2
        and pw * scale * factor <= sub_cols * PERIOD
        and ph * scale * factor <= sub_rows * PERIOD
    ))
    if not scales:
        scales = (min(sub_cols * PERIOD / pw, sub_rows * PERIOD / ph, 1.0),)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    region_data = []
    presence_tiles = []
    presence_scores = []
    total_tiles = 0
    total_equiv = 0.0
    scale_sum = 0.0
    for x0, y0 in regions:
        sub_img = image[:, :, y0:y0 + ph, x0:x0 + pw]
        sub_glare = glare[:, :, y0:y0 + ph, x0:x0 + pw]
        field_r, weight_r, orth_r, raw_r, quiet_r, tiles_r, mask_r, soft_r, scale_r = _sample_region(
            pipeline, sub_img, sub_glare, scales, rows=sub_rows, cols=sub_cols, refine=True, anisotropic=True,
        )
        if not len(tiles_r):
            continue
        glare_mean = float((mask_r * soft_r).mean().clamp_min(.05))
        region_data.append((field_r, weight_r, orth_r, raw_r, quiet_r, glare_mean))
        support_r = (mask_r * soft_r).mean((1, 2, 3))
        top_idx = support_r.topk(min(2, len(tiles_r))).indices
        presence_tiles.append(tiles_r[top_idx])
        presence_scores.append(support_r[top_idx])
        total_tiles += len(tiles_r)
        total_equiv += float(mask_r.mean((1, 2, 3)).sum())
        scale_sum += scale_r

    if not region_data:
        return None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    denoise_ms = 1000 * (time.perf_counter() - started)

    all_presence_tiles = torch.cat(presence_tiles, dim=0)
    all_presence_scores = torch.cat(presence_scores, dim=0)
    top_global = all_presence_scores.topk(min(6, len(all_presence_tiles))).indices
    _, hidden, _ = pipeline.rectifier.coarse_geometry(all_presence_tiles[top_global])
    presence = float(pipeline.rectifier.presence_head(hidden).sigmoid().mean())
    avg_scale = scale_sum / len(region_data)
    # Overlapping sub-regions double-count shared glass area; bound to physical display tile coverage.
    unique_equiv = min(total_equiv, (height * width / (PERIOD * PERIOD)) * max(1.0, avg_scale * avg_scale))

    # Select suppression before the single piecewise ECC decision.
    hard = np.median([_suppress_ui_axes(field / weight.clamp_min(.15), hard=False)[1]
               for field, weight, *_ in region_data]) >= AXIS_EXCESS_THRESHOLD
    fold, _ = _fuse_piecewise_regions(
        pipeline, region_data, presence, total_tiles, unique_equiv, avg_scale, device, denoise_ms, hard=hard,
    )
    return fold


def _denoise(pipeline: StegaNetPipeline, tiles: Tensor, visible: Tensor, glare: Tensor) -> tuple[Tensor, ...]:
    values = None
    for images, mask, soft_weight in zip(tiles.split(8), visible.split(8), glare.split(8)):
        field, weight, ref1, ref2 = pipeline.decoder.field_components(images, mask)
        weight = weight * soft_weight
        residual = high_pass(images)
        luma = (residual * residual.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        colors = torch.cat((luma, residual[:, 2:] - luma, residual.mean(1, keepdim=True)), dim=1)
        quiet = weight.pow(3) * (1 - .65 * images.mean(1, keepdim=True))
        sums = tuple(x.sum(0, keepdim=True) for x in (field * weight, weight, torch.cat((ref1, ref2), 1) * weight,
                                                     colors * quiet, quiet))
        values = sums if values is None else tuple(first + second for first, second in zip(values, sums))
    return values
