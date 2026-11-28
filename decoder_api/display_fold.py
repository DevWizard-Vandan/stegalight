"""Coherent period folding across a rectified monitor, using the frozen optical readout."""

from dataclasses import dataclass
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


def _canvas_points(image: Tensor, period: int) -> Tensor:
    height, width = image.shape[-2:]
    step = PERIOD / period
    y = (torch.arange(period * MAX_ROWS, device=image.device, dtype=image.dtype) + .5) * step
    x = (torch.arange(period * MAX_COLUMNS, device=image.device, dtype=image.dtype) + .5) * step
    y, x = torch.meshgrid((2 * y - MAX_ROWS * PERIOD) / height,
                          (2 * x - MAX_COLUMNS * PERIOD) / width, indexing="ij")
    return torch.stack((x, y), dim=-1)


def _choose_pose(pipeline: StegaNetPipeline, source: Tensor, glare: Tensor, scales: tuple[float, ...]) -> Tensor:
    decoder = pipeline.decoder
    luma = (source * source.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    colors = torch.cat((luma, source[:, 2:] - luma), dim=1)
    blur = F.avg_pool2d(F.pad(colors, (4, 4, 4, 4), mode="replicate"), 9, 1)
    signal = (colors - blur) * glare
    # Smooth before preview subsampling, while leaving all carrier modes below
    # the 64-sample Nyquist frequency available to the pose scorer.
    signal = F.avg_pool2d(F.pad(signal, (1, 1, 1, 1), mode="replicate"), 3, 1)
    preview = torch.cat((signal, glare), dim=1)
    points = _canvas_points(source, PREVIEW_PERIOD)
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
            folded = sampled.reshape(len(batch), 3, MAX_ROWS, PREVIEW_PERIOD, MAX_COLUMNS, PREVIEW_PERIOD).sum((2, 4))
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
    chosen = anchors[scores(anchors).argmax()][None]
    directions = torch.cat((torch.eye(6, device=source.device), source.new_tensor([[1, 0, 0, 1, 0, 0]])))
    directions = torch.cat((directions[:1] * 0, directions, -directions))
    for radius in (.012, .005, .002):
        candidates = chosen + radius * directions
        rank = scores(candidates)
        rank[0] += .22
        chosen = candidates[rank.argmax()][None]
    return chosen


def _tiles(canvas: Tensor) -> Tensor:
    return (canvas[0].unfold(1, PERIOD, PERIOD).unfold(2, PERIOD, PERIOD)
            .permute(1, 2, 0, 3, 4).flatten(0, 1))


@torch.no_grad()
def fold_display(pipeline: StegaNetPipeline, rgb: np.ndarray, device: torch.device,
                 hints: tuple[float, ...] = (), *, refine: bool = True) -> DisplayFold:
    """Select geometry optically, then make one gated payload decision at the winning pose."""
    height, width = rgb.shape[:2]
    if width < MIN_GLASS_WIDTH or height < 384:
        raise ValueError("Display footprint is too small for a full-monitor fold")
    pipeline._sync_references()
    raster = np.ascontiguousarray(rgb)
    image = torch.from_numpy(raster).to(device).permute(2, 0, 1)[None].float() / 255
    glare = torch.from_numpy(_glare_weight(raster)).to(device)[None, None]
    scales = [1., 1920 / width, 960 / width]
    scales.extend(s for s in hints if s <= 2.1)
    scales = tuple(dict.fromkeys(round(scale * factor, 5) for scale in scales for factor in (1., .98, 1.02, .96, 1.04)
                                if 640 <= width * scale * factor <= MAX_COLUMNS * PERIOD
                                and height * scale * factor <= MAX_ROWS * PERIOD))
    if not scales:
        scales = (min(MAX_COLUMNS * PERIOD / width, MAX_ROWS * PERIOD / height),)
    pose = _choose_pose(pipeline, image, glare, scales) if refine else image.new_zeros((1, 6))
    points = _canvas_points(image, PERIOD)
    grid = _pose_grid(points.flatten(0, 1), pose).reshape(1, *points.shape)
    visible = (grid.abs() < 1).all(-1, keepdim=True).permute(0, 3, 1, 2)
    # Rectified glass is a rectangle in the source raster. Replication supplies
    # filter padding, while the visibility mask prevents it from contributing.
    sampled = F.grid_sample(torch.cat((image, glare), dim=1), grid, align_corners=False, padding_mode="border")
    mask = _tiles(visible)
    keep = mask.flatten(1).any(1)
    mask = mask[keep].float()
    tiles, soft_weight = _tiles(sampled)[keep].split((3, 1), dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    field, weight, orthogonal, raw, quiet = _denoise(pipeline, tiles, mask, soft_weight)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    denoise_ms = 1000 * (time.perf_counter() - started)

    decoder = pipeline.decoder
    folded = field / weight.clamp_min(.15)
    reliability = weight.clamp(max=1.)
    fperp1, fperp2 = torch.fft.fft2(orthogonal / weight.clamp_min(.15)).split(1, 1)
    neural = decoder.spectral_whiten(torch.fft.fft2(folded), fperp1, fperp2)
    optical = torch.fft.fft2(raw / quiet.clamp_min(.15))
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
    confidences = .85 * logits.abs().sigmoid() + .15 * carrier.confidences[0]
    pilot_spectrum = .6 * neural + .4 * optical[None, None]
    pilot = float(decoder.acquisition_scores(folded, pilot_spectrum)[1][0, 0, 0, 0])
    energy = float(decoder.in_band_energy_ratio(folded, pilot_spectrum))

    # Use well-observed tiles for the frozen presence head; pad and glare
    # cannot inflate its score. The optical decision still sees every tile.
    support = (mask * soft_weight).mean((1, 2, 3))
    indices = support.topk(min(6, len(tiles))).indices
    _, hidden, _ = pipeline.rectifier.coarse_geometry(tiles[indices])
    presence = float(pipeline.rectifier.presence_head(hidden).sigmoid().mean())
    identity = torch.eye(3, device=device)[None]
    result = _decision(pipeline, logits, confidences, identity, presence, pilot, energy, folded=True)
    scale = 1 / math.sqrt(float((1 + pose[0, 0]) * (1 + pose[0, 3]) - pose[0, 1] * pose[0, 2]))
    return DisplayFold(result, scale, aligned[0, 0].cpu().numpy(), len(tiles), float(mask.mean((1, 2, 3)).sum()),
                       denoise_ms)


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
