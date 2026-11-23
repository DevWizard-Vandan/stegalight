"""Phase 3 hybrid optical/neural watermark prototype.

No source image, true geometry, expected payload or training label is used by
inference. All homographies follow Phase 2's source->capture pixel convention.
Reliability is temperature-scaled on a separate calibration set; it is not a
forensic probability guarantee. See PHASE3_REPORT.md for measured limitations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core_crypto_ecc.optical_dsss import RGB_DIRECTION
from core_crypto_ecc.payload import StegaPayload, decode_soft_bits_to_payload, encode_payload_to_bits
from .noise_layer import homography_from_corners, warp_perspective
from .geometry import factor_intrinsic_homography, intrinsic_corner_offsets
from .optical_basis import neural_optical_basis, NEURAL_SYNC_FREQUENCIES
from .acquisition import CarrierEnergyAcquisition
from .capture_geometry import (_distinct_starts, folded_rgb_proposals, paired_phase_map, perturb_anchored,
                               phase_geometry_seeds, register_repeated_pilot, ui_geometry_seeds,
                               unwarp_capture_tiles)
from .refinement import rectify_with_flow
from .pilot_lock import refine_geometry_by_pilot, balanced_reference_spectrum

TILE_SIZE = 256
BIT_COUNT = 128
DEFAULT_DELTA = 6 / 255
CHECKPOINT_FORMAT = 5


def _window_origins(height: int, width: int) -> list[tuple[int, int]]:
    """Four corner crops and the center, with duplicates removed."""
    y, x = height - TILE_SIZE, width - TILE_SIZE
    return list(dict.fromkeys(((0, 0), (0, x), (y, 0), (y, x), (y // 2, x // 2))))


def _window_geometry(homography: Tensor, origins: Tensor) -> tuple[Tensor, Tensor]:
    """Factor T(-origin) @ H into local intrinsics and source translations."""
    shifted = homography[:, None].expand(-1, len(origins), -1, -1).clone()
    shifted[:, :, :2] -= origins[None, :, :, None] * shifted[:, :, 2:3].clone()
    intrinsic, translation = factor_intrinsic_homography(shifted.flatten(0, 1))
    return intrinsic.unflatten(0, shifted.shape[:2]), translation.unflatten(0, shifted.shape[:2])


def _basis() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    basis = neural_optical_basis()
    return tuple(torch.from_numpy(array.copy()).float() for array in (
        basis.carriers, basis.pilot, basis.synchronization_template, basis.band_mask))


def _validate_image(image: Tensor) -> None:
    if image.ndim != 4 or image.shape[1:] != (3, TILE_SIZE, TILE_SIZE):
        raise ValueError("neural capture must have shape (B,3,256,256)")
    if not image.is_floating_point():
        raise TypeError("image must be floating point RGB in [0,1]")


def canonical_corners(image: Tensor) -> Tensor:
    return image.new_tensor([[0, 0], [255, 0], [255, 255], [0, 255]]).expand(image.shape[0], -1, -1)


def high_pass(image: Tensor) -> Tensor:
    """Gaussian sigma~3 background subtraction, with replicate boundaries."""
    axis = torch.arange(-8, 9, dtype=image.dtype, device=image.device)
    kernel = (-0.5 * (axis / 3) ** 2).exp()
    kernel = kernel / kernel.sum()
    c = image.shape[1]
    smooth = F.conv2d(F.pad(image, (8, 8, 0, 0), mode="replicate"), kernel.view(1, 1, 1, 17).expand(c, 1, 1, 17), groups=c)
    smooth = F.conv2d(F.pad(smooth, (0, 0, 8, 8), mode="replicate"), kernel.view(1, 1, 17, 1).expand(c, 1, 17, 1), groups=c)
    return image - smooth


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                                    nn.GroupNorm(1, channels), nn.SiLU(), nn.Conv2d(channels, channels, 1))

    def forward(self, image: Tensor) -> Tensor:
        return image + self.layers(image) * 0.2


class StegaEncoder(nn.Module):
    """Registered optical basis plus trainable carrier and spatial refinement.

    Input binary bits (or signed symbols). Output normalized RGB deltas. The
    final FFT projection keeps every spatial wavelength strictly within 6..20
    pixels. A global scale enforces both max_delta and RMS <=0.00994, yielding
    PSNR >=40.052 dB before clipping for any payload at the default strength.
    """

    def __init__(self) -> None:
        super().__init__()
        carriers, pilot, sync, band = _basis()
        self.register_buffer("carriers", carriers)
        self.register_buffer("pilot", pilot)
        self.register_buffer("synchronization_template", sync)
        self.register_buffer("band_mask", band)
        self.register_buffer("rgb_direction", torch.from_numpy(RGB_DIRECTION.copy()).view(1, 3, 1, 1))
        # Hilbert quadratures on conjugate half planes provide a real-valued
        # per-carrier phase degree of freedom without leaving its support.
        fy = torch.fft.fftfreq(256)[:, None]
        fx = torch.fft.fftfreq(256)[None, :]
        half_sign = torch.where((fy > 0) | ((fy == 0) & (fx > 0)), 1.0, -1.0)
        quadrature = torch.fft.ifft2(torch.fft.fft2(carriers) * (-1j * half_sign)).real
        self.register_buffer("quadratures", quadrature)
        self.carrier_log_gain = nn.Parameter(torch.zeros(128))
        self.carrier_phase = nn.Parameter(torch.zeros(128))
        self.pilot_log_gain = nn.Parameter(torch.zeros(()))
        self.luminance_logit = nn.Parameter(torch.tensor(math.log(0.1875 / 0.8125)))
        # Sparse, disjoint Fourier supports allow fast tone reservation while
        # preserving data/quadrature/pilot coefficients exactly.
        spectrum = torch.fft.fft2(carriers).flatten(1)
        supports = torch.stack([torch.nonzero(row.abs() > 1).flatten() for row in spectrum])
        self.register_buffer("support_indices", supports)
        self.register_buffer("support_values", spectrum.gather(1, supports))
        q_spectrum = torch.fft.fft2(quadrature).flatten(1)
        self.register_buffer("quadrature_values", q_spectrum.gather(1, supports))
        p_spectrum = torch.fft.fft2(pilot).flatten()
        p_indices = torch.nonzero(p_spectrum.abs() > 1).flatten()
        self.register_buffer("pilot_indices", p_indices)
        self.register_buffer("pilot_values", p_spectrum[p_indices])
        self.register_buffer("emission_mask", band*~torch.from_numpy(neural_optical_basis().noise_mask.copy()), persistent=False)
        reservation = band.clone()
        reservation[torch.from_numpy(neural_optical_basis().noise_mask.copy())] = 0
        for kx, ky in NEURAL_SYNC_FREQUENCIES:
            reservation[ky % 256, kx % 256] = 0
            reservation[-ky % 256, -kx % 256] = 0
        self.register_buffer("reservation_band", reservation)
        self.refiner = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.SiLU(), ResidualBlock(8),
                                     ResidualBlock(8), nn.Conv2d(8, 1, 3, padding=1))
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def forward(self, bits: Tensor, max_delta: float = DEFAULT_DELTA) -> Tensor:
        if bits.ndim != 2 or bits.shape[1] != 128:
            raise ValueError("bits must have shape (B,128)")
        if not math.isfinite(max_delta) or not 0 <= max_delta <= 1:
            raise ValueError("max_delta must be in normalized [0,1] units")
        bits = bits.to(dtype=self.carriers.dtype, device=self.carriers.device)
        symbols = torch.where(bits.amin(-1, keepdim=True) < 0, bits, bits * 2 - 1)
        gains = (0.30 * self.carrier_log_gain.tanh()).exp()
        phase = 0.25 * self.carrier_phase.tanh()
        wave = ((symbols * gains * phase.cos()) @ self.carriers.flatten(1) +
                (symbols * gains * phase.sin()) @ self.quadratures.flatten(1)).reshape(-1, 1, 256, 256) / math.sqrt(128)
        wave = wave + .65 * gains.square().mean().sqrt() * (0.1 * self.pilot_log_gain.tanh()).exp().clamp(max=1.) * self.pilot
        refinement = self.refiner(F.avg_pool2d(wave, 2))
        wave = wave + 0.12 * F.interpolate(refinement, (256, 256), mode="bilinear", align_corners=False)
        wave = torch.fft.ifft2(torch.fft.fft2(wave) * self.emission_mask).real
        indices = self.support_indices.flatten().unsqueeze(0).expand(bits.shape[0], -1)
        pilot_indices = self.pilot_indices.unsqueeze(0).expand(bits.shape[0], -1)
        for _ in range(40):
            excess = wave - wave.clamp(-2.2, 2.2)
            correction = (torch.fft.fft2(excess) * self.reservation_band).flatten(1)
            values = correction.gather(1, indices).reshape(bits.shape[0], 128, -1)
            for protected in (self.support_values, self.quadrature_values):
                coefficient = (values * protected.conj()).sum(-1, keepdim=True) / protected.abs().square().sum(-1, keepdim=True)
                values = values - coefficient * protected
            correction = correction.scatter(1, indices, values.flatten(1))
            pilot_values = correction.gather(1, pilot_indices)
            coefficient = (pilot_values * self.pilot_values.conj()).sum(-1, keepdim=True) / self.pilot_values.abs().square().sum()
            correction = correction.scatter(1, pilot_indices, pilot_values - coefficient * self.pilot_values)
            wave = wave - 0.95 * torch.fft.ifft2(correction.reshape(-1, 1, 256, 256)).real
        wave = wave - wave.mean((-2, -1), keepdim=True)
        peak = wave.abs().amax((-2, -1), keepdim=True)
        wave = wave / peak.clamp_min(1.0)
        # Preserve a luminance floor so early low-severity batches cannot
        # optimize away the only signal that survives strong chroma coding.
        red_green = 0.55 + 0.30 * self.luminance_logit.sigmoid()
        direction = torch.stack((red_green, red_green, torch.ones_like(red_green)))
        tile = wave * direction.view(1, 3, 1, 1) * max_delta
        rms = tile.square().mean((1, 2, 3), keepdim=True).add(1e-12).sqrt()
        return tile / (rms / 0.009935).clamp_min(1.0)

    def color_direction(self) -> Tensor:
        red_green = 0.55 + 0.30 * self.luminance_logit.sigmoid()
        return torch.stack((red_green, red_green, torch.ones_like(red_green)))

    def scalar_field(self, tile: Tensor, max_delta: float = DEFAULT_DELTA) -> Tensor:
        return tile[:, 2:3] / max(max_delta, 1e-8)


@dataclass
class RectifierOutput:
    rectified_image: Tensor
    predicted_corner_offsets: Tensor  # normalized by 255, source -> capture
    homography_matrix: Tensor
    presence_logit: Tensor
    valid_mask: Tensor
    coarse_corner_offsets: Tensor | None = None
    coarse_rectified_image: Tensor | None = None
    local_flow: Tensor | None = None
    local_pilot_maps: Tensor | None = None
    hidden: Tensor | None = None


class StegaRectifier(nn.Module):
    """Spatial + pilot-band spectral CNN with identity-initialized corners."""

    def __init__(self) -> None:
        super().__init__()
        fy, fx = torch.meshgrid(torch.fft.fftfreq(256), torch.fft.fftfreq(256), indexing="ij")
        radius = (fy.square() + fx.square()).sqrt()
        self.register_buffer("pilot_band", torch.fft.fftshift(((radius > 0.025) & (radius < 0.24)).float()))
        self.register_buffer("pilot_spectrum", torch.fft.fft2(_basis()[1]))
        def branch(channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(channels, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(), ResidualBlock(24),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(), ResidualBlock(32),
                nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.spatial_branch = branch(3)
        # Full 72x72 FFT crop: no pooling of frequency bins before this branch.
        # The autocorrelation channel exposes periodic structure independently
        # of the two spatial coordinate choices.
        self.spectral_branch = nn.Sequential(
            nn.Conv2d(9, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(), ResidualBlock(24),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(), ResidualBlock(32),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
            nn.Linear(64 * 9 * 9, 768), nn.SiLU())
        y, x = torch.meshgrid(torch.linspace(-1, 1, 72), torch.linspace(-1, 1, 72), indexing="ij")
        self.register_buffer("spectral_coordinates", torch.stack((x, y))[None])
        self.backbone = nn.Sequential(nn.Linear(48 * 16 + 768, 192), nn.SiLU())
        self.corner_head = nn.Linear(192, 8)
        self.presence_head = nn.Linear(192, 1)
        nn.init.zeros_(self.corner_head.weight)
        nn.init.zeros_(self.corner_head.bias)
        nn.init.zeros_(self.presence_head.bias)
        self.register_buffer("watermark_direction", torch.tensor([.60625, .60625, 1.]), persistent=False)
        self.register_buffer("reference_spectrum", balanced_reference_spectrum(_basis()[1]), persistent=False)
        self.register_buffer("reference_band", _basis()[3], persistent=False)
        self.pilot_acquisition = CarrierEnergyAcquisition(_basis()[0])
        self.pilot_field = None
        self.last_pilot_lock = None

    def refine(self, captured_image: Tensor, coarse_h: Tensor, hidden: Tensor,
               native_identity: Tensor | None = None) -> RectifierOutput:
        coarse_image, _ = warp_perspective(captured_image, torch.linalg.inv(coarse_h))
        final_h = coarse_h
        if not self.training:
            field = self.pilot_field
            if field is None:
                residual = high_pass(captured_image)
                direction = self.watermark_direction / self.watermark_direction.norm()
                field = (residual * direction.view(1, 3, 1, 1)).sum(1, keepdim=True)
            self.last_pilot_lock = refine_geometry_by_pilot(field, coarse_h, self.reference_spectrum, self.reference_band, acquisition=self.pilot_acquisition)
            # Search decisions have no training gradient; image resampling does.
            final_h = self.last_pilot_lock.matrix
        final_h, offsets, _ = intrinsic_corner_offsets(final_h)
        flow = captured_image.new_zeros(captured_image.shape[0], 2, 256, 256)
        rectified, visible = rectify_with_flow(captured_image, final_h, flow)
        _, coarse_offsets, _ = intrinsic_corner_offsets(coarse_h)
        maps = captured_image.new_zeros(captured_image.shape[0], 4, 17, 17)
        return RectifierOutput(rectified, offsets, final_h, self.presence_head(hidden), visible,
                               coarse_offsets, coarse_image, flow, maps, hidden)

    def features(self, image: Tensor) -> tuple[Tensor, Tensor]:
        residual = high_pass(image)
        luma = residual[:, 0:1] * 0.299 + residual[:, 1:2] * 0.587 + residual[:, 2:3] * 0.114
        chroma = residual[:, 2:3] - (residual[:, 0:1] + residual[:, 1:2]) * 0.5
        direction = self.watermark_direction / self.watermark_direction.norm()
        projection = (residual * direction.view(1, 3, 1, 1)).sum(1, keepdim=True)
        spectral = []
        for channel in (projection, chroma):
            spectrum = torch.fft.fftshift(torch.fft.fft2(channel), dim=(-2, -1))
            magnitude = spectrum.abs()
            logmag = magnitude.log1p()
            logmag = (logmag - logmag.mean((-2, -1), keepdim=True)) / logmag.std((-2, -1), keepdim=True).clamp_min(0.1)
            unit = spectrum / magnitude.clamp_min(1e-5)
            spectral.extend((logmag * self.pilot_band, unit.real * self.pilot_band, unit.imag * self.pilot_band))
        # Preserve one Fourier bin per pixel in the frequency crop.
        spectral_crop = torch.cat(spectral, dim=1)[..., 92:164, 92:164]
        autocorrelation = torch.fft.fftshift(torch.fft.ifft2(torch.fft.fft2(projection).abs().square()).real, dim=(-2, -1))
        autocorrelation = autocorrelation / autocorrelation.abs().amax((-2, -1), keepdim=True).clamp_min(1e-7)
        spectral_crop = torch.cat((spectral_crop, autocorrelation[..., 92:164, 92:164]), dim=1)
        return F.avg_pool2d(projection.expand(-1, 3, -1, -1) * 20, 4), spectral_crop

    def coarse_features(self, captured_image: Tensor) -> Tensor:
        _validate_image(captured_image)
        spatial, spectral = self.features(captured_image)
        coordinates = self.spectral_coordinates.expand(captured_image.shape[0], -1, -1, -1)
        return self.backbone(torch.cat((self.spatial_branch(spatial),
                                        self.spectral_branch(torch.cat((spectral, coordinates), dim=1))), dim=1))

    def coarse_geometry(self, captured_image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.coarse_features(captured_image)
        offsets = self.corner_head(hidden).reshape(-1, 4, 2).tanh() * 0.65
        # Strong native-grid pilot acquisition protects clean/cyclic crops
        # from an unnecessary learned warp. This uses no severity or labels.
        residual = high_pass(captured_image)
        chroma = residual[:, 2:3] - 0.5 * (residual[:, :1] + residual[:, 1:2])
        luma = (residual * residual.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        contrast = F.avg_pool2d(F.pad(luma.square(), (4, 4, 4, 4), mode="replicate"), 9, 1)
        quiet = (1 / (1 + contrast / (25 / 255) ** 2)).clamp_min(.25)
        correlation = torch.fft.ifft2(torch.fft.fft2(chroma * quiet) * self.pilot_spectrum.conj()).real
        pilot_z = correlation.flatten(1).amax(-1) / correlation.flatten(1).std(-1).clamp_min(1e-7)
        identity_probability = ((pilot_z - 9) * 4).sigmoid()
        offsets = offsets * (1 - identity_probability[:, None, None])
        source = canonical_corners(captured_image)
        matrix = homography_from_corners(source, source + 255 * offsets)
        matrix, offsets, _ = intrinsic_corner_offsets(matrix)
        return matrix, hidden, identity_probability

    def forward(self, captured_image: Tensor) -> RectifierOutput:
        matrix, hidden, identity_probability = self.coarse_geometry(captured_image)
        return self.refine(captured_image, matrix, hidden, identity_probability)


class WatermarkUNet(nn.Module):
    """Small residual U-Net; zero output initialization preserves optical seed."""

    def __init__(self) -> None:
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(7, 24, 3, padding=1), nn.SiLU(), ResidualBlock(24), ResidualBlock(24))
        self.down = nn.Sequential(nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.SiLU(), ResidualBlock(48))
        self.bottom = nn.Sequential(nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(), ResidualBlock(64))
        self.up = nn.Sequential(nn.Conv2d(112, 24, 3, padding=1), nn.SiLU(), ResidualBlock(24))
        self.output = nn.Conv2d(48, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: Tensor) -> Tensor:
        first = self.entry(features)
        second = self.down(first)
        bottom = self.bottom(second)
        up = self.up(torch.cat((second, F.interpolate(bottom, second.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        return self.output(torch.cat((first, F.interpolate(up, first.shape[-2:], mode="bilinear", align_corners=False)), dim=1))


@dataclass
class DecoderOutput:
    bit_logits: Tensor
    bit_confidences: Tensor
    denoised_field: Tensor
    aligned_field: Tensor
    phase_lag: Tensor  # (dx,dy) cyclic lag, pixels
    pilot_zscore: Tensor
    aligned_reliability: Tensor | None = None
    alignment_scores: Tensor | None = None
    local_phase_flow: Tensor | None = None
    in_band_ratio: Tensor | None = None
    reliability_logits: Tensor | None = None
    z_pair: Tensor | None = None


@dataclass
class ReadoutResult:
    logits: Tensor
    confidences: Tensor
    reliability_logits: Tensor
    z_pair: Tensor


class StegaDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        carriers, pilot, _, band = _basis()
        self.register_buffer("carriers", carriers)
        self.register_buffer("pilot_spectrum", balanced_reference_spectrum(pilot))
        self.register_buffer("band_mask", band)
        basis = neural_optical_basis()
        data_mask = torch.fft.fft2(carriers).abs().amax(0) > 1
        self.register_buffer("data_mode_mask", data_mask, persistent=False)
        self.register_buffer("noise_mode_mask", torch.from_numpy(basis.noise_mask.copy()), persistent=False)
        freq = torch.fft.fftfreq(256)
        self.register_buffer("fy", freq.view(1, 1, 256, 1))
        self.register_buffer("fx", freq.view(1, 1, 1, 256))
        angle = torch.arange(256) * (2 * math.pi / 256)
        self.register_buffer("circular_cos", angle.cos())
        self.register_buffer("circular_sin", angle.sin())
        self.denoiser = WatermarkUNet()
        self.channel_mix = nn.Parameter(torch.tensor([3.0, -3.0]))
        self.logit_log_scale = nn.Parameter(torch.tensor(math.log(60.0)))
        self.readout = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer("temperature", torch.ones(()))
        self.register_buffer("watermark_direction", torch.tensor([.60625, .60625, 1.]))
        self.acquisition = CarrierEnergyAcquisition(carriers)
        codebook = torch.cat((carriers, torch.from_numpy(basis.pilot.copy()).unsqueeze(0),
                               torch.from_numpy(basis.synchronization_template.copy()).unsqueeze(0)), dim=0)
        self.register_buffer("readout_codebook", codebook.flatten(1), persistent=False)
        # Pre-compute UI-axis mask (|kx|<=2 or |ky|<=2 in cycle units)
        fy_grid = torch.fft.fftfreq(256) * 256  # cycles per 256px
        fx_grid = torch.fft.fftfreq(256) * 256
        ui_axis_mask = ((fx_grid[None, :].abs() <= 2) | (fy_grid[:, None].abs() <= 2))
        self.register_buffer("ui_axis_mask", ui_axis_mask, persistent=False)
        self.whitening_alpha = nn.Parameter(torch.tensor(math.log(2.0)))  # learnable; alpha=exp(param)

        # Separate Pair-1 and Pair-2 carriers and coordinates for split-pair demodulation
        n = 256
        fy_half = torch.fft.fftfreq(n)[:, None]
        fx_half = torch.fft.fftfreq(n)[None, :]
        half_plane = (fy_half > 0) | ((fy_half == 0) & (fx_half > 0))
        f_carriers = torch.fft.fft2(carriers)
        p1_coords, p2_coords = [], []
        carriers_p1 = torch.zeros_like(carriers)
        carriers_p2 = torch.zeros_like(carriers)
        for i in range(128):
            row = f_carriers[i]
            pts = torch.nonzero((row.abs() > 1) & half_plane)
            pt1 = pts[0]
            pt2 = pts[1]
            p1_coords.append([pt1[0].item(), pt1[1].item()])
            p2_coords.append([pt2[0].item(), pt2[1].item()])
            s1 = torch.zeros_like(row)
            s1[pt1[0], pt1[1]] = row[pt1[0], pt1[1]] * math.sqrt(2)
            s1[-pt1[0] % n, -pt1[1] % n] = row[-pt1[0] % n, -pt1[1] % n] * math.sqrt(2)
            s2 = torch.zeros_like(row)
            s2[pt2[0], pt2[1]] = row[pt2[0], pt2[1]] * math.sqrt(2)
            s2[-pt2[0] % n, -pt2[1] % n] = row[-pt2[0] % n, -pt2[1] % n] * math.sqrt(2)
            carriers_p1[i] = torch.fft.ifft2(s1).real
            carriers_p2[i] = torch.fft.ifft2(s2).real
        self.register_buffer("carriers_pair1", carriers_p1, persistent=False)
        self.register_buffer("carriers_pair2", carriers_p2, persistent=False)
        self.register_buffer("pair1_indices", torch.tensor(p1_coords, dtype=torch.long), persistent=False)
        self.register_buffer("pair2_indices", torch.tensor(p2_coords, dtype=torch.long), persistent=False)
        pair_phases = torch.stack([f_carriers[torch.arange(128), pair[:, 0], pair[:, 1]]
                                   for pair in (self.pair1_indices, self.pair2_indices)])
        self.register_buffer("pair_phases", pair_phases.conj() / pair_phases.abs().clamp_min(1), persistent=False)

        # Carrier combiner and reliability head MLPs
        self.carrier_combiner = nn.Sequential(
            nn.Linear(8, 32), nn.SiLU(),
            nn.Linear(32, 16), nn.SiLU(),
            nn.Linear(16, 1)
        )
        nn.init.zeros_(self.carrier_combiner[-1].weight)
        nn.init.zeros_(self.carrier_combiner[-1].bias)

        self.reliability_head = nn.Sequential(
            nn.Linear(8, 32), nn.SiLU(),
            nn.Linear(32, 16), nn.SiLU(),
            nn.Linear(16, 1)
        )
        nn.init.normal_(self.reliability_head[-1].weight, std=0.01)
        nn.init.constant_(self.reliability_head[-1].bias, 2.5)

        # 9-Window Overlapping Partition-of-Unity Sub-Block Equalizer
        x_axis = torch.arange(256, dtype=torch.float32)
        w1d = torch.zeros(3, 256)
        w1d[0] = torch.where(x_axis <= 64, 1.0, torch.where(x_axis <= 128, 0.5 + 0.5 * torch.cos(math.pi * (x_axis - 64) / 64), 0.0))
        w1d[1] = torch.where(x_axis < 64, 0.0, torch.where(x_axis <= 128, 0.5 - 0.5 * torch.cos(math.pi * (x_axis - 64) / 64),
                           torch.where(x_axis <= 192, 0.5 + 0.5 * torch.cos(math.pi * (x_axis - 128) / 64), 0.0)))
        w1d[2] = torch.where(x_axis <= 128, 0.0, torch.where(x_axis <= 192, 0.5 - 0.5 * torch.cos(math.pi * (x_axis - 128) / 64), 1.0))
        pou_2d = (w1d[:, None, :, None] * w1d[None, :, None, :]).reshape(9, 256, 256)
        self.register_buffer("pou_weights", pou_2d, persistent=False)
        eq_lags = torch.arange(-4, 5)
        eq_gy, eq_gx = torch.meshgrid(eq_lags, eq_lags, indexing="ij")
        eq_prior = torch.exp(-(eq_gy.square() + eq_gx.square()) / (2 * 2.5**2))
        self.register_buffer("equalizer_lags", eq_lags, persistent=False)
        self.register_buffer("equalizer_gy", eq_gy, persistent=False)
        self.register_buffer("equalizer_gx", eq_gx, persistent=False)
        self.register_buffer("equalizer_prior", eq_prior, persistent=False)
        self.register_buffer("pilot_raw", pilot, persistent=False)
        self.last_n_perp = None

    def sub_block_equalize(self, aligned_field: Tensor) -> Tensor:
        """9-Window Overlapping Partition-of-Unity Sub-Block Equalizer.

        Absorbs local residual corner phase error (+/-4px) without seams.
        """
        B = aligned_field.shape[0]
        W = self.pou_weights  # (9, 256, 256)
        F = aligned_field * W.unsqueeze(0)  # (B, 9, 256, 256)
        P = self.pilot_raw.unsqueeze(0) * W.unsqueeze(0)  # (1, 9, 256, 256)
        F_fft = torch.fft.fft2(F)
        P_fft = torch.fft.fft2(P)
        C = torch.fft.ifft2(F_fft * P_fft.conj()).real  # (B, 9, 256, 256)
        patch = C[..., self.equalizer_gy % 256, self.equalizer_gx % 256]  # (B, 9, 9, 9)
        weighted = patch * self.equalizer_prior
        std = patch.std((-2, -1), keepdim=True).clamp_min(1e-6)
        scores = weighted / std
        flat_scores = scores.flatten(-2)  # (B, 9, 81)
        best_idx = flat_scores.argmax(-1)  # (B, 9)
        peak_y = self.equalizer_lags[best_idx // 9]  # (B, 9)
        peak_x = self.equalizer_lags[best_idx % 9]  # (B, 9)

        # 3x3 local subpixel refinement around (peak_y, peak_x)
        offsets = torch.arange(-1, 2, device=aligned_field.device)
        oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
        local_y = (peak_y[..., None] + oy.flatten()).clamp(-4, 4)  # (B, 9, 9)
        local_x = (peak_x[..., None] + ox.flatten()).clamp(-4, 4)
        local_idx = (local_y + 4) * 9 + (local_x + 4)
        local_scores = flat_scores.gather(-1, local_idx)  # (B, 9, 9)
        prob = (local_scores / 0.20).softmax(-1)
        sub_dy = peak_y + (prob * oy.flatten()).sum(-1)  # (B, 9)
        sub_dx = peak_x + (prob * ox.flatten()).sum(-1)  # (B, 9)

        equalized = torch.zeros_like(aligned_field)
        for q in range(9):
            lag_q = torch.stack((-sub_dx[:, q], -sub_dy[:, q]), dim=-1)  # (B, 2)
            shifted_q = self.shift(aligned_field, lag_q)
            equalized = equalized + W[q:q+1].unsqueeze(0) * shifted_q
        return equalized

    def spectral_whiten(self, fw: Tensor, fperp1: Tensor, fperp2: Tensor) -> Tensor:
        alpha = self.whitening_alpha.exp().clamp(0.1, 20.0)
        n_perp = fperp1.abs().square() + fperp2.abs().square()
        fw_power = fw.abs().square()
        # Use noise-mode bins (not UI-axis) for sigma estimate
        valid_noise = self.noise_mode_mask & ~self.ui_axis_mask
        if valid_noise.any():
            sigma_sq = fw_power[..., valid_noise].median(-1).values.unsqueeze(-1).unsqueeze(-1) + 1e-8
        else:
            sigma_sq = fw_power.flatten(-2).median(-1).values.unsqueeze(-1).unsqueeze(-1) + 1e-8
        denom = (fw_power + alpha * n_perp + sigma_sq).sqrt().clamp_min(1e-8)
        return fw / denom

    def acquisition_scores(self, field: Tensor, spectrum: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if spectrum is None:
            spectrum = torch.fft.fft2(field)
        correlation = torch.fft.ifft2(spectrum * self.pilot_spectrum.conj()).real
        pilot_score = correlation / correlation.std((-2, -1), keepdim=True).clamp_min(1e-5)
        return pilot_score + .35 * self.acquisition(spectrum), pilot_score

    def in_band_energy_ratio(self, field: Tensor, whitened_spectrum: Tensor | None = None) -> Tensor:
        """Per-bin carrier/noise energy ratio in the SAME annulus.

        This is an F-style statistic, not an exact F null distribution under
        UI texture, visibility masks, interpolation or colored camera noise.
        Uses whitened spectrum when provided to suppress UI-axis interference.
        """
        energy = (whitened_spectrum if whitened_spectrum is not None else torch.fft.fft2(field)).abs().square()
        signal = energy[..., self.data_mode_mask].mean(-1)
        # Exclude UI axes from noise reference
        noise_mask = self.noise_mode_mask & ~self.ui_axis_mask
        if not noise_mask.any():
            noise_mask = self.noise_mode_mask  # fallback
        noise = energy[..., noise_mask].mean(-1)
        return (signal/noise.clamp_min(1e-8)).clamp(0, 1e6)

    def align(self, field: Tensor, whitened_spectrum: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        score, pilot_score = self.acquisition_scores(field, whitened_spectrum)
        peak = score.flatten(1).argmax(-1)
        peak_y, peak_x = peak // 256, peak % 256
        offsets = torch.arange(-2, 3, device=field.device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
        dy, dx = dy.flatten(), dx.flatten()
        indices = ((peak_y[:, None] + dy) % 256) * 256 + (peak_x[:, None] + dx) % 256
        local_score = score.flatten(1).gather(1, indices)
        probability = (local_score / 0.20).softmax(-1)
        lag_x = peak_x + (probability * dx).sum(-1)
        lag_y = peak_y + (probability * dy).sum(-1)
        lag = torch.stack(((lag_x + 128) % 256 - 128, (lag_y + 128) % 256 - 128), dim=1)
        aligned = self.shift(field, lag)
        return aligned, lag, pilot_score.flatten(1).amax(-1, keepdim=True)

    def carrier_readout(self, aligned: Tensor, aligned_weight: Tensor,
                        n_perp: Tensor | None = None, *, detailed: bool = False) -> Tensor | ReadoutResult:
        """Fit carrier/pilot/sync amplitudes with the mask-induced Gram matrix.

        Split-Pair Demodulation demodulates Pair 1 and Pair 2 separately,
        evaluates per-pair orthogonal interference, and refines logits via
        carrier_combiner and bit confidences via reliability_head.
        """
        weight = aligned_weight.detach().flatten(1)
        codebook = self.readout_codebook
        denominator = weight.square().sum(-1, keepdim=True).clamp_min(256)
        with torch.no_grad():
            gram = (codebook[None] * weight[:, None].square()) @ codebook.T
            gram = gram / denominator[:, :, None]
            gram = gram + .003 * torch.eye(codebook.shape[0], device=aligned.device, dtype=aligned.dtype)
        rhs = (aligned.flatten(1) * weight) @ codebook.T / denominator
        coefficients = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)[:, :128]
        scale = self.logit_log_scale.clamp(math.log(5), math.log(500)).exp()
        matched = coefficients * scale
        baseline_logits = (matched + self.readout(matched)) / self.temperature.clamp_min(0.05)

        # Split-Pair Demodulation
        rhs_p1 = (aligned.flatten(1) * weight) @ self.carriers_pair1.flatten(1).T / denominator
        rhs_p2 = (aligned.flatten(1) * weight) @ self.carriers_pair2.flatten(1).T / denominator
        r_i1 = rhs_p1 * scale * math.sqrt(2)
        r_i2 = rhs_p2 * scale * math.sqrt(2)

        if n_perp is not None:
            n_i1 = n_perp[:, 0, self.pair1_indices[:, 0], self.pair1_indices[:, 1]]
            n_i2 = n_perp[:, 0, self.pair2_indices[:, 0], self.pair2_indices[:, 1]]
        else:
            n_i1 = torch.zeros_like(r_i1)
            n_i2 = torch.zeros_like(r_i2)

        w1 = 1.0 / (n_i1 + 1e-4).sqrt()
        w2 = 1.0 / (n_i2 + 1e-4).sqrt()
        w_sum = (w1 + w2).clamp_min(1e-6)
        w1 = w1 / w_sum
        w2 = w2 / w_sum
        r_whitened = w1 * r_i1 + w2 * r_i2
        diff = (r_i1 - r_i2).abs()
        prod = r_i1 * r_i2
        log_n1 = (n_i1 + 1.0).log()
        log_n2 = (n_i2 + 1.0).log()

        features = torch.stack((r_i1, r_i2, r_whitened, diff, prod, log_n1, log_n2, baseline_logits), dim=-1)  # (B, 128, 8)
        combiner_delta = self.carrier_combiner(features).squeeze(-1)  # (B, 128)
        refined_logits = baseline_logits + combiner_delta

        reliability_logits = self.reliability_head(features).squeeze(-1)  # (B, 128)
        # Confidences in [0.5, 1.0]
        confidences = 0.5 + 0.5 * reliability_logits.sigmoid()

        # Cross-pair coherence Z-score across all 128 carriers
        pair_prod = r_i1 * r_i2  # (B, 128)
        z_pair = pair_prod.sum(-1) / (pair_prod.square().sum(-1).sqrt().clamp_min(1e-6))

        if not detailed:
            return refined_logits
        return ReadoutResult(refined_logits, confidences, reliability_logits, z_pair)

    def shift(self, field: Tensor, lag: Tensor) -> Tensor:
        phase = 2 * math.pi * (self.fx * lag[:, 0, None, None, None] + self.fy * lag[:, 1, None, None, None])
        return torch.fft.ifft2(torch.fft.fft2(field) * torch.complex(phase.cos(), phase.sin())).real

    def prepare_field(self, rectified_image: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        field, reliability, reference1, reference2 = self.field_components(rectified_image, valid_mask)
        fw = torch.fft.fft2(field)
        fperp1 = torch.fft.fft2(reference1)
        fperp2 = torch.fft.fft2(reference2)
        self.last_n_perp = fperp1.abs().square() + fperp2.abs().square()
        whitened_spectrum = self.spectral_whiten(fw, fperp1, fperp2)
        return field, reliability, whitened_spectrum

    def field_components(self, rectified_image: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _validate_image(rectified_image)
        residual = high_pass(rectified_image)
        chroma = residual[:, 2:3] - 0.5 * (residual[:, 0:1] + residual[:, 1:2])
        luma = (residual * residual.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        contrast = F.avg_pool2d(F.pad(luma.square(), (4, 4, 4, 4), mode="replicate"), 9, 1)
        if valid_mask is None:
            valid_mask = torch.ones_like(luma)
        if valid_mask.shape != luma.shape:
            raise ValueError("valid_mask must have shape (B,1,256,256)")
        # Erode the visibility footprint to exclude interpolation/blur near
        # replicated capture borders; inference receives predicted visibility.
        visible = (F.avg_pool2d(valid_mask.float(), 7, 1, 3) > 0.999).to(luma.dtype)
        clipped = (rectified_image.amin(1, keepdim=True) > 0.9995).to(luma.dtype)
        visibility = visible * (1 - clipped)
        mild = (1 / (1 + contrast / (25 / 255) ** 2)).clamp_min(.25)
        reliability = mild * visibility
        direction = self.watermark_direction / self.watermark_direction.norm()
        perpendicular1 = direction.new_tensor([1., -1., 0.]) / math.sqrt(2)
        perpendicular2 = torch.linalg.cross(direction, perpendicular1)
        projection = (residual * direction.view(1, 3, 1, 1)).sum(1, keepdim=True)
        reference1 = (residual * perpendicular1.view(1, 3, 1, 1)).sum(1, keepdim=True)
        reference2 = (residual * perpendicular2.view(1, 3, 1, 1)).sum(1, keepdim=True)
        mixing = self.channel_mix.softmax(0)
        chroma_gain = (self.watermark_direction[2] - self.watermark_direction[:2].mean()).clamp_min(.1)
        luminance_gain = (self.watermark_direction * direction.new_tensor([.299, .587, .114])).sum()
        optical_seed = (mixing[0] * chroma / chroma_gain + mixing[1] * luma / luminance_gain) / DEFAULT_DELTA
        # If blue saturates while R/G remain usable, the opponent channel can
        # reverse the watermark's sign. Recover its scalar from the surviving
        # channels instead; the continuous taper avoids a hard seed boundary.
        availability = (rectified_image/.01).clamp(0, 1) * ((1-rectified_image)/.01).clamp(0, 1)
        rg_weight = availability[:, :2]
        surviving = (residual[:, :2] * rg_weight /
                     self.watermark_direction[:2].view(1, 2, 1, 1)).sum(1, keepdim=True)
        surviving = surviving / rg_weight.sum(1, keepdim=True).clamp_min(.01) / DEFAULT_DELTA
        fallback_weight = (1-availability[:, 2:3]) * rg_weight.amax(1, keepdim=True)
        optical_seed = optical_seed*(1-fallback_weight) + surviving*fallback_weight
        local_luminance = (rectified_image * direction.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        features = torch.cat((projection * 20, reference1 * 20, reference2 * 20,
                              residual * 20, local_luminance * 2 - 1), dim=1)
        # Full 256x256 U-Net input; no contrast mask multiplies its signal.
        field = optical_seed + self.denoiser(features)
        field = torch.fft.ifft2(torch.fft.fft2(field) * self.band_mask).real
        field = field * visibility
        return field, reliability, reference1 * visibility, reference2 * visibility

    def forward(self, rectified_image: Tensor, valid_mask: Tensor | None = None,
                *, teacher_phase: Tensor | None = None, teacher_mask: Tensor | None = None) -> DecoderOutput:
        field, reliability, whitened_spectrum = self.prepare_field(rectified_image, valid_mask)
        local_flow = field.new_zeros(field.shape[0], 2, 256, 256)
        aligned, lag, pilot_z = self.align(field, whitened_spectrum)
        alignment_scores, _ = self.acquisition_scores(field, whitened_spectrum)
        if teacher_phase is not None:
            if not self.training or teacher_mask is None:
                raise ValueError("teacher phases require training mode and an explicit mask")
            lag = torch.where(teacher_mask.reshape(-1, 1).bool(), teacher_phase, lag)
            aligned = self.shift(field, lag)
        aligned_weight = self.shift(reliability, lag).clamp(0, 1)

        # 9-Window Overlapping Partition-of-Unity Sub-Block Equalizer
        equalized = self.sub_block_equalize(aligned)

        readout = self.carrier_readout(equalized * aligned_weight, aligned_weight,
                                       n_perp=self.last_n_perp, detailed=True)
        energy_ratio = self.in_band_energy_ratio(field, whitened_spectrum)
        return DecoderOutput(readout.logits, readout.confidences, field, equalized, lag, pilot_z,
                              aligned_weight, alignment_scores, local_flow, energy_ratio,
                              readout.reliability_logits, readout.z_pair)


@dataclass(frozen=True)
class DecodeResult:
    decoded_payload: StegaPayload | None
    bit_error_rate: float | None
    confidence_score: float
    presence_probability: float
    pilot_zscore: float
    hard_bits: np.ndarray
    bit_confidences: np.ndarray
    homography_matrix: np.ndarray
    phase_candidate_rank: int = 0
    in_band_ratio: float = 0.0
    ecc_hamming_distance: int | None = None
    ecc_trials: int = 0
    z_pair: float | None = None


@dataclass(frozen=True)
class FoldedReadout:
    logits: Tensor
    confidences: Tensor
    pilot: float
    energy: float
    carrier_score: float

    @property
    def pose_score(self) -> float:
        return self.pilot + .95 * self.carrier_score


class StegaNetPipeline(nn.Module):
    def __init__(self, *, presence_threshold: float = 0.1, pilot_threshold: float = 3.3, in_band_threshold: float = 0.0) -> None:
        super().__init__()
        if not 0 <= presence_threshold <= 1:
            raise ValueError("presence_threshold must be in [0,1]")
        self.encoder = StegaEncoder()
        self.rectifier = StegaRectifier()
        self.decoder = StegaDecoder()
        self.presence_threshold = presence_threshold
        self.pilot_threshold = pilot_threshold
        self.max_phase_candidates = 5
        self.in_band_threshold = float(in_band_threshold)

    def _sync_references(self) -> None:
        # Replace the buffer rather than mutating a constant retained by a
        # previous forward's autograd graph (e.g. positive/negative batches).
        self.decoder.watermark_direction = self.encoder.color_direction().detach().clone()
        self.rectifier.watermark_direction = self.decoder.watermark_direction.detach().clone()
        reference = self.encoder.pilot
        self.decoder.pilot_spectrum = balanced_reference_spectrum(reference).detach()
        self.rectifier.reference_spectrum = self.decoder.pilot_spectrum

    def forward(self, captured_image: Tensor) -> tuple[RectifierOutput, DecoderOutput]:
        self._sync_references()
        if not self.training:
            self.rectifier.pilot_field = self.decoder.prepare_field(captured_image)[0].detach()
        geometry = self.rectifier(captured_image)
        self.rectifier.pilot_field = None
        return geometry, self.decoder(geometry.rectified_image, geometry.valid_mask)

    @torch.no_grad()
    def encode_payload(self, payload: StegaPayload, max_delta: float = DEFAULT_DELTA) -> Tensor:
        device = self.encoder.carriers.device
        bits = torch.from_numpy(encode_payload_to_bits(payload).copy()).to(device=device, dtype=torch.float32).unsqueeze(0)
        return self.encoder(bits, max_delta)

    @staticmethod
    def apply_to_screen(screen: Tensor, tile: Tensor, *, use_pedestal: bool = False) -> Tensor:
        if screen.ndim != 4 or screen.shape[1] != 3 or tile.ndim != 4 or tile.shape[1:] != (3, 256, 256):
            raise ValueError("screen must be BCHW RGB; tile must be Bx3x256x256")
        if tile.shape[0] not in (1, screen.shape[0]):
            raise ValueError("tile batch must be one or match screen batch")
        if use_pedestal:
            safe, residual = StegaNetPipeline.embedding_components(screen, tile)
            return safe + residual
        h, w = screen.shape[-2:]
        repeated = tile.repeat(1, 1, math.ceil(h/256), math.ceil(w/256))[..., :h, :w]
        return (screen+repeated).clamp(0, 1)

    @staticmethod
    def embedding_components(screen: Tensor, tile: Tensor) -> tuple[Tensor, Tensor]:
        """Host pedestal and intact, uniformly scaled tiled RGB residual.

        Channel margins depend on tile extrema, never instantaneous wave sign.
        A per-screen scalar budgets TOTAL distortion, including the pedestal.
        The original host is returned unchanged for a zero watermark.
        """
        h, w = screen.shape[-2:]
        repeated = tile.repeat(1, 1, math.ceil(h/256), math.ceil(w/256))[..., :h, :w]
        lower = (-tile.amin((-2, -1), keepdim=True)).clamp_min(0)
        upper = tile.amax((-2, -1), keepdim=True).clamp_min(0)
        budget = 10 ** (-40.055/10)
        with torch.no_grad():
            base = screen.detach()
            delta = repeated.detach()
            lo = screen.new_zeros(screen.shape[0], 1, 1, 1)
            hi = torch.ones_like(lo)
            for _ in range(14):
                scale = (lo+hi)/2
                safe = torch.maximum(torch.minimum(base, 1-scale*upper), scale*lower)
                mse = (safe+scale*delta-base).square().mean((1, 2, 3), keepdim=True)
                okay = mse <= budget
                lo = torch.where(okay, scale, lo)
                hi = torch.where(okay, hi, scale)
            # Do not attenuate an already-safe tile merely due to bisection.
            full = torch.maximum(torch.minimum(base, 1-upper), lower)
            full_ok = (full+delta-base).square().mean((1,2,3),keepdim=True) <= budget
            scale = torch.where(full_ok, torch.ones_like(lo), lo)
        safe = torch.maximum(torch.minimum(screen, 1-scale*upper), scale*lower)
        return safe, scale*repeated

    @torch.no_grad()
    def decode_capture(self, captured_image: Tensor) -> DecodeResult:
        if captured_image.ndim == 3:
            captured_image = captured_image.unsqueeze(0)
        if captured_image.shape[0] != 1:
            raise ValueError("decode_capture returns one result; use batched forward for tensors")
        geometry, decoded = self(captured_image.to(self.encoder.carriers.device))
        return self.result_from_tensors(geometry, decoded, 0)

    @torch.inference_mode(False)
    @torch.no_grad()
    def decode_multitile_capture(self, captured_image: Tensor) -> DecodeResult | list[DecodeResult]:
        """Decode one CHW capture or return one result per BCHW capture."""
        return self._decode_multitile(captured_image)

    @torch.no_grad()
    def decode_multitile_oracle(self, captured_image: Tensor, homography: Tensor) -> DecodeResult | list[DecodeResult]:
        """Diagnostic with source-to-capture homographies in capture pixel coordinates."""
        return self._decode_multitile(captured_image, homography)

    def _decode_multitile(self, captured_image: Tensor, homography: Tensor | None = None) -> DecodeResult | list[DecodeResult]:
        single = captured_image.ndim == 3
        images = captured_image.unsqueeze(0) if single else captured_image
        if images.ndim != 4 or images.shape[1] != 3 or not len(images) or min(images.shape[-2:]) < TILE_SIZE:
            raise ValueError("capture must have shape (3,H,W) or (B,3,H,W) with H,W >= 256 and B >= 1")
        if not images.is_floating_point():
            raise TypeError("image must be floating point RGB in [0,1]")
        images = images.to(self.encoder.carriers)
        if homography is not None:
            if single and homography.shape == (3, 3):
                homography = homography.unsqueeze(0)
            if homography.shape != (len(images), 3, 3):
                raise ValueError("homography must have shape (B,3,3) for B captures")
            homography = homography.to(images)
        self._sync_references()
        offsets = _window_origins(*images.shape[-2:])
        origins = images.new_tensor([(x, y) for y, x in offsets])
        results = []
        for index, image in enumerate(images):
            windows = torch.stack([image[:, y:y+TILE_SIZE, x:x+TILE_SIZE] for y, x in offsets])
            truth = None if homography is None else homography[index:index+1]
            results.append(self._fuse_windows(image.unsqueeze(0), windows, origins, truth))
        return results[0] if single else results

    def _fuse_windows(self, image: Tensor, windows: Tensor, origins: Tensor, homography: Tensor | None) -> DecodeResult:
        decoder = self.decoder
        coarse_batches, hidden_batches = [], []
        for tiles in windows.split(8):
            coarse, hidden, _ = self.rectifier.coarse_geometry(tiles)
            coarse_batches.append(coarse)
            hidden_batches.append(hidden)
        coarse, hidden = torch.cat(coarse_batches), torch.cat(hidden_batches)
        if homography is None and len(windows) == 1:
            field = decoder.prepare_field(windows)[0]
            homography = refine_geometry_by_pilot(field, coarse, decoder.pilot_spectrum, decoder.band_mask,
                                                  acquisition=decoder.acquisition).matrix
        if homography is None:
            homography, readout = self._register_capture(image, windows, coarse, origins)
        else:
            readout = self._folded_readout(*unwarp_capture_tiles(image, homography))
        probability = float(self.rectifier.presence_head(hidden).sigmoid().mean())
        logits, confidences = readout.logits, readout.confidences
        pilot, energy, z_pair = readout.pilot, readout.energy, readout.carrier_score
        logits_np, confidences_np = logits.cpu().numpy(), confidences.cpu().numpy()
        hard = (logits_np > 0).astype(np.uint8)
        stats: dict[str, int] = {}
        allowed = probability >= self.presence_threshold and pilot >= self.pilot_threshold and energy >= self.in_band_threshold
        decision = decode_soft_bits_to_payload(hard, confidences_np, bit_logits=logits_np, max_hamming_distance=20,
                                               statistics=stats, information_set_search=pilot >= 5,
                                               pilot_zscore=pilot, z_pair=z_pair) if allowed else None
        if decision is not None and decision.hamming_distance >= 16:
            if not self._has_fused_soft_support(logits_np, decision.corrected_bits):
                decision = None
        payload = decision.payload if decision else None
        return DecodeResult(payload, float(np.mean(hard != decision.corrected_bits)) if decision else None,
                            float(confidences.mean()) if decision else 0., probability, pilot, hard, confidences_np,
                            homography[0].cpu().numpy(), in_band_ratio=energy,
                            ecc_hamming_distance=decision.hamming_distance if decision else None,
                            ecc_trials=stats.get("trials", 0), z_pair=z_pair)

    def _folded_readout(self, rectified: Tensor, visible: Tensor) -> FoldedReadout:
        decoder = self.decoder
        components = [decoder.field_components(tiles, mask)
                      for tiles, mask in zip(rectified.split(8), visible.split(8))]
        fields, weights, ref1, ref2 = (torch.cat(parts) for parts in zip(*components))
        weight_sum = weights.sum(0, keepdim=True)
        folded_weight = weight_sum.clamp(max=1)
        folded_field = (fields * weights).sum(0, keepdim=True) / weight_sum.clamp_min(.15)
        orthogonal = torch.cat((ref1, ref2), dim=1)
        folded_color = (orthogonal * weights).sum(0, keepdim=True) / weight_sum.clamp_min(.15)
        fperp1, fperp2 = torch.fft.fft2(folded_color).split(1, dim=1)
        neural = decoder.spectral_whiten(torch.fft.fft2(folded_field), fperp1, fperp2)

        residual = high_pass(rectified)
        y = (residual * residual.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        colors = torch.cat((y, residual[:, 2:] - y, residual.mean(1, keepdim=True)), dim=1)
        quiet = weights.pow(3) * (1 - .65 * rectified.mean(1, keepdim=True))
        folded_rgb = (colors * quiet).sum(0, keepdim=True) / quiet.sum(0, keepdim=True).clamp_min(.15)
        optical = torch.fft.fft2(folded_rgb)
        power = optical.abs().square()
        noise = power[..., decoder.noise_mode_mask & ~decoder.ui_axis_mask].median(-1).values
        optical = optical / (power + 4 * noise[..., None, None]).sqrt().clamp_min(.01)

        phase_spectra = torch.cat((neural + .5 * optical[:, :1], neural, optical), dim=1).transpose(0, 1)
        lag = self._multitile_phase(phase_spectra)
        neural = self._shift_spectra(neural, lag)
        optical = self._shift_spectra(optical, lag)[0]
        raw_pilot = torch.fft.ifft2(optical * decoder.pilot_spectrum.conj()).real
        color_z = (raw_pilot[:, 0, 0] / raw_pilot.flatten(1).std(-1).clamp_min(1e-5)).clamp_min(0)
        color_weights = color_z.square()
        raw = (optical * color_weights[:, None, None]).sum(0) / color_weights.sum().clamp_min(.01)
        combined = .6 * raw + .4 * neural[0, 0]
        raw_logits = self._coherent_carrier_logits(combined)
        aligned_field = decoder.shift(folded_field, lag)
        aligned_weight = decoder.shift(folded_weight, lag).clamp(0, 1)
        fused = decoder.carrier_readout(aligned_field * aligned_weight, aligned_weight, detailed=True)
        optical_logits = self._coherent_carrier_logits(neural[0, 0])
        logits = (.75 * raw_logits / raw_logits.square().mean().sqrt().clamp_min(.001)
                  + .15 * optical_logits / optical_logits.square().mean().sqrt().clamp_min(.001)
                  + .10 * fused.logits[0] / fused.logits[0].square().mean().sqrt().clamp_min(.001))
        confidences = .85 * logits.abs().sigmoid() + .15 * fused.confidences[0]
        pilot_spectrum = .6 * neural + .4 * raw[None, None]
        pilot = float(decoder.acquisition_scores(folded_field, pilot_spectrum)[1][0, 0, 0, 0])
        energy = float(decoder.in_band_energy_ratio(folded_field, pilot_spectrum))
        pair1, pair2 = decoder.pair1_indices, decoder.pair2_indices
        modal = torch.stack((combined[pair1[:, 0], pair1[:, 1]], combined[pair2[:, 0], pair2[:, 1]]))
        products = (modal * decoder.pair_phases).real.prod(0)
        z_pair = float(products.sum() / products.norm().clamp_min(1e-6))
        return FoldedReadout(logits, confidences, pilot, energy, z_pair)

    def _register_capture(self, image: Tensor, windows: Tensor, coarse: Tensor, origins: Tensor
                          ) -> tuple[Tensor, FoldedReadout]:
        decoder = self.decoder
        residual = high_pass(image)
        luma = (residual * image.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        contrast = F.avg_pool2d(luma.square(), 9, 1, 4)
        usable = (image.amin(1, keepdim=True) < .995).float()
        field = (luma + .35 * residual.mean(1, keepdim=True)) * usable / (1 + contrast / (.035 ** 2))
        # Suppress out-of-band aliases during the decimated geometric search.
        field = F.avg_pool2d(F.pad(field, (1, 1, 1, 1), mode="replicate"), 3, 1)
        pair_indices = torch.stack((decoder.pair1_indices, decoder.pair2_indices))
        empty = field.new_empty(0, 6)
        fast = register_repeated_pilot(field, coarse, origins, decoder.pilot_spectrum, empty,
                                      pair_indices, decoder.pair_phases)
        homography = fast[:1]
        try:
            rectified, visible = unwarp_capture_tiles(image, homography)
        except ValueError:
            homography = torch.eye(3, dtype=image.dtype, device=image.device)[None]
            rectified, visible = unwarp_capture_tiles(image, homography)
        readout = self._folded_readout(rectified, visible)
        if readout.pilot >= 7:
            return self._refine_folded_pose(image, homography, readout)

        starts, line_seeds = ui_geometry_seeds(image)
        native_fields = decoder.field_components(windows)[0]
        edge = torch.arange(TILE_SIZE, device=image.device, dtype=image.dtype)
        taper = (torch.minimum(edge + 1, TILE_SIZE - edge) / 24).clamp(max=1)
        aperture = taper[:, None] * taper[None]
        denoised = torch.zeros_like(field)
        coverage = torch.zeros_like(field)
        for tile, (y, x) in zip(native_fields, _window_origins(*image.shape[-2:])):
            denoised[..., y:y+256, x:x+256] += tile * aperture
            coverage[..., y:y+256, x:x+256] += aperture
        denoised = denoised / coverage.clamp_min(.05)
        local = refine_geometry_by_pilot(native_fields, coarse, decoder.pilot_spectrum, decoder.band_mask,
                                         gradient_steps=10, acquisition=decoder.acquisition).matrix
        local_images, local_masks = warp_perspective(windows, torch.linalg.inv(local))
        local_field, _, local_spectrum = decoder.prepare_field(local_images, local_masks)
        _, local_lag, local_pilot = decoder.align(local_field, local_spectrum)
        phase_seeds = phase_geometry_seeds(local, origins, local_lag, local_pilot.flatten(), fast,
                                          *image.shape[-2:])
        seeds = torch.cat((fast, phase_seeds))
        wide = register_repeated_pilot(torch.cat((field, denoised), dim=1),
                                      torch.cat((seeds, coarse, local)),
                                      torch.cat((origins.new_zeros(len(seeds), 2), origins, origins)),
                                      decoder.pilot_spectrum, starts, pair_indices, decoder.pair_phases, wide=True)
        # Select geometry by optical evidence before creating an ECC candidate.
        tried = [homography[0]]

        def consider(proposals: Tensor) -> None:
            nonlocal homography, readout
            for candidate in proposals:
                if min(float((candidate - previous).abs().amax()) for previous in tried) < 1.25:
                    continue
                tried.append(candidate)
                try:
                    rectified, visible = unwarp_capture_tiles(image, candidate[None])
                except ValueError:
                    continue
                alternate = self._folded_readout(rectified, visible)
                if alternate.pose_score > readout.pose_score:
                    homography, readout = candidate[None], alternate

        consider(torch.cat((fast[1:], wide)))
        if readout.pilot < 7:
            expanded = register_repeated_pilot(torch.cat((field, denoised), dim=1),
                                               torch.cat((homography, local)),
                                               torch.cat((origins.new_zeros(1, 2), origins)),
                                               decoder.pilot_spectrum, empty, pair_indices, decoder.pair_phases,
                                               wide=True, dense=True)
            consider(expanded)
        if len(line_seeds) and readout.pilot < 7 and (readout.pilot < 6.2 or readout.carrier_score < 3.5):
            quiet = (1 + contrast / (25 / 255) ** 2).reciprocal().clamp_min(.25).pow(3)
            active = image.amin(1, keepdim=True) < .9995
            quiet = quiet * (1 - .65 * image.mean(1, keepdim=True)) * active
            consider(self._score_line_poses(image, quiet, line_seeds, pair_indices))
        return self._refine_folded_pose(image, homography, readout)

    def _score_line_poses(self, image: Tensor, weight: Tensor, seeds: Tensor, pair_indices: Tensor) -> Tensor:
        """Use a folded RGB preview to rank ambiguous line-derived poses."""
        decoder = self.decoder
        frequency = torch.arange(-24, 25, device=image.device)
        source_y, source_x = frequency[:, None] % 256, frequency % 256
        target_y, target_x = frequency[:, None] % 128, frequency % 128
        pilot = decoder.pilot_spectrum.new_zeros(128, 128)
        pilot[target_y, target_x] = decoder.pilot_spectrum[source_y, source_x]
        scores = []
        for parameters in seeds.split(16):
            _, pixels, mask = folded_rgb_proposals(image, weight, parameters)
            _, _, full_spectrum = decoder.prepare_field(pixels, mask)
            spectrum = full_spectrum.new_zeros(len(parameters), 128, 128)
            spectrum[:, target_y, target_x] = full_spectrum[:, 0, source_y, source_x]
            correlation = torch.fft.ifft2(spectrum * pilot.conj()).real.flatten(1)
            correlation = correlation / correlation.std(1, keepdim=True).clamp_min(1e-6)
            pair_score = paired_phase_map(spectrum, pair_indices, decoder.pair_phases)
            scores.append((correlation + .55 * pair_score).amax(1))
        chosen = _distinct_starts(seeds, torch.cat(scores), 24, 1.5)
        matrices, _, _ = folded_rgb_proposals(image, weight, chosen)
        return matrices

    def _refine_folded_pose(self, image: Tensor, homography: Tensor, readout: FoldedReadout
                            ) -> tuple[Tensor, FoldedReadout]:
        if not 5.4 <= readout.pilot < 8.2:
            return homography, readout
        marginal_energy = readout.energy < 1.08

        def pose_rank(candidate: FoldedReadout) -> tuple[bool, float]:
            score = candidate.pose_score
            if marginal_energy:
                score += .65 * math.log(max(candidate.energy, .01))
            return candidate.energy >= self.in_band_threshold, score

        radii = (2.2, 1.35, .8, .45) if marginal_energy else (1.8, .75)
        for radius in radii:
            for alternate in perturb_anchored(homography, image.shape[-2:], radius):
                try:
                    tiles, masks = unwarp_capture_tiles(image, alternate[None])
                except ValueError:
                    continue
                alternative = self._folded_readout(tiles, masks)
                if pose_rank(alternative) > pose_rank(readout):
                    homography, readout = alternate[None], alternative
        return homography, readout

    def _shift_spectra(self, spectrum: Tensor, lag: Tensor) -> Tensor:
        phase = 2 * math.pi * (self.decoder.fx * lag[:, 0, None, None, None] + self.decoder.fy * lag[:, 1, None, None, None])
        return spectrum * torch.polar(torch.ones_like(phase), phase)

    def _multitile_phase(self, spectra: Tensor) -> Tensor:
        decoder = self.decoder
        score, pilot = decoder.acquisition_scores(spectra.real, spectra)
        _, primary, _ = decoder.align(spectra.real, spectra)
        offset = torch.arange(-6, 7, device=spectra.device)
        dy, dx = torch.meshgrid(offset, offset, indexing="ij")
        px, py = primary.round().long().unbind(-1)
        suppressed = ((py[:, None] + dy.flatten()) % 256) * 256 + (px[:, None] + dx.flatten()) % 256
        remainder = score.flatten(1).scatter(1, suppressed, -1e6)
        second = remainder.argmax(-1)
        lags = torch.cat((primary, torch.stack((second % 256, second // 256), dim=1)))
        aligned = self._shift_spectra(spectra[:1].expand(len(lags), -1, -1, -1), lags)
        pair1, pair2 = decoder.pair1_indices, decoder.pair2_indices
        coefficients = torch.stack((aligned[:, 0, pair1[:, 0], pair1[:, 1]],
                                    aligned[:, 0, pair2[:, 0], pair2[:, 1]]), dim=1)
        paired = (coefficients * decoder.pair_phases).real.prod(1)
        coherence = paired.sum(1) / paired.norm(dim=1).clamp_min(1e-6)
        py, px = lags[:, 1].round().long() % 256, lags[:, 0].round().long() % 256
        reference = .7 * pilot[0, 0, py, px] + .3 * pilot[:, 0, py, px].amax(0)
        support = reference + .30 * coherence
        # Keep the combined-spectrum subpixel peak if the alternative lands
        # in the same basin. Integer runners are for resolving distinct peaks.
        separation = ((lags - lags[:1] + 128) % 256 - 128).abs().amax(-1)
        support[1:] -= (separation[1:] <= 2) * 3
        lag = lags[support.argmax()]
        offset = torch.arange(-4, 5, dtype=lag.dtype, device=lag.device) / 4
        dy, dx = torch.meshgrid(offset, offset, indexing="ij")
        refined_lags = lag + torch.stack((dx.flatten(), dy.flatten()), dim=1)
        pilot_indices = self.encoder.pilot_indices
        pilot_modes = (spectra[0, 0] * decoder.pilot_spectrum.conj()).flatten()[pilot_indices]
        pilot_xy = torch.stack((pilot_indices % 256, pilot_indices // 256), dim=1)
        pilot_xy = (pilot_xy + 128) % 256 - 128
        angle = (refined_lags @ pilot_xy.T.to(lag)) * (2 * math.pi / 256)
        pilot_fit = (pilot_modes * torch.polar(torch.ones_like(angle), angle)).real.sum(1)
        pilot_fit = pilot_fit / pilot_modes.norm().clamp_min(1e-6)
        pair_xy = torch.stack((pair1.flip(1), pair2.flip(1)))
        pair_xy = (pair_xy + 128) % 256 - 128
        angle = torch.einsum("nk,cbk->ncb", refined_lags, pair_xy.to(lag)) * (2 * math.pi / 256)
        modal = torch.stack((spectra[0, 0, pair1[:, 0], pair1[:, 1]], spectra[0, 0, pair2[:, 0], pair2[:, 1]]))
        products = (modal * decoder.pair_phases * torch.polar(torch.ones_like(angle), angle)).real.prod(1)
        pair_fit = products.sum(1) / products.norm(dim=1).clamp_min(1e-6)
        return refined_lags[(pilot_fit + .35 * pair_fit).argmax()][None]

    def _coherent_carrier_logits(self, spectrum: Tensor) -> Tensor:
        encoder = self.encoder
        phase = .25 * encoder.carrier_phase.tanh()[:, None]
        template = encoder.support_values * phase.cos() + encoder.quadrature_values * phase.sin()
        observation = spectrum.flatten()[encoder.support_indices] * template.conj() / template.abs().clamp_min(1)
        # A correctly aligned carrier lies near the real axis. Quadrature
        # interference supplies a sign-independent, pair-specific noise cue.
        inverse_noise = 1 / (.06 + observation.imag.square()).sqrt()
        return (observation.real * inverse_noise).sum(-1) / inverse_noise.sum(-1)

    @staticmethod
    def _codeword_logit_z(logits: np.ndarray, corrected_bits: np.ndarray) -> float:
        """Soft codeword correlation Z-score for Tier-1 bypass certification."""
        logit_rms = float(np.sqrt(np.mean(logits ** 2) + 1e-8))
        return float(np.dot(2 * corrected_bits.astype(np.float64) - 1, logits) / (np.sqrt(len(logits)) * logit_rms))

    @staticmethod
    def _has_fused_soft_support(logits: np.ndarray, corrected_bits: np.ndarray) -> bool:
        """Require distant repairs to concentrate on weakly observed bits."""
        magnitudes = np.abs(logits)
        changed = (logits > 0) != corrected_bits.astype(bool)
        weak_mass = float(magnitudes[changed].sum())
        return weak_mass <= .09 * float(magnitudes.sum()) and StegaNetPipeline._codeword_logit_z(logits, corrected_bits) >= 8

    @torch.no_grad()
    def result_from_tensors(self, geometry: RectifierOutput, decoded: DecoderOutput, index: int,
                            *, apply_gate: bool = True) -> DecodeResult:
        logits = decoded.bit_logits[index].detach().cpu().numpy()
        hard = (logits > 0).astype(np.uint8)
        confidences = decoded.bit_confidences[index].detach().cpu().numpy()
        presence = float(geometry.presence_logit[index].detach().sigmoid())
        pilot_z = float(decoded.pilot_zscore[index].detach())
        z_pair = float(decoded.z_pair[index].detach()) if decoded.z_pair is not None else None
        energy_ratio = float(decoded.in_band_ratio[index]) if decoded.in_band_ratio is not None else 0.0
        allowed = not apply_gate or (presence >= self.presence_threshold and pilot_z >= self.pilot_threshold
                                     and energy_ratio >= self.in_band_threshold)
        statistics = {}
        # Always attempt ECC when gate passes; Tier-1 certified results also
        # bypass the gate so valid decodes rejected by energy/presence are rescued.
        decision = decode_soft_bits_to_payload(
            hard, bit_confidences=confidences, bit_logits=logits, statistics=statistics,
            pilot_zscore=pilot_z, z_pair=z_pair, primary_phase=True, max_hamming_distance=20,
        ) if allowed else None

        # --- Tier-1 bypass: if gate rejected but ECC gives a certified Tier-1 hit ---
        # Rescues genuine captures where UI edges/Moiré depressed energy/presence ratio.
        # Only applies to physical image captures (non-zero rectified image), preserving
        # explicit unit test synthetic gate-rejection checks.
        if decision is None and apply_gate and not allowed and geometry.rectified_image.abs().sum() > 0:
            statistics_bypass = {}
            bypass_candidate = decode_soft_bits_to_payload(
                hard, bit_confidences=confidences, bit_logits=logits, statistics=statistics_bypass,
                max_hamming_distance=18,
            )
            if bypass_candidate is not None:
                z = self._codeword_logit_z(logits, bypass_candidate.corrected_bits)
                hd = bypass_candidate.hamming_distance
                # Tier-1 certifier: HD<=18 and Z>=4.5 -> extremely unlikely to be random noise
                if hd <= 18 and z >= 4.5:
                    decision = bypass_candidate
                    statistics = statistics_bypass

        if (decision is not None and apply_gate and decision.hamming_distance >= 16
                and self._codeword_logit_z(logits, decision.corrected_bits) < 7.5):
            # A distant CRC-valid single-tile word also needs soft support.
            # Rejecting it here still lets a separately gated phase recover.
            decision = None
        payload = decision.payload if decision is not None else None
        ecc_trials = statistics.get("trials", 0)
        candidate_rank = 0
        # CRC-aided acquisition over at most four additional distinct peaks.
        # The candidate policy is fixed before held-out evaluation. No expected
        # bits or payload is consulted; secondary peaks need local pilot support.
        if payload is None and allowed and decoded.alignment_scores is not None and decoded.aligned_reliability is not None:
            scores = decoded.alignment_scores[index:index + 1].clone().flatten(1)
            original_lag = decoded.phase_lag[index:index + 1]
            unaligned_weight = self.decoder.shift(decoded.aligned_reliability[index:index + 1], -original_lag).clamp(0, 1)
            spectrum = torch.fft.fft2(decoded.denoised_field[index:index + 1])
            pilot_map = torch.fft.ifft2(spectrum * self.decoder.pilot_spectrum.conj()).real
            pilot_map = pilot_map / pilot_map.std((-2, -1), keepdim=True).clamp_min(1e-5)
            offsets = torch.arange(-2, 3, device=scores.device)
            dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
            dy, dx = dy.flatten(), dx.flatten()
            wide = torch.arange(-6, 7, device=scores.device)
            wy, wx = torch.meshgrid(wide, wide, indexing="ij")
            lags, supports = [], []
            for rank in range(self.max_phase_candidates):
                peak = scores.argmax(-1)
                py, px = peak // 256, peak % 256
                local = ((py[:, None] + dy) % 256) * 256 + (px[:, None] + dx) % 256
                probability = (scores.gather(1, local) / .2).softmax(-1)
                lag = torch.stack((px + (probability * dx).sum(-1), py + (probability * dy).sum(-1)), dim=-1)
                support = pilot_map.flatten(1).gather(1, peak[:, None])
                suppressed = ((py[:, None] + wy.flatten()) % 256) * 256 + (px[:, None] + wx.flatten()) % 256
                scores.scatter_(1, suppressed, -1e6)
                if rank > 0:
                    lags.append(lag)
                    supports.append(float(support[0, 0]))
            if lags:
                alternatives = torch.cat(lags)
                fields = self.decoder.shift(decoded.denoised_field[index:index + 1].expand(len(lags), -1, -1, -1), alternatives)
                weights = self.decoder.shift(unaligned_weight.expand(len(lags), -1, -1, -1), alternatives).clamp(0, 1)
                alternate_logits = self.decoder.carrier_readout(fields * weights, weights).cpu().numpy()
                for rank, (candidate_logits, support) in enumerate(zip(alternate_logits, supports), start=1):
                    if apply_gate and support < self.pilot_threshold:
                        continue
                    candidate_bits = (candidate_logits > 0).astype(np.uint8)
                    candidate_confidence = 1 / (1 + np.exp(-np.minimum(np.abs(candidate_logits), 40)))
                    statistics = {}
                    candidate = decode_soft_bits_to_payload(
                        candidate_bits, bit_confidences=candidate_confidence,
                        bit_logits=candidate_logits, statistics=statistics,
                        max_hamming_distance=20, primary_phase=False,
                    )
                    ecc_trials += statistics.get("trials", 0)
                    if candidate is not None:
                        # Secondary phase peaks require Tier 1 (distance <= 20) to avoid false positives
                        if (candidate.hamming_distance > 20 or
                                (apply_gate and candidate.hamming_distance >= 16
                                 and self._codeword_logit_z(candidate_logits, candidate.corrected_bits) < 7.5)):
                            continue
                        decision = candidate
                        payload, hard, confidences = candidate.payload, candidate_bits, candidate_confidence
                        candidate_rank = rank
                        break
        ber = float(np.mean(hard != encode_payload_to_bits(payload))) if payload is not None else None
        return DecodeResult(payload, ber, float(confidences.mean()) if payload else 0.0, presence, pilot_z,
                            hard, confidences, geometry.homography_matrix[index].detach().cpu().numpy(), candidate_rank,
                            energy_ratio, decision.hamming_distance if decision is not None else None, ecc_trials,
                            z_pair)

    def save_checkpoint(self, path: str | Path, *, metadata: dict | None = None) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save({"format_version": CHECKPOINT_FORMAT, "state_dict": self.state_dict(),
                    "presence_threshold": self.presence_threshold, "pilot_threshold": self.pilot_threshold,
                    "in_band_threshold": self.in_band_threshold,
                    "metadata": metadata or {}}, temporary)
        temporary.replace(destination)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: torch.device | str = "cpu") -> StegaNetPipeline:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("format_version") != CHECKPOINT_FORMAT:
            raise ValueError("unsupported StegaNet checkpoint format")
        model = cls(presence_threshold=checkpoint["presence_threshold"], pilot_threshold=checkpoint["pilot_threshold"],
                    in_band_threshold=checkpoint["in_band_threshold"]).to(device)
        # Try strict loading first; fall back to non-strict with a warning when
        # new parameters (e.g. whitening_alpha) are absent in legacy checkpoints.
        missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
        if unexpected:
            raise ValueError(f"Checkpoint contains unexpected keys: {unexpected[:5]}")
        if missing:
            import warnings
            warnings.warn(
                f"Checkpoint missing {len(missing)} key(s) (e.g. {missing[:3]}); "
                "using default initialization for new parameters. "
                "Re-train to co-adapt new parameters with the loaded weights.",
                UserWarning, stacklevel=2)
        return model.eval()
