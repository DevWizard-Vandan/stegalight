"""Bounded subpixel registration and coherent video tile accumulation."""

import math

import torch
from torch import Tensor

from steganet_ml.model import FoldedReadout, StegaNetPipeline, high_pass


def micro_phase_offsets(spectra: Tensor, support: Tensor, radius: int = 4) -> tuple[Tensor, Tensor]:
    """Estimate (x, y) residual displacement against a shared band-limited template."""
    unit = spectra / spectra.abs().square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-5)
    band = unit * support
    template = band.mean(0, keepdim=True)
    # Leave each frame out of its own template to avoid bias toward zero lag.
    cross = band * (template - band / len(band)).conj()
    response = torch.fft.ifft2(cross).real[:, 0]
    offset = torch.arange(-radius, radius + 1, device=spectra.device)
    lookup = offset.remainder(256)
    local = response[:, lookup[:, None], lookup]
    peak = local.flatten(1).argmax(1)
    width = len(offset)
    y, x = offset[peak // width], offset[peak % width]
    rows = torch.arange(len(band), device=spectra.device)

    def at(dx: Tensor, dy: Tensor) -> Tensor:
        return response[rows, dy.remainder(256), dx.remainder(256)]

    center = at(x, y)

    def fraction(left: Tensor, right: Tensor) -> Tensor:
        curvature = (2 * center - left - right).clamp_min(1e-8)
        return (.5 * (right - left) / curvature).clamp(-.5, .5)

    dx = fraction(at(x-1, y), at(x+1, y))
    dy = fraction(at(x, y-1), at(x, y+1))
    z = (center - response.mean((-2, -1))) / response.std((-2, -1)).clamp_min(1e-7)
    separated = torch.maximum(
        (offset[None, :, None] - y[:, None, None]).abs(),
        (offset[None, None, :] - x[:, None, None]).abs(),
    ) > 3
    runner_up = local.masked_fill(~separated, -torch.inf).flatten(1).max(1).values
    reliable = (z >= (4 if radius > 4 else 3)) & (center > 0) & (center > 1.08 * runner_up)
    shifts = torch.stack((x + dx, y + dy), 1).clamp(-radius, radius) * reliable[:, None]
    return shifts, z * reliable


def _readout(pipeline: StegaNetPipeline, field: Tensor, weight: Tensor, references: Tensor,
             optical_field: Tensor) -> FoldedReadout:
    """Apply the Phase 3 optical and neural readout to already-folded statistics."""
    decoder = pipeline.decoder
    ref1, ref2 = torch.fft.fft2(references).split(1, dim=1)
    neural = decoder.spectral_whiten(torch.fft.fft2(field), ref1, ref2)
    optical = torch.fft.fft2(optical_field)
    power = optical.abs().square()
    noise = power[..., decoder.noise_mode_mask & ~decoder.ui_axis_mask].median(-1).values
    optical = optical / (power + 4 * noise[..., None, None]).sqrt().clamp_min(.01)
    spectra = torch.cat((neural + .5 * optical[:, :1], neural, optical), 1).transpose(0, 1)
    lag = pipeline._multitile_phase(spectra)
    neural = pipeline._shift_spectra(neural, lag)
    optical = pipeline._shift_spectra(optical, lag)[0]
    raw_pilot = torch.fft.ifft2(optical * decoder.pilot_spectrum.conj()).real
    z = (raw_pilot[:, 0, 0] / raw_pilot.flatten(1).std(1).clamp_min(1e-5)).clamp_min(0)
    mix = z.square()
    raw = (optical * mix[:, None, None]).sum(0) / mix.sum().clamp_min(.01)
    combined = .6 * raw + .4 * neural[0, 0]
    aligned_field = decoder.shift(field, lag)
    aligned_weight = decoder.shift(weight, lag).clamp(0, 1)
    learned = decoder.carrier_readout(aligned_field * aligned_weight, aligned_weight, detailed=True)

    def unit(logits: Tensor) -> Tensor:
        return logits / logits.square().mean().sqrt().clamp_min(.001)

    logits = (.75 * unit(pipeline._coherent_carrier_logits(combined))
              + .15 * unit(pipeline._coherent_carrier_logits(neural[0, 0])) + .10 * unit(learned.logits[0]))
    confidence = .85 * logits.abs().sigmoid() + .15 * learned.confidences[0]
    pilot_spectrum = .6 * neural + .4 * raw[None, None]
    pilot = float(decoder.acquisition_scores(field, pilot_spectrum)[1][0, 0, 0, 0])
    energy = float(decoder.in_band_energy_ratio(field, pilot_spectrum))
    p1, p2 = decoder.pair1_indices, decoder.pair2_indices
    modes = torch.stack((combined[p1[:, 0], p1[:, 1]], combined[p2[:, 0], p2[:, 1]]))
    products = (modes * decoder.pair_phases).real.prod(0)
    pairs = float(products.sum() / products.norm().clamp_min(1e-6))
    return FoldedReadout(logits, confidence, pilot, energy, pairs)


@torch.no_grad()
def coherent_readout(pipeline: StegaNetPipeline, colors: Tensor, masks: Tensor, count: int, radius: int = 4
                     ) -> tuple[FoldedReadout, Tensor, Tensor, Tensor]:
    """Pool denoised fields and color references with shared per-frame shifts."""
    decoder = pipeline.decoder
    parts = [decoder.field_components(sample, valid) for sample, valid in zip(colors.split(8), masks.split(8))]
    field, weight, ref1, ref2 = (torch.cat(items) for items in zip(*parts))

    def sum_tiles(tensor: Tensor) -> Tensor:
        return tensor.unflatten(0, (count, -1)).sum(1)

    residual = high_pass(colors)
    y = (residual * colors.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    optical = torch.cat((y, residual[:, 2:] - y, residual.mean(1, keepdim=True)), 1)
    quiet = weight.pow(3) * (1 - .65 * colors.mean(1, keepdim=True))
    signals = sum_tiles(torch.cat((field * weight, ref1 * weight, ref2 * weight, weight, optical * quiet, quiet), 1))
    projected = signals[:, :1] / signals[:, 3:4].clamp_min(.15)
    orthogonal = signals[:, 1:3] / signals[:, 3:4].clamp_min(.15)
    refs = torch.fft.fft2(orthogonal).split(1, dim=1)
    spectra = decoder.spectral_whiten(torch.fft.fft2(projected), *refs)
    support = decoder.pilot_spectrum.abs()
    support /= support.max().clamp_min(1e-6)
    shifts, agreement = micro_phase_offsets(spectra, support, radius)
    brightness = colors.mean((1, 2, 3)).unflatten(0, (count, -1)).mean(1)
    glare = (1 - (brightness - brightness.median()).clamp_min(0) * 2).clamp(.3, 1)
    reliability = (agreement.clamp_min(0) / agreement.median().clamp_min(2)).clamp(.20, 1.5) * glare
    if radius > 4:
        reliability = reliability * (agreement > 0)

    def pool(sources: Tensor, scores: Tensor) -> FoldedReadout:
        f, a, b, weight, rgb, denom = (sources * scores[:, None, None, None]).sum(0, keepdim=True).split((1,1,1,1,3,1), 1)
        return _readout(pipeline, f / weight.clamp_min(.15), weight.clamp(0, 1),
                        torch.cat((a, b), 1) / weight.clamp_min(.15), rgb / denom.clamp_min(.15))

    rigid = pool(signals, torch.ones_like(reliability))

    def evidence(result: FoldedReadout) -> float:
        return result.pilot + .7 * result.carrier_score + math.log(max(.01, result.energy))

    if int((reliability > 0).sum()) >= 2:
        aligned = torch.fft.ifft2(pipeline._shift_spectra(torch.fft.fft2(signals), shifts)).real
        adaptive = pool(aligned, reliability)
        if evidence(adaptive) >= evidence(rigid):
            return adaptive, shifts, reliability, aligned[:, 4:5] / aligned[:, 7:8].clamp_min(.15)
    return rigid, torch.zeros_like(shifts), torch.ones_like(reliability), signals[:, 4:5] / signals[:, 7:8].clamp_min(.15)
