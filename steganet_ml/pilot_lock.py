"""Capture-only, center-fixed projective search against the known reference.

The retained incumbent guarantees a nondecreasing *objective*, not decreasing
ground-truth corner error. Neither payload bits nor geometry labels enter here.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from .acquisition import CarrierEnergyAcquisition

from .geometry import intrinsic_corner_offsets
from .refinement import rectify_with_flow
from .optical_basis import NEURAL_SYNC_FREQUENCIES


def balanced_reference_spectrum(reference: Tensor) -> Tensor:
    """Whiten the known spectral amplitudes so two sync tones cannot dominate.

    All pilot and sync modes participate. Inverse-amplitude matched filtering
    gives each known Fourier pair equal expected correlation energy.
    """
    spectrum = torch.fft.fft2(reference)
    amplitude = spectrum.abs()
    return torch.where(amplitude > 1, spectrum / amplitude.square().clamp_min(1), torch.zeros_like(spectrum)) * 4096


@dataclass
class PilotLockResult:
    matrix: Tensor
    score: Tensor
    identity_score: Tensor
    coarse_score: Tensor


def parameter_matrix(parameters: Tensor) -> Tensor:
    """Six center-fixed degrees of freedom, expressed in corner-pixel units."""
    a, b, c, d, p, q = (parameters / 127.5).unbind(-1)
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    normalized = torch.stack((1+a, b, zero, c, 1+d, zero, p, q, one), -1).reshape(-1, 3, 3)
    n = parameters.new_tensor([[1/127.5, 0, -1], [0, 1/127.5, -1], [0, 0, 1]])
    matrix = torch.linalg.inv(n) @ normalized @ n
    return matrix / matrix[:, 2:3, 2:3]


def matrix_parameters(matrix: Tensor) -> Tensor:
    n = matrix.new_tensor([[1/127.5, 0, -1], [0, 1/127.5, -1], [0, 0, 1]])
    normalized = n @ matrix @ torch.linalg.inv(n)
    normalized = normalized / normalized[:, 2:3, 2:3]
    return 127.5 * torch.stack((normalized[:, 0, 0]-1, normalized[:, 0, 1],
                               normalized[:, 1, 0], normalized[:, 1, 1]-1,
                               normalized[:, 2, 0], normalized[:, 2, 1]), -1)


def pilot_objective(field: Tensor, parameters: Tensor, reference_spectrum: Tensor,
                    band: Tensor, acquisition: CarrierEnergyAcquisition | None = None,
                    anchor: Tensor | None = None, anchor_weight: float = 0.0) -> Tensor:
    matrix = parameter_matrix(parameters)
    zero_flow = field.new_zeros(field.shape[0], 2, 256, 256)
    warped, visible = rectify_with_flow(field, matrix, zero_flow)
    # Visibility excludes replicated borders. A broad smooth aperture reduces
    # edge discontinuities while retaining most of the usable reference.
    axis = torch.arange(256, device=field.device, dtype=field.dtype)
    edge = torch.minimum(axis, 255-axis).clamp(max=16)/16
    aperture = .5-.5*torch.cos(math.pi*edge)
    warped = warped * visible * aperture[:, None] * aperture[None, :]
    spectrum = torch.fft.fft2(warped)
    correlation = torch.fft.ifft2(spectrum * reference_spectrum.conj()).real
    z = correlation / correlation.std((-2, -1), keepdim=True).clamp_min(1e-6)
    if acquisition is not None:
        z = z + .35 * acquisition(spectrum)
    peak = z.flatten(1).amax(-1)
    in_band = (spectrum.abs().square() * band).sum((-3, -2, -1))
    energy = in_band / spectrum.abs().square().sum((-3, -2, -1)).clamp_min(1e-8)
    result = peak + .25 * energy
    if anchor is not None and anchor_weight > 0:
        # Quadratic trust-region penalty: penalize distance from anchor
        displacement = (parameters - anchor).square().sum(-1)
        result = result - anchor_weight * displacement
    return result


@torch.no_grad()
def refine_geometry_by_pilot(field: Tensor, coarse_matrix: Tensor, reference_spectrum: Tensor,
                             band: Tensor, *, gradient_steps: int = 16, acquisition: CarrierEnergyAcquisition | None = None) -> PilotLockResult:
    """48 deterministic starts, low-band acquisition and three local rounds.

    All initial candidates and every visited local candidate remain eligible.
    The algorithm is deliberately detached from the supervised training graph.
    """
    batch = field.shape[0]
    intrinsic = intrinsic_corner_offsets(coarse_matrix.detach())[0]
    coarse = matrix_parameters(intrinsic)
    basis = torch.eye(6, device=field.device, dtype=field.dtype)
    # Scale/roll/shear supplement independent affine and perspective axes.
    extra = field.new_tensor([[1, 0, 0, 1, 0, 0], [0, -1, 1, 0, 0, 0],
                              [0, 1, 1, 0, 0, 0]]) / math.sqrt(2)
    directions = torch.cat((basis, extra))
    perturbations = torch.cat((5.0*basis, -5.0*basis, 3.0*basis, -3.0*basis, 1.5*basis, -1.5*basis,
                               5.0*extra[:2], -5.0*extra[:2],
                               field.new_tensor([[3.0, -3.0, 3.0, -3.0, 2.0, -2.0], [-3.0, 3.0, -3.0, 3.0, -2.0, 2.0]])))
    starts = torch.cat((coarse[:, None], torch.zeros_like(coarse[:, None]),
                        coarse[:, None]+perturbations[None],
                        (3.0*extra[:2])[None].expand(batch, -1, -1),
                        (-3.0*extra[:2])[None].expand(batch, -1, -1)), dim=1)
    # Never use the sparse two-tone synchronization template in acquisition,
    # including when a legacy caller passes a combined reference spectrum.
    full_reference = reference_spectrum.detach().clone()
    for kx, ky in NEURAL_SYNC_FREQUENCIES:
        full_reference[ky % 256, kx % 256] = 0
        full_reference[-ky % 256, -kx % 256] = 0
    f = torch.fft.fftfreq(256, device=field.device)*256
    radius = (f[:, None].square()+f[None, :].square()).sqrt()
    low_reference = full_reference*torch.where((radius>=13)&(radius<=15), 1., .15)

    def score(parameters: Tensor, reference: Tensor = full_reference,
              anchor: Tensor | None = None, anchor_weight: float = 0.0) -> Tensor:
        n = parameters.shape[1]
        flat = parameters.reshape(-1, 6)
        observed = field.detach().repeat_interleave(n, 0)
        # Expand anchor to match the flat batch dimension if provided
        if anchor is not None and anchor_weight > 0:
            anchor_flat = anchor.repeat_interleave(n, 0)
            return torch.cat([pilot_objective(observed[i:i+32], flat[i:i+32], reference, band, acquisition,
                                              anchor_flat[i:i+32], anchor_weight)
                              for i in range(0, flat.shape[0], 32)]).reshape(batch, n)
        return torch.cat([pilot_objective(observed[i:i+32], flat[i:i+32], reference, band, acquisition)
                          for i in range(0, flat.shape[0], 32)]).reshape(batch, n)

    scores = score(starts)
    identity_score, coarse_score = scores[:, 1].clone(), scores[:, 0].clone()

    # Compute trust-region anchor weight based on coarse vs identity score quality
    score_gap = (coarse_score - identity_score).clamp(min=0)  # (batch,)
    # Only anchor when coarse is reliably better than identity (gap > 0.5)
    reliable_coarse = (coarse_score > identity_score + 0.5)
    # anchor_weight = 0.02 * gap, clamped to [0, 0.1], zero when coarse unreliable
    _aw_raw = (0.02 * score_gap).clamp(max=0.1)
    anchor_weight_per_batch = torch.where(reliable_coarse, _aw_raw, torch.zeros_like(_aw_raw))
    # Use a single scalar anchor weight (mean over batch) for simplicity in the loop
    anchor_weight_scalar = float(anchor_weight_per_batch.mean().item())
    best_score, best_index = scores.max(-1)
    rows = torch.arange(batch, device=field.device)
    best = starts[rows, best_index].clone()
    indices = torch.cat((scores.topk(2, dim=1).indices, score(starts, low_reference).topk(2, dim=1).indices), dim=1)
    active = starts.gather(1, indices[..., None].expand(-1, -1, 6))
    for radius, lr, reference in ((4., .4, low_reference), (2.5, .25, full_reference), (1.0, .1, full_reference)):
        proposals = torch.cat((active[:, :, None], active[:, :, None] + radius*basis[None, None],
                                active[:, :, None] - radius*basis[None, None]), dim=2).reshape(batch, -1, 6)
        values = score(proposals)
        choice = score(proposals, reference).topk(4, dim=1).indices
        active = proposals.gather(1, choice[..., None].expand(-1, -1, 6))
        value, idx = values.max(-1)
        improve = value > best_score
        best = torch.where(improve[:, None], proposals[rows, idx], best)
        best_score = torch.maximum(best_score, value)
        origin = active.clone()
        with torch.enable_grad():
            parameters = active.clone().requires_grad_()
            optimizer = torch.optim.Adam([parameters], lr=lr)
            for _ in range(gradient_steps):
                value = score(parameters, reference, coarse, anchor_weight_scalar)
                full_value = value if reference is full_reference else score(parameters, anchor=coarse, anchor_weight=anchor_weight_scalar)
                candidate_value, idx = full_value.detach().max(-1)
                improve = candidate_value > best_score
                best = torch.where(improve[:, None], parameters.detach()[rows, idx], best)
                best_score = torch.maximum(best_score, candidate_value)
                gradient, = torch.autograd.grad(-value.sum(), parameters)
                if not torch.isfinite(gradient).all():
                    break
                parameters.grad = gradient
                optimizer.step()
                with torch.no_grad():
                    # Clamp relative to round origin
                    parameters.copy_(parameters.clamp(origin-radius*2, origin+radius*2))
                    # Prevent cycle-slip: clamp within +/- 6px of coarse
                    parameters.copy_(parameters.clamp(coarse[:, None] - 6.0, coarse[:, None] + 6.0))
            # Include the final optimizer update in incumbent selection.
            active = parameters.detach()
        values = score(active)
        value, idx = values.max(-1)
        improve = value > best_score
        best = torch.where(improve[:, None], active[rows, idx], best)
        best_score = torch.maximum(best_score, value)
    return PilotLockResult(parameter_matrix(best), best_score, identity_score, coarse_score)
