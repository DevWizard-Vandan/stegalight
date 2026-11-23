"""Differentiable local pilot evidence and single-sample residual rectification.

Local windows remain in camera coordinates. The reference pilot is shifted to
the acquired cyclic phase; shifting the windows themselves would introduce a
phase seam into the smooth geometry. No expected payload is used here.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import transform_points


def rectify_with_flow(image: Tensor, homography: Tensor, flow: Tensor) -> tuple[Tensor, Tensor]:
    """Sample capture at H(x+flow(x)), in pixel-center coordinates, once."""
    b, _, h, w = image.shape
    y, x = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype),
                          torch.arange(w, device=image.device, dtype=image.dtype), indexing="ij")
    coordinates = torch.stack((x, y), -1)[None] + flow.permute(0, 2, 3, 1)
    sample = transform_points(homography, coordinates.reshape(b, -1, 2)).reshape(b, h, w, 2)
    visible = ((sample[..., 0] >= 0) & (sample[..., 0] <= w - 1) &
               (sample[..., 1] >= 0) & (sample[..., 1] <= h - 1)).unsqueeze(1)
    grid = (sample + .5) * sample.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border"), visible.to(image.dtype)


class LocalPilotEvidence(nn.Module):
    """Four 17x17 lag maps around zero; differentiable conditional on acquisition."""

    def __init__(self, pilot: Tensor) -> None:
        super().__init__()
        self.register_buffer("pilot_spectrum", torch.fft.fft2(pilot), persistent=False)
        freq = torch.fft.fftfreq(256)
        self.register_buffer("fy", freq.view(1, 1, 256, 1), persistent=False)
        self.register_buffer("fx", freq.view(1, 1, 1, 256), persistent=False)
        y, x = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
        windows = []
        for cy, cx in ((64, 64), (64, 192), (192, 192), (192, 64)):
            wy = ((y - cy) / 72).clamp(-1, 1)
            wx = ((x - cx) / 72).clamp(-1, 1)
            windows.append((1 + (math.pi * wy).cos()) * (1 + (math.pi * wx).cos()) / 4)
        self.register_buffer("windows", torch.stack(windows), persistent=False)
        axis = torch.arange(-8, 9)
        dy, dx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("lag_indices", ((dy % 256) * 256 + dx % 256).flatten(), persistent=False)
        self.register_buffer("lag_xy", torch.stack((dx, dy), -1).reshape(289, 2).float(), persistent=False)

    def forward(self, field: Tensor, phase: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        if phase is None:
            correlation = torch.fft.ifft2(torch.fft.fft2(field) * self.pilot_spectrum.conj()).real
            peak = correlation.flatten(1).argmax(-1)
            phase = torch.stack((peak % 256, peak // 256), dim=-1).to(field.dtype)
        exponent = -2 * math.pi * (self.fx * phase[:, 0, None, None, None] + self.fy * phase[:, 1, None, None, None])
        reference = self.pilot_spectrum * torch.complex(exponent.cos(), exponent.sin())
        local = torch.fft.ifft2(torch.fft.fft2(field * self.windows[None]) * reference.conj()).real
        # Normalize with the complete lag distribution, not just the search
        # window: a small noise bump must not masquerade as a strong pilot.
        scale = local.std((-2, -1), keepdim=True).clamp_min(1e-6)
        maps = (local / scale).flatten(2).index_select(2, self.lag_indices).reshape(-1, 4, 17, 17)
        probability = (maps.flatten(2) / .35).softmax(-1)
        shifts = probability @ self.lag_xy
        return maps, shifts, phase
