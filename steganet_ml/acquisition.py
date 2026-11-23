"""Payload-blind cyclic acquisition from known carrier subspaces.

Sum of squared carrier correlations needs no expected bits. Sparse Fourier
supports let us evaluate this energy at ALL cyclic shifts with one scatter and
one inverse FFT, instead of 128 dense inverse FFTs. It complements the pilot
when a noise peak outranks it; it does not guarantee acquisition under noise.
"""

import torch
from torch import Tensor, nn


class CarrierEnergyAcquisition(nn.Module):
    def __init__(self, carriers: Tensor) -> None:
        super().__init__()
        spectrum = torch.fft.fft2(carriers).flatten(1)
        indices = torch.stack([torch.nonzero(row.abs() > 1).flatten() for row in spectrum])
        values = spectrum.gather(1, indices)
        yy, xx = indices // 256, indices % 256
        differences = ((yy[:, :, None] - yy[:, None, :]) % 256) * 256 + (xx[:, :, None] - xx[:, None, :]) % 256
        # These are deterministically derived from the registered carrier
        # buffer; they need not duplicate storage in a checkpoint.
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("values", values, persistent=False)
        self.register_buffer("differences", differences.flatten(), persistent=False)

    def forward(self, spectrum: Tensor) -> Tensor:
        b = spectrum.shape[0]
        flat = spectrum.reshape(b, 65536)
        samples = flat[:, self.indices] * self.values.conj() / 65536
        products = samples[:, :, :, None] * samples[:, :, None, :].conj()
        accumulator = torch.zeros((b, 65536), dtype=spectrum.dtype, device=spectrum.device)
        accumulator = accumulator.scatter_add(1, self.differences[None].expand(b, -1), products.flatten(1))
        energy = torch.fft.ifft2(accumulator.reshape(b, 1, 256, 256)).real
        centered = energy - energy.mean((-2, -1), keepdim=True)
        return centered / energy.std((-2, -1), keepdim=True).clamp_min(1e-4)
