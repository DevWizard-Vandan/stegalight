"""Exact source-translation gauge for center-anchored homographies.

For c=(127.5,127.5), let t=H^-1(c)-c and K=H T(t). Then K(c)=c,
H=K T(-t), and H^-1 K=T(t). Rectifying with K therefore leaves only a
source-coordinate translation, which periodic phase acquisition can remove.
Subtracting mean corner offsets is not this projective factorization.
"""

from __future__ import annotations

import torch
from torch import Tensor


def transform_points(matrix: Tensor, points: Tensor) -> Tensor:
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    transformed = homogeneous @ matrix.transpose(-1, -2)
    denominator = transformed[..., 2:3]
    safe = torch.where(denominator >= 0, denominator.clamp_min(1e-7), denominator.clamp_max(-1e-7))
    return transformed[..., :2] / safe


def factor_intrinsic_homography(matrix: Tensor, size: int = 256) -> tuple[Tensor, Tensor]:
    """Return center-fixed K and source translation t, with H=K T(-t)."""
    if matrix.ndim != 3 or matrix.shape[-2:] != (3, 3):
        raise ValueError("matrix must be Bx3x3")
    center = matrix.new_full((matrix.shape[0], 1, 2), (size - 1) / 2)
    anchor = transform_points(torch.linalg.inv(matrix), center)
    translation = (anchor - center)[:, 0]
    zero, one = torch.zeros_like(translation[:, 0]), torch.ones_like(translation[:, 0])
    shift = torch.stack((one, zero, translation[:, 0], zero, one, translation[:, 1], zero, zero, one), dim=-1).reshape(-1, 3, 3)
    intrinsic = matrix @ shift
    intrinsic = intrinsic / intrinsic[:, 2:3, 2:3]
    return intrinsic, translation


def intrinsic_corner_offsets(matrix: Tensor, size: int = 256) -> tuple[Tensor, Tensor, Tensor]:
    intrinsic, translation = factor_intrinsic_homography(matrix, size)
    edge = size - 1
    corners = matrix.new_tensor([[0, 0], [edge, 0], [edge, edge], [0, edge]]).expand(matrix.shape[0], -1, -1)
    offsets = (transform_points(intrinsic, corners) - corners) / edge
    return intrinsic, offsets, translation
