"""Differentiable Phase 2 screen-to-camera channel, implemented in pure PyTorch.

Random parameters are exogenous; image dependence stays in autograd. JPEG
rounding and range clamps use explicitly biased straight-through gradients.
This is a randomized physical approximation, not a calibrated camera model.
Homographies map source pixel centers to capture pixel centers (x,y order).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

STAGES = ("glare", "moire", "perspective_homography", "blur", "sensor_noise", "diff_jpeg_420")


def straight_through_clamp(image: Tensor) -> Tensor:
    """Bound forward values to [0,1], with identity surrogate backward."""
    return image + (image.clamp(0, 1) - image).detach()


def straight_through_round(values: Tensor) -> Tensor:
    return values + (values.round() - values).detach()


def _validate(image: Tensor, severity: float) -> float:
    if image.ndim != 4 or image.shape[1] != 3 or image.shape[0] < 1 or min(image.shape[-2:]) < 2:
        raise ValueError("image must have shape (B,3,H,W), B>0 and H,W>=2")
    if image.dtype not in (torch.float32, torch.float64):
        raise TypeError("channel expects float32 or float64 images in [0,1]")
    if not isinstance(severity, Real) or not math.isfinite(severity) or not 0 <= severity <= 1:
        raise ValueError("severity must be a finite scalar in [0,1]")
    return float(severity)


def _uniform(
    image: Tensor, low: float, high: float, generator: torch.Generator | None,
    channels: int = 1,
) -> Tensor:
    return low + (high - low) * torch.rand((image.shape[0], channels, 1, 1),
                                           dtype=image.dtype, device=image.device, generator=generator)


def _coordinates(image: Tensor) -> tuple[Tensor, Tensor]:
    h, w = image.shape[-2:]
    y = torch.linspace(-1, 1, h, dtype=image.dtype, device=image.device).view(1, 1, h, 1)
    x = torch.linspace(-1, 1, w, dtype=image.dtype, device=image.device).view(1, 1, 1, w)
    return y, x


def glare(image: Tensor, severity: float, *, generator: torch.Generator | None = None) -> Tensor:
    s = _validate(image, severity)
    if s == 0:
        return image
    y, x = _coordinates(image)
    cx, cy = _uniform(image, -0.9, 0.9, generator, 2), _uniform(image, -0.9, 0.9, generator, 2)
    sx, sy = _uniform(image, 0.12, 0.55, generator, 2), _uniform(image, 0.08, 0.38, generator, 2)
    angle = _uniform(image, -math.pi, math.pi, generator, 2)
    u = (x - cx) * angle.cos() + (y - cy) * angle.sin()
    v = -(x - cx) * angle.sin() + (y - cy) * angle.cos()
    reflections = (-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)).exp()
    second = (_uniform(image, 0, 1, generator) > 0.5).to(image.dtype)
    gates = torch.cat((torch.ones_like(second), second), dim=1)
    reflection = (reflections * gates * _uniform(image, 0.12, 0.50, generator, 2)).sum(1, keepdim=True)
    vignette = 1 - s * _uniform(image, 0.04, 0.15, generator) * (x * x + y * y) / 2
    contrast = _uniform(image, 1 - 0.12 * s, 1 + 0.12 * s, generator)
    ambient = s * (_uniform(image, -0.045, 0.045, generator) +
                   _uniform(image, -0.04, 0.04, generator) * x +
                   _uniform(image, -0.04, 0.04, generator) * y)
    tint = _uniform(image, 0.92, 1.0, generator, 3)
    return straight_through_clamp(((image - 0.5) * contrast + 0.5) * vignette + ambient + s * reflection * tint)


def moire(image: Tensor, severity: float, *, generator: torch.Generator | None = None) -> Tensor:
    s = _validate(image, severity)
    if s == 0:
        return image
    h, w = image.shape[-2:]
    y, x = _coordinates(image)
    angle = _uniform(image, -math.pi, math.pi, generator)
    wavelength = _uniform(image, 6, 36, generator)
    along = x * (w - 1) / 2 * angle.cos() + y * (h - 1) / 2 * angle.sin()
    curvature = _uniform(image, -4, 4, generator) * (x * x + 0.7 * y * y + 0.5 * x * y)
    phase = _uniform(image, 0, 2 * math.pi, generator)
    color_phase = image.new_tensor([-2.1, 0, 2.1]).view(1, 3, 1, 1) + _uniform(image, -0.35, 0.35, generator, 3)
    fringes = torch.sin(2 * math.pi * along / wavelength + phase + curvature + color_phase)
    secondary = torch.sin(2 * math.pi * (along * 0.41 + y * h * 0.07) / wavelength + phase)
    amplitude = _uniform(image, 0.012, 0.035, generator)
    return straight_through_clamp(image + s * amplitude * (fringes + 0.25 * secondary))


@dataclass(frozen=True)
class S2CResult:
    captured_image: Tensor
    homography_matrix: Tensor  # Bx3x3, source -> capture, pixel coordinates
    corner_offsets: Tensor  # Bx4x2, destination minus source
    source_corners: Tensor  # TL, TR, BR, BL, pixel centers
    destination_corners: Tensor
    valid_mask: Tensor  # Bx1xHxW; geometric visibility before later stages
    pitch_yaw_roll_deg: Tensor  # Bx3; additional corner jitter/crop is in H


def _corners(image: Tensor) -> Tensor:
    h, w = image.shape[-2:]
    return image.new_tensor([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).expand(image.shape[0], -1, -1)


def _identity_result(image: Tensor) -> S2CResult:
    b, _, h, w = image.shape
    corners = _corners(image)
    return S2CResult(image, torch.eye(3, device=image.device, dtype=image.dtype).expand(b, -1, -1).clone(),
                     torch.zeros_like(corners), corners, corners,
                     torch.ones((b, 1, h, w), device=image.device, dtype=torch.bool),
                     image.new_zeros((b, 3)))


def homography_from_corners(source: Tensor, destination: Tensor) -> Tensor:
    """Differentiable normalized eight-DOF DLT solve for Bx4x2 points.

    Coordinates are Hartley-normalized before solving to avoid the poor
    conditioning of raw pixel-coordinate equations. Degenerate inputs raise
    torch.linalg.LinAlgError; channel-generated quadrilaterals are nondegenerate.
    """
    if source.ndim != 3 or source.shape[-2:] != (4, 2) or destination.shape != source.shape:
        raise ValueError("source and destination must have matching (B,4,2) shapes")

    def normalize(points: Tensor) -> tuple[Tensor, Tensor]:
        center = points.mean(dim=1)
        centered = points - center[:, None]
        scale = math.sqrt(2) / centered.square().sum(-1).mean(-1).sqrt().clamp_min(1e-8)
        zero, one = torch.zeros_like(scale), torch.ones_like(scale)
        transform = torch.stack((scale, zero, -scale * center[:, 0], zero, scale,
                                  -scale * center[:, 1], zero, zero, one), dim=-1).reshape(-1, 3, 3)
        return centered * scale[:, None, None], transform

    src, source_transform = normalize(source)
    dst, destination_transform = normalize(destination)
    x, y = src.unbind(-1)
    u, v = dst.unbind(-1)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    row_u = torch.stack((x, y, one, zero, zero, zero, -u * x, -u * y), dim=-1)
    row_v = torch.stack((zero, zero, zero, x, y, one, -v * x, -v * y), dim=-1)
    equations = torch.stack((row_u, row_v), dim=-2).reshape(-1, 8, 8)
    values = dst.reshape(-1, 8, 1)
    solution = torch.linalg.solve(equations, values).squeeze(-1)
    normalized_h = torch.cat((solution, torch.ones_like(solution[:, :1])), dim=-1).reshape(-1, 3, 3)
    matrix = torch.linalg.solve(destination_transform, normalized_h @ source_transform)
    return matrix / matrix[:, 2:3, 2:3]


def warp_perspective(image: Tensor, homography_matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Warp source->capture H by inverse sampling, using pixel-center geometry.

    Returns image and a boolean visibility mask excluding border replication.
    Inverse-warping cannot recover cropped pixels or interpolation losses.
    """
    b, _, h, w = image.shape
    if homography_matrix.shape != (b, 3, 3):
        raise ValueError("homography_matrix must have shape (B,3,3)")
    y, x = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype),
                          torch.arange(w, device=image.device, dtype=image.dtype), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1).reshape(1, h * w, 3).expand(b, -1, -1)
    homogeneous = pixels @ torch.linalg.inv(homography_matrix).transpose(1, 2)
    denominator = homogeneous[..., 2:3]
    safe_denominator = torch.where(denominator >= 0, denominator.clamp_min(1e-6), denominator.clamp_max(-1e-6))
    points = homogeneous[..., :2] / safe_denominator
    normalized = (points + 0.5) * image.new_tensor([2 / w, 2 / h]) - 1
    grid = normalized.reshape(b, h, w, 2)
    warped = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)
    visible = ((points[..., 0] >= 0) & (points[..., 0] <= w - 1) &
               (points[..., 1] >= 0) & (points[..., 1] <= h - 1)).reshape(b, 1, h, w)
    return warped, visible


def perspective_homography(
    image: Tensor, severity: float, *, generator: torch.Generator | None = None,
) -> S2CResult:
    s = _validate(image, severity)
    if s == 0:
        return _identity_result(image)
    b, _, h, w = image.shape
    corners = _corners(image)
    angles = _uniform(image, -25 * s, 25 * s, generator, 3).reshape(b, 3)
    pitch, yaw, roll = torch.deg2rad(angles).unbind(-1)
    cp, sp, cy, sy, cr, sr = pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin(), roll.cos(), roll.sin()
    # Rz @ Ry @ Rx: pinhole projection of a rotated planar screen.
    rotation = torch.stack((cr * cy, cr * sy * sp - sr * cp, cr * sy * cp + sr * sp,
                             sr * cy, sr * sy * sp + cr * cp, sr * sy * cp - cr * sp,
                             -sy, cy * sp, cy * cp), dim=-1).reshape(b, 3, 3)
    center = image.new_tensor([(w - 1) / 2, (h - 1) / 2])
    pixel_scale = (h - 1) / 2
    plane = torch.cat(((corners - center) / pixel_scale, torch.zeros_like(corners[..., :1])), dim=-1)
    rotated = plane @ rotation.transpose(1, 2)
    distance = 3.5 * max(1.0, w / h)
    projected = rotated[..., :2] * distance / (distance + rotated[..., 2:3])
    crop_scale = _uniform(image, 1 - 0.10 * s, 1 + 0.35 * s, generator).reshape(b, 1, 1)
    translation = _uniform(image, -0.10 * s, 0.10 * s, generator, 2).reshape(b, 1, 2) * image.new_tensor([w, h])
    jitter = (torch.rand((b, 4, 2), device=image.device, dtype=image.dtype, generator=generator) - 0.5) * (0.04 * s * min(h, w))
    destination = projected * pixel_scale * crop_scale + center + translation + jitter
    matrix = homography_from_corners(corners, destination)
    warped, visible = warp_perspective(image, matrix)
    return S2CResult(straight_through_clamp(warped), matrix, destination - corners, corners,
                     destination, visible, angles)


def blur(
    image: Tensor, severity: float, *, generator: torch.Generator | None = None, kernel_size: int = 7,
) -> Tensor:
    s = _validate(image, severity)
    if kernel_size not in (5, 7):
        raise ValueError("kernel_size must be 5 or 7")
    if s == 0:
        return image
    b, c, h, w = image.shape
    axis = torch.arange(kernel_size, dtype=image.dtype, device=image.device) - kernel_size // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    angle = _uniform(image, -math.pi, math.pi, generator).reshape(b, 1, 1)
    u, v = xx * angle.cos() + yy * angle.sin(), -xx * angle.sin() + yy * angle.cos()
    major = _uniform(image, 0.2 + 0.5 * s, 0.2 + 1.6 * s, generator).reshape(b, 1, 1)
    minor = _uniform(image, 0.2 + 0.2 * s, 0.2 + 0.9 * s, generator).reshape(b, 1, 1)
    gaussian = (-0.5 * ((u / major) ** 2 + (v / minor) ** 2)).exp()
    length = _uniform(image, 0.5 + s, 0.5 + 2.5 * s, generator).reshape(b, 1, 1)
    motion = (-0.5 * (v / 0.35) ** 2).exp() * torch.sigmoid(4 * (length - u.abs()))
    choose_motion = (_uniform(image, 0, 1, generator) < 0.35).reshape(b, 1, 1)
    kernel = torch.where(choose_motion, motion, gaussian)
    kernel = kernel / kernel.sum((-2, -1), keepdim=True)
    weights = kernel[:, None].expand(-1, c, -1, -1).reshape(b * c, 1, kernel_size, kernel_size)
    padded = F.pad(image.reshape(1, b * c, h, w), [kernel_size // 2] * 4, mode="replicate")
    result = F.conv2d(padded, weights, groups=b * c).reshape(b, c, h, w)
    return straight_through_clamp(result)


def sensor_noise(image: Tensor, severity: float, *, generator: torch.Generator | None = None) -> Tensor:
    s = _validate(image, severity)
    if s == 0:
        return image
    gain = _uniform(image, 1 - 0.08 * s, 1 + 0.08 * s, generator, 3)
    gamma = _uniform(image, 1 - 0.15 * s, 1 + 0.15 * s, generator)
    balanced = straight_through_clamp(image * gain)
    # Epsilon keeps the derivative of gamma and sqrt finite at black.
    corrected = (balanced + 1e-5).pow(gamma) - (1e-5 ** gamma)
    shot = _uniform(image, 0.00015, 0.0012, generator) * s * s
    read = _uniform(image, 0.000005, 0.00004, generator) * s * s
    variance = corrected.clamp_min(0) * shot + read
    noise = torch.randn(image.shape, dtype=image.dtype, device=image.device, generator=generator)
    return straight_through_clamp(corrected + noise * variance.sqrt())


class DiffJPEG420(nn.Module):
    """Standard 8x8 orthonormal DCT, JPEG tables, true half-resolution chroma.

    RGB is normalized to [0,1]; DCT/quantization work in JPEG 0..255 units.
    Chroma is quantized at half resolution, then bilinearly upsampled after
    IDCT, matching the block geometry of 4:2:0 rather than full-resolution CbCr.
    There is no entropy coding or byte-stream generation in this training op.
    """

    def __init__(self) -> None:
        super().__init__()
        n = torch.arange(8, dtype=torch.float64)
        frequencies = n[:, None]
        dct = 0.5 * torch.cos(math.pi * (2 * n + 1) * frequencies / 16)
        dct[0] /= math.sqrt(2)
        self.register_buffer("dct_matrix", dct)
        self.register_buffer("luma_table", torch.tensor([
            [16,11,10,16,24,40,51,61], [12,12,14,19,26,58,60,55],
            [14,13,16,24,40,57,69,56], [14,17,22,29,51,87,80,62],
            [18,22,37,56,68,109,103,77], [24,35,55,64,81,104,113,92],
            [49,64,78,87,103,121,120,101], [72,92,95,98,112,100,103,99]], dtype=torch.float32))
        self.register_buffer("chroma_table", torch.tensor([
            [17,18,24,47,99,99,99,99], [18,21,26,66,99,99,99,99],
            [24,26,56,99,99,99,99,99], [47,66,99,99,99,99,99,99],
            [99,99,99,99,99,99,99,99], [99,99,99,99,99,99,99,99],
            [99,99,99,99,99,99,99,99], [99,99,99,99,99,99,99,99]], dtype=torch.float32))

    def dct_2d(self, blocks: Tensor) -> Tensor:
        matrix = self.dct_matrix.to(device=blocks.device, dtype=blocks.dtype)
        return matrix @ blocks @ matrix.T

    def idct_2d(self, coefficients: Tensor) -> Tensor:
        matrix = self.dct_matrix.to(device=coefficients.device, dtype=coefficients.dtype)
        return matrix.T @ coefficients @ matrix

    def quantization_tables(self, severity: float) -> tuple[Tensor, Tensor]:
        quality = 100 - 50 * severity
        scale = 200 - 2 * quality  # Q is always >=50 in this curriculum
        return tuple(((table * scale + 50) / 100).floor().clamp(1, 255)
                     for table in (self.luma_table, self.chroma_table))

    def _codec_plane(self, plane: Tensor, table: Tensor) -> Tensor:
        b, c, h, w = plane.shape
        blocks = (plane - 128).reshape(b, c, h // 8, 8, w // 8, 8).permute(0, 1, 2, 4, 3, 5)
        coefficients = self.dct_2d(blocks)
        table = table.to(device=plane.device, dtype=plane.dtype)
        quantized = straight_through_round(coefficients / table) * table
        restored = self.idct_2d(quantized).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)
        return restored + 128

    def forward(self, image: Tensor, severity: float = 1.0) -> Tensor:
        s = _validate(image, severity)
        if s == 0:
            return image
        h, w = image.shape[-2:]
        padded = F.pad(image * 255, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
        red, green, blue = padded.split(1, dim=1)
        luma = 0.299 * red + 0.587 * green + 0.114 * blue
        cb = 128 - 0.168736 * red - 0.331264 * green + 0.5 * blue
        cr = 128 + 0.5 * red - 0.418688 * green - 0.081312 * blue
        chroma = F.avg_pool2d(torch.cat((cb, cr), dim=1), 2, 2)
        luma_table, chroma_table = self.quantization_tables(s)
        restored_y = self._codec_plane(luma, luma_table)
        restored_chroma = self._codec_plane(chroma, chroma_table)
        restored_chroma = F.interpolate(restored_chroma, size=padded.shape[-2:], mode="bilinear", align_corners=False)
        cb, cr = (restored_chroma - 128).split(1, dim=1)
        restored = torch.cat((restored_y + 1.402 * cr,
                               restored_y - 0.344136 * cb - 0.714136 * cr,
                               restored_y + 1.772 * cb), dim=1) / 255
        return straight_through_clamp(restored[..., :h, :w])


def diff_jpeg_420(image: Tensor, severity: float) -> Tensor:
    """Convenience entry point; retain DiffJPEG420 for repeated training calls."""
    return DiffJPEG420().to(device=image.device, dtype=image.dtype)(image, severity)


class DifferentiableS2CChannel(nn.Module):
    """Stochastic camera channel with curriculum severity and stage ablations.

    Sampling uses the input device. To replay a capture, use a same-device
    torch.Generator reset to the same seed. eval() retains randomness because
    this module is an augmentation channel, not a trained predictor.
    """

    def __init__(self, stages: Sequence[str] | None = None, *, kernel_size: int = 7,
                 capture_size: int | None = None) -> None:
        super().__init__()
        self.stages = tuple(STAGES if stages is None else stages)
        if len(set(self.stages)) != len(self.stages) or any(stage not in STAGES for stage in self.stages):
            raise ValueError(f"stages must be a unique subset of {STAGES}")
        if tuple(stage for stage in STAGES if stage in self.stages) != self.stages:
            raise ValueError("stages must preserve physical channel order")
        if kernel_size not in (5, 7):
            raise ValueError("kernel_size must be 5 or 7")
        self.kernel_size = kernel_size
        if capture_size is not None and (isinstance(capture_size, bool) or not isinstance(capture_size, int) or capture_size < 8):
            raise ValueError("capture_size must be an integer >=8")
        self.capture_size = capture_size
        self.jpeg = DiffJPEG420()

    def _center_crop(self, image: Tensor) -> Tensor:
        if self.capture_size is None:
            return image
        h, w = image.shape[-2:]
        n = self.capture_size
        if min(h, w) < n or (h - n) % 2 or (w - n) % 2:
            raise ValueError("canvas must contain a centered capture with integer pixel offset")
        y, x = (h - n) // 2, (w - n) // 2
        return image[..., y:y + n, x:x + n]

    def _warp_canvas(self, canvas: Tensor, matrix: Tensor) -> tuple[Tensor, Tensor]:
        """Sample the real surrounding canvas, not replicated inner-patch edges.

        H uses coordinates relative to the centered capture-sized source patch.
        The reported mask marks genuine canvas support before blur/compression.
        """
        n = self.capture_size
        assert n is not None
        b, _, h, w = canvas.shape
        yy, xx = torch.meshgrid(torch.arange(n, device=canvas.device, dtype=canvas.dtype),
                                 torch.arange(n, device=canvas.device, dtype=canvas.dtype), indexing="ij")
        points = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(1, n * n, 3).expand(b, -1, -1)
        source = points @ torch.linalg.inv(matrix).transpose(1, 2)
        source = source[..., :2] / source[..., 2:3].clamp_min(1e-6)
        source = source + canvas.new_tensor([(w - n) / 2, (h - n) / 2])
        grid = ((source + 0.5) * canvas.new_tensor([2 / w, 2 / h]) - 1).reshape(b, n, n, 2)
        visible = ((source[..., 0] >= 0) & (source[..., 0] <= w - 1) &
                   (source[..., 1] >= 0) & (source[..., 1] <= h - 1)).reshape(b, 1, n, n)
        return F.grid_sample(canvas, grid, align_corners=False, padding_mode="border"), visible

    def forward(
        self, watermarked_screen: Tensor, severity: float = 0.5,
        *, generator: torch.Generator | None = None,
    ) -> S2CResult:
        s = _validate(watermarked_screen, severity)
        result = _identity_result(self._center_crop(watermarked_screen))
        if s == 0:
            return result
        image = watermarked_screen
        for stage in self.stages:
            if stage == "perspective_homography":
                result = perspective_homography(self._center_crop(image), s, generator=generator)
                if self.capture_size is not None:
                    image, visible = self._warp_canvas(image, result.homography_matrix)
                    result = replace(result, captured_image=image, valid_mask=visible)
                else:
                    image = result.captured_image
            elif stage == "diff_jpeg_420":
                image = self.jpeg(self._center_crop(image), s)
            elif stage == "blur":
                image = blur(self._center_crop(image), s, generator=generator, kernel_size=self.kernel_size)
            else:
                if stage == "sensor_noise":
                    image = self._center_crop(image)
                image = {"glare": glare, "moire": moire, "sensor_noise": sensor_noise}[stage](image, s, generator=generator)
        return replace(result, captured_image=self._center_crop(image))
