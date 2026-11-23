"""Phase 2 physical-channel invariants on CPU and available CUDA hardware."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.fft import dctn
import torch
from torch.nn import functional as F

from steganet_ml.backgrounds import generate_ui_batch
from steganet_ml.diagnostics import benchmark_channel
from steganet_ml.noise_layer import (
    STAGES, DiffJPEG420, DifferentiableS2CChannel, homography_from_corners,
    perspective_homography, straight_through_clamp, straight_through_round,
    warp_perspective,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MEASUREMENTS: dict[str, list] = {"gradient_checks": [], "benchmarks": []}


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    # This test/benchmark setting is intentionally absent from library imports.
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=DEVICES)
def device(request) -> torch.device:
    return torch.device(request.param)


def generator(device: torch.device, seed: int = 41) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def assert_image(image: torch.Tensor, shape: tuple[int, ...]) -> None:
    assert image.shape == shape
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()
    assert image.min() >= 0 and image.max() <= 1


@pytest.mark.parametrize("theme", ["light", "dark", "mixed"])
@pytest.mark.parametrize("height,width", [(256, 256), (129, 193)])
def test_background_diversity_and_replay(device: torch.device, theme: str, height: int, width: int) -> None:
    image = generate_ui_batch(4, height, width, theme, device, generator=generator(device))
    assert_image(image, (4, 3, height, width))
    assert image.device == device or (device.type == "cuda" and image.device.type == "cuda")
    assert float(image.std()) > 0.04
    assert not torch.equal(image[0], image[1])
    assert float((image[..., 1:] - image[..., :-1]).abs().mean()) > 0.005
    means = image.mean((1, 2, 3))
    if theme == "light":
        assert means.min() > 0.55
    elif theme == "dark":
        assert means.max() < 0.40
    else:
        assert means.max() > 0.55 and means.min() < 0.40
    replay = generate_ui_batch(4, height, width, theme, device, generator=generator(device))
    assert torch.equal(image, replay)


@pytest.mark.parametrize("severity", [0.0, 0.5, 1.0])
def test_end_to_end_gradient_flow(device: torch.device, severity: float) -> None:
    screen = generate_ui_batch(4, device=device, generator=generator(device))
    residual = torch.zeros((4, 3, 256, 256), device=device, requires_grad=True)
    result = DifferentiableS2CChannel().to(device)(screen + residual, severity, generator=generator(device, 76))
    assert_image(result.captured_image, tuple(residual.shape))
    assert result.homography_matrix.shape == (4, 3, 3)
    assert result.corner_offsets.shape == (4, 4, 2)
    assert torch.isfinite(result.homography_matrix).all()
    assert torch.linalg.det(result.homography_matrix).abs().min() > 0.05
    loss = result.captured_image.square().mean() + 0.03 * result.captured_image.mean()
    loss.backward()
    assert residual.is_leaf and residual.grad is not None
    assert torch.isfinite(residual.grad).all()
    norms = residual.grad.square().sum((0, 2, 3)).sqrt()
    nonzero = (residual.grad.abs() > 1e-12).float().mean((0, 2, 3))
    assert norms.min() > 1e-5
    assert nonzero.min() > 0.25
    MEASUREMENTS["gradient_checks"].append(dict(device=str(device), severity=severity,
        channel_l2_norms=norms.cpu().tolist(), nonzero_fractions=nonzero.cpu().tolist()))
    if severity == 0:
        assert torch.equal(result.captured_image, screen)
        assert torch.equal(result.homography_matrix, torch.eye(3, device=device).expand(4, -1, -1))
        assert result.valid_mask.all()
        assert result.corner_offsets.count_nonzero() == 0


@pytest.mark.parametrize("stage", STAGES)
def test_individual_stage_gradients_shape_and_replay(device: torch.device, stage: str) -> None:
    source = generate_ui_batch(2, 131, 197, device=device, generator=generator(device, 78))
    residual = torch.zeros_like(source, requires_grad=True)
    channel = DifferentiableS2CChannel(stages=(stage,)).to(device)
    result = channel(source + residual, 1, generator=generator(device, 79))
    assert_image(result.captured_image, tuple(source.shape))
    assert not torch.equal(source, result.captured_image)
    result.captured_image.square().mean().backward()
    assert residual.grad is not None and torch.isfinite(residual.grad).all()
    assert residual.grad.abs().sum((0, 2, 3)).min() > 1e-3
    replay = channel(source, 1, generator=generator(device, 79))
    assert torch.equal(result.captured_image.detach(), replay.captured_image)
    identity = channel(source, 0)
    assert torch.equal(identity.captured_image, source)


def test_homography_inverse_visible_interior(device: torch.device) -> None:
    h, w = 128, 192
    y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device), torch.linspace(0, 1, w, device=device), indexing="ij")
    image = torch.stack((x, y, 0.25 + 0.25 * x * y)).unsqueeze(0).repeat(4, 1, 1, 1)
    result = perspective_homography(image, 1, generator=generator(device, 812))
    homogeneous = torch.cat((result.source_corners, torch.ones_like(result.source_corners[..., :1])), dim=-1)
    projected = homogeneous @ result.homography_matrix.transpose(1, 2)
    projected = projected[..., :2] / projected[..., 2:3]
    torch.testing.assert_close(projected, result.destination_corners, atol=1e-3, rtol=1e-5)
    inverse = torch.linalg.inv(result.homography_matrix)
    recovered, visible = warp_perspective(result.captured_image, inverse)
    carried_valid, _ = warp_perspective(result.valid_mask.float().expand(-1, 3, -1, -1), inverse)
    valid = visible & (carried_valid[:, :1] > 0.999)
    # Exclude interpolation and replicated-border footprints, not hidden errors.
    valid = F.avg_pool2d(valid.float(), 7, 1, 3) > 0.999
    assert valid.float().mean() > 0.3
    error = (recovered - image).abs()[valid.expand_as(image)]
    assert float(error.mean()) < 2e-4
    assert float(error.max()) < 0.003
    identity = result.homography_matrix @ inverse
    torch.testing.assert_close(identity, torch.eye(3, device=device).expand(4, -1, -1), atol=2e-5, rtol=1e-5)


def test_identity_warp_pixel_center_convention(device: torch.device) -> None:
    source = torch.rand((2, 3, 129, 197), device=device, generator=generator(device))
    result, _ = warp_perspective(source, torch.eye(3, device=device).expand(2, -1, -1))
    # Normalized-coordinate round trips cost a few float32 ULPs times image
    # width; this bound is far below a 1/255 level or a half-pixel offset.
    torch.testing.assert_close(result, source, atol=4e-5, rtol=0)


def test_homography_corner_gradcheck() -> None:
    source = torch.tensor([[[0, 0], [255, 0], [255, 255], [0, 255]]], dtype=torch.float64)
    destination = torch.tensor([[[12, 23], [241, 5], [249, 230], [7, 247]]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda points: homography_from_corners(source, points),
                                   (destination,), eps=1e-5, atol=1e-5, rtol=1e-3)


def test_dct_matches_independent_reference_and_inverse(device: torch.device) -> None:
    reference = np.random.default_rng(112).normal(size=(2, 3, 8, 8))
    source = torch.from_numpy(reference).to(device).requires_grad_()
    codec = DiffJPEG420().to(device)
    coefficients = codec.dct_2d(source)
    np.testing.assert_allclose(coefficients.detach().cpu().numpy(), dctn(reference, axes=(-2, -1), norm="ortho"), atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(codec.idct_2d(coefficients), source, atol=1e-12, rtol=1e-10)
    coefficients.square().sum().backward()
    torch.testing.assert_close(source.grad, 2 * source.detach(), atol=1e-11, rtol=1e-10)


def test_jpeg_tables_420_and_quality(device: torch.device) -> None:
    codec = DiffJPEG420().to(device)
    luma, chroma = codec.quantization_tables(1)
    assert torch.equal(luma, codec.luma_table) and torch.equal(chroma, codec.chroma_table)
    low, _ = codec.quantization_tables(0)
    assert torch.equal(low, torch.ones_like(low))
    y, x = torch.meshgrid(torch.arange(64, device=device), torch.arange(64, device=device), indexing="ij")
    checker = ((x + y) % 2).float() * 2 - 1
    source = torch.stack((0.5 + 0.2 * checker, 0.5 - (0.299 - 0.114) / 0.587 * 0.2 * checker,
                          0.5 - 0.2 * checker)).unsqueeze(0)
    result = codec(source, 1)
    # Isoluminant one-pixel chroma vanishes under 2x2 4:2:0 pooling.
    assert float(result.std()) < 1e-5
    source = torch.rand((2, 3, 65, 97), device=device, generator=generator(device))
    mild, strong = codec(source, 0.25), codec(source, 1)
    assert float((strong - source).square().mean()) > float((mild - source).square().mean())
    assert torch.equal(codec(source, 0), source)


def test_straight_through_surrogate_contract() -> None:
    source = torch.tensor([-2.0, -0.4, 0.2, 0.8, 1.7], requires_grad=True)
    bounded = straight_through_clamp(source)
    torch.testing.assert_close(bounded, source.detach().clamp(0, 1))
    bounded.sum().backward()
    torch.testing.assert_close(source.grad, torch.ones_like(source))
    source.grad = None
    rounded = straight_through_round(source)
    assert torch.equal(rounded, source.detach().round())
    rounded.sum().backward()
    assert torch.equal(source.grad, torch.ones_like(source))


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_extreme_intensities_finite_gradients(device: torch.device, level: float) -> None:
    source = torch.full((2, 3, 64, 80), level, device=device, requires_grad=True)
    image = DifferentiableS2CChannel().to(device)(source, 1, generator=generator(device)).captured_image
    assert_image(image, tuple(source.shape))
    image.mean().backward()
    assert torch.isfinite(source.grad).all()
    assert source.grad.abs().sum() > 0


def test_throughput_benchmark(device: torch.device) -> None:
    result = benchmark_channel(device, iterations=10, warmup=3)
    assert np.isfinite(result["forward_backward_median_ms"]) and result["forward_backward_median_ms"] > 0
    MEASUREMENTS["benchmarks"].append(result)


@pytest.mark.parametrize("severity", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_severity(severity: float) -> None:
    with pytest.raises(ValueError):
        DifferentiableS2CChannel()(torch.zeros(1, 3, 32, 32), severity)


def test_invalid_inputs_and_configuration() -> None:
    for args in [(0, 32, 32, "mixed"), (1, 4, 32, "light"), (1, 32, 32, "sepia")]:
        with pytest.raises(ValueError):
            generate_ui_batch(*args)
    with pytest.raises(TypeError):
        generate_ui_batch(True)
    for stages in [("unknown",), ("blur", "glare"), ("moire", "moire")]:
        with pytest.raises(ValueError):
            DifferentiableS2CChannel(stages)
    with pytest.raises(ValueError):
        DifferentiableS2CChannel(kernel_size=9)
    with pytest.raises(ValueError):
        DifferentiableS2CChannel()(torch.zeros(1, 32, 32))
    with pytest.raises(TypeError):
        DifferentiableS2CChannel()(torch.zeros(1, 3, 32, 32, dtype=torch.uint8))


def teardown_module() -> None:
    artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "phase2_metrics.json").write_text(json.dumps(MEASUREMENTS, indent=2), encoding="utf-8")
