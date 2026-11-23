"""Final-push regressions; the original recovery thresholds stay unchanged."""

import math

import numpy as np
import pytest
import torch

from steganet_ml.model import StegaNetPipeline, StegaDecoder
from steganet_ml.optical_basis import neural_optical_basis
from steganet_ml.refinement import LocalPilotEvidence, rectify_with_flow


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


def test_long_wavelength_basis_is_orthogonal_and_inside_strict_band():
    basis = neural_optical_basis()
    f = np.fft.fftfreq(256) * 256
    y, x = np.meshgrid(f, f, indexing="ij")
    radius = np.hypot(x, y)
    for image in (basis.carriers, basis.pilot[None], basis.synchronization_template[None]):
        support = np.abs(np.fft.fft2(image)) > 1
        active_radius = radius[support.any(0)]
        assert np.all(active_radius >= 13)
        assert np.all(active_radius <= 19.5)
    codebook = np.concatenate((basis.carriers, basis.pilot[None]), axis=0).reshape(129, -1)
    np.testing.assert_allclose(codebook @ codebook.T / 65536, np.eye(129), atol=2e-6)
    assert not np.any(basis.band_mask & ((radius <= 256 / 20) | (radius >= 256 / 6)))


def test_clean_watermark_has_zero_orthogonal_color_references_at_full_resolution():
    decoder = StegaDecoder().double().eval()
    received = []
    handle = decoder.denoiser.entry.register_forward_pre_hook(lambda module, args: received.append(args[0].detach()))
    wave = torch.from_numpy(neural_optical_basis().pilot.copy()).double()[None, None] * .003
    screen = .5 + wave * decoder.watermark_direction.view(1, 3, 1, 1)
    with torch.no_grad():
        decoder(screen)
    handle.remove()
    assert received[0].shape == (1, 7, 256, 256)
    assert received[0][:, 0].abs().mean() > .01
    assert received[0][:, 1:3].abs().max() < 1e-12


def test_high_contrast_does_not_erase_visible_pixels():
    decoder = StegaDecoder().eval()
    y, x = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
    gray = .5 + .3 * torch.sin(2 * math.pi * x / 10) * torch.cos(2 * math.pi * y / 17)
    image = gray[None, None].expand(1, 3, -1, -1).contiguous()
    with torch.no_grad():
        output = decoder(image)
    weight = output.aligned_reliability
    assert (weight > .01).float().mean() > .95
    assert weight.mean() > .20


def test_local_pilot_maps_measure_shift_and_backpropagate():
    decoder = StegaDecoder()
    pilot = torch.fft.ifft2(decoder.pilot_spectrum).real[None, None]
    field = decoder.shift(pilot, torch.tensor([[3., -2.]])).detach().requires_grad_()
    evidence = LocalPilotEvidence(pilot[0, 0])
    maps, shifts, _ = evidence(field, torch.zeros(1, 2))
    assert maps.shape == (1, 4, 17, 17)
    torch.testing.assert_close(shifts, torch.tensor([[[-3., 2.]]]).expand(1, 4, 2), atol=.35, rtol=0)
    shifts.square().mean().backward()
    assert torch.isfinite(field.grad).all() and field.grad.abs().sum() > 0


def test_residual_sampler_uses_pixel_center_flow_convention():
    image = torch.rand(1, 3, 256, 256, requires_grad=True)
    identity = torch.eye(3)[None]
    flow = torch.zeros(1, 2, 256, 256)
    flow[:, 0] = 2
    output, visible = rectify_with_flow(image, identity, flow)
    torch.testing.assert_close(output[..., :-2], image[..., 2:], atol=2e-5, rtol=0)
    assert visible[..., :-2].all() and not visible[..., -2:].any()
    output.sum().backward()
    assert torch.isfinite(image.grad).all()


def test_coarse_training_rectifier_has_no_learned_flow_or_second_regressor():
    model = StegaNetPipeline()
    assert not hasattr(model.rectifier, "fine_refiner")
    image = torch.rand(1, 3, 256, 256, requires_grad=True)
    output = model.rectifier(image)
    assert output.coarse_corner_offsets.shape == output.predicted_corner_offsets.shape == (1, 4, 2)
    assert output.coarse_rectified_image.shape == output.rectified_image.shape == image.shape
    assert output.local_pilot_maps.shape == (1, 4, 17, 17)
    assert output.local_flow.shape == (1, 2, 256, 256)
    assert output.local_flow.abs().max() <= 4
    center = torch.tensor([[[127.5, 127.5]]])
    from steganet_ml.geometry import transform_points
    torch.testing.assert_close(transform_points(output.homography_matrix, center), center, atol=5e-4, rtol=0)
    output.rectified_image.square().mean().backward()
    assert torch.isfinite(image.grad).all()
    assert output.local_flow.count_nonzero() == 0
    assert model.rectifier.corner_head.weight.grad.abs().sum() > 0


def test_encoder_final_push_strength_budget_for_unseen_bits():
    torch.manual_seed(671221)
    model = StegaNetPipeline()
    with torch.no_grad():
        tile = model.encoder(torch.randint(0, 2, (4, 128)).float())
    assert tile.abs().max() <= 6 / 255 + 1e-7
    assert tile.mean((-2, -1)).abs().max() < 1e-7
    assert (-10 * tile.square().mean((1, 2, 3)).log10()).min() >= 40.05


def test_denoising_target_tracks_acquired_phase_without_erasing_signal():
    from steganet_ml.model import RectifierOutput, DecoderOutput
    from steganet_ml.noise_layer import DifferentiableS2CChannel
    from steganet_ml.train import geometric_field_target
    model = StegaNetPipeline()
    scalar = torch.from_numpy(neural_optical_basis().pilot.copy())[None, None]
    identity = torch.eye(3)[None]
    flow = torch.zeros(1, 2, 256, 256)
    lag = torch.tensor([[-35., 69.]])  # True phase (-45,69), acquired x is off by 10.
    geometry = RectifierOutput(torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 2), identity,
                               torch.zeros(1, 1), torch.ones_like(scalar), local_flow=flow)
    decoded = DecoderOutput(torch.zeros(1, 128), torch.ones(1, 128), scalar, scalar, lag,
                             torch.ones(1, 1), local_phase_flow=flow)
    target = geometric_field_target(model, DifferentiableS2CChannel(capture_size=256), scalar,
                                    [(83, 197)], identity, geometry, decoded)
    expected = model.decoder.shift(scalar, torch.tensor([[10., 0.]]))
    torch.testing.assert_close(target, expected, atol=4e-5, rtol=0)
    assert (target - scalar).square().mean() > .1


def test_absent_pilot_has_no_geometry_gradient():
    from steganet_ml.train import present_geometry_loss
    prediction = torch.zeros(2, 4, 2, requires_grad=True)
    target = torch.full_like(prediction, .1)
    present_geometry_loss(prediction, target, torch.tensor([1., 0.])).backward()
    assert prediction.grad[0].abs().sum() > 0
    assert prediction.grad[1].count_nonzero() == 0


def test_multiple_forward_graphs_share_no_mutated_color_constant():
    model = StegaNetPipeline()
    first = torch.rand(1, 3, 256, 256, requires_grad=True)
    second = torch.rand(1, 3, 256, 256, requires_grad=True)
    _, output1 = model(first)
    _, output2 = model(second)
    (output1.bit_logits.square().mean() + output2.bit_logits.square().mean()).backward()
    for image in (first, second):
        assert image.grad is not None and torch.isfinite(image.grad).all()
        assert image.grad.abs().sum() > 0


def test_presence_calibration_does_not_disable_gate_below_point_one():
    from steganet_ml.calibration import select_presence_threshold
    scores = torch.tensor([.06, .5, .8, .01, .04, .2])
    labels = torch.tensor([True, True, True, False, False, False])
    threshold = select_presence_threshold(scores, labels)
    assert threshold == pytest.approx(.06)
    assert (scores[labels] >= threshold).all()
    assert (scores[~labels] < threshold).sum() == 2
