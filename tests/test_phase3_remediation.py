"""Regression checks for the remediation; accuracy thresholds stay unchanged."""

import numpy as np
import pytest
import torch

from core_crypto_ecc.payload import StegaPayload, decode_bits_to_payload, encode_payload_to_bits
from steganet_ml.geometry import factor_intrinsic_homography, transform_points
from steganet_ml.model import DecoderOutput, RectifierOutput, StegaDecoder, StegaNetPipeline
from steganet_ml.noise_layer import DifferentiableS2CChannel
from steganet_ml.acquisition import CarrierEnergyAcquisition
from steganet_ml.optical_basis import neural_optical_basis


def test_exact_projective_center_factor_and_source_translation_invariance() -> None:
    matrix = torch.tensor([[[1.12, .15, 19.], [-.08, .94, -13.], [.0005, -.0003, 1.]]], dtype=torch.float64)
    intrinsic, translation = factor_intrinsic_homography(matrix)
    center = torch.tensor([[[127.5, 127.5]]], dtype=torch.float64)
    torch.testing.assert_close(transform_points(intrinsic, center), center, atol=1e-10, rtol=1e-10)
    shift = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    shift[:, :2, 2] = -translation
    reconstructed = intrinsic @ shift
    reconstructed /= reconstructed[:, 2:3, 2:3].clone()
    torch.testing.assert_close(reconstructed, matrix, atol=1e-10, rtol=1e-10)
    nuisance = torch.tensor([[[1., 0, 47.], [0, 1., -91.], [0, 0, 1.]]], dtype=torch.float64)
    moved_intrinsic, _ = factor_intrinsic_homography(matrix @ nuisance)
    torch.testing.assert_close(moved_intrinsic, intrinsic, atol=1e-10, rtol=1e-10)


def test_intrinsic_corner_factor_gradients() -> None:
    matrix = torch.tensor([[[1.02, .04, 8.], [-.02, 1.08, -7.], [.0002, -.0001, 1.]]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda h: factor_intrinsic_homography(h)[0], (matrix,), eps=1e-5, atol=1e-4, rtol=1e-3)


def test_spectral_features_preserve_full_bin_crop() -> None:
    model = StegaNetPipeline()
    spatial, spectral = model.rectifier.features(torch.rand(1, 3, 256, 256))
    assert spatial.shape == (1, 3, 64, 64)
    assert spectral.shape == (1, 7, 72, 72)
    # Two neighboring one-bin peaks still occupy two separate positions.
    original = torch.zeros(1, 1, 256, 256)
    original[..., 130, 141], original[..., 130, 142] = 1., .7
    crop = original[..., 92:164, 92:164]
    assert torch.count_nonzero(crop) == 2
    assert crop[..., 38, 49] == 1 and crop[..., 38, 50] == .7


@pytest.mark.parametrize("dx,dy", [(0.2, -0.15), (255.8, 197.3), (83.25, .2)])
def test_local_fractional_phase_refinement(dx: float, dy: float) -> None:
    decoder = StegaDecoder()
    pilot = torch.fft.ifft2(decoder.pilot_spectrum).real.view(1, 1, 256, 256)
    lag = torch.tensor([[dx, dy]])
    shifted = decoder.shift(pilot, -lag).requires_grad_()
    _, estimated, _ = decoder.align(shifted)
    error = (estimated - lag + 128) % 256 - 128
    assert error.abs().max() < .25
    estimated.square().mean().backward()
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all()


def test_zero_validity_removes_carrier_noise() -> None:
    decoder = StegaDecoder()
    output = decoder(torch.rand(1, 3, 256, 256), torch.zeros(1, 1, 256, 256))
    assert output.denoised_field.count_nonzero() == 0
    assert output.bit_logits.count_nonzero() == 0


def test_canvas_draws_real_adjacent_pixels_and_preserves_zero_severity() -> None:
    channel = DifferentiableS2CChannel(capture_size=256)
    canvas = torch.rand(1, 3, 512, 512, requires_grad=True)
    assert torch.equal(channel(canvas, 0).captured_image, canvas[..., 128:384, 128:384])
    # A source shift outside the inner 256 must sample the surrounding canvas.
    h = torch.tensor([[[1., 0, 50.], [0, 1., 0], [0, 0, 1.]]])
    warped, valid = channel._warp_canvas(canvas, h)
    torch.testing.assert_close(warped, canvas[..., 128:384, 78:334], atol=4e-5, rtol=0)
    assert valid.all()
    warped.sum().backward()
    assert canvas.grad[..., 128:384, 78:128].sum() > 0


def test_reduced_gate_accepts_valid_low_pilot_decode() -> None:
    model = StegaNetPipeline(presence_threshold=.1, pilot_threshold=3.3)
    payload = StegaPayload(4829, 37637, 31415)
    bits = torch.from_numpy(encode_payload_to_bits(payload).copy()).float().unsqueeze(0)
    logits = (bits * 2 - 1) * 6
    geometry = RectifierOutput(torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 2),
                               torch.eye(3).unsqueeze(0), torch.tensor([[0.]]), torch.ones(1, 1, 256, 256))
    decoded = DecoderOutput(logits, logits.abs().sigmoid(), torch.zeros(1, 1, 256, 256),
                             torch.zeros(1, 1, 256, 256), torch.zeros(1, 2), torch.tensor([[4.0]]))
    assert model.result_from_tensors(geometry, decoded, 0).decoded_payload == payload


def test_bounded_even_erasure_schedule_without_changing_phase1_default() -> None:
    payload = StegaPayload(4829, 37637, 31415)
    bits = encode_payload_to_bits(payload)
    confidence = np.ones(128)
    for byte in range(6):
        bits[byte * 8] ^= 1
        confidence[byte * 8] = .001
    assert decode_bits_to_payload(bits, confidence, erasure_counts=(0, 2, 4, 6)) == payload
    with pytest.raises(ValueError):
        decode_bits_to_payload(bits, confidence, erasure_counts=(0, 9))


def test_sparse_acquisition_matches_dense_carrier_energy() -> None:
    carriers = torch.from_numpy(neural_optical_basis().carriers.copy())
    field = torch.randn(1, 1, 256, 256)
    spectrum = torch.fft.fft2(field)
    # Use the same correlation convention (conjugate templates).
    dense = torch.fft.ifft2(spectrum * torch.fft.fft2(carriers)[None].conj()).real.square().sum(1, keepdim=True)
    dense = (dense - dense.mean((-2, -1), keepdim=True)) / dense.std((-2, -1), keepdim=True)
    sparse = CarrierEnergyAcquisition(carriers)(spectrum)
    torch.testing.assert_close(sparse, dense, atol=2e-5, rtol=2e-5)


def test_weighted_gram_readout_removes_mask_cross_talk() -> None:
    decoder = StegaDecoder()
    symbols = torch.randint(0, 2, (1, 128)).float() * 2 - 1
    field = (symbols @ decoder.carriers.flatten(1) * .05).reshape(1, 1, 256, 256)
    weight = torch.rand_like(field) * .8 + .2
    weight[..., :150, :100] = 0
    logits = decoder.carrier_readout(field * weight, weight)
    assert torch.equal(logits > 0, symbols > 0)


def test_crc_aided_secondary_phase_uses_no_expected_bits() -> None:
    model = StegaNetPipeline()
    payload = StegaPayload(4829, 37637, 31415)
    field = model.encoder.scalar_field(model.encode_payload(payload))
    field = torch.roll(field, (197, 83), dims=(-2, -1))
    wrong_bits = np.random.default_rng(471).integers(0, 2, 128, dtype=np.uint8)
    assert decode_bits_to_payload(wrong_bits, erasure_counts=(0, 2, 4, 6)) is None
    wrong_logits = torch.from_numpy(wrong_bits).float().reshape(1, 128) * 10 - 5
    scores = torch.zeros_like(field)
    scores[..., 88, 99] = 30
    scores[..., 197, 83] = 29
    geometry = RectifierOutput(torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 2),
                               torch.eye(3).unsqueeze(0), torch.tensor([[3.]]), torch.ones_like(field))
    decoded = DecoderOutput(wrong_logits, wrong_logits.abs().sigmoid(), field, field,
                             torch.tensor([[99., 88.]]), torch.tensor([[12.]]), torch.ones_like(field), scores)
    result = model.result_from_tensors(geometry, decoded, 0)
    assert result.decoded_payload == payload
    assert result.phase_candidate_rank == 1
