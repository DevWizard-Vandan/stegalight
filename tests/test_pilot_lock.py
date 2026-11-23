"""Boundary embedding and capture-only search regression checks."""

import pytest
import torch

from steganet_ml.model import StegaNetPipeline
from steganet_ml.pilot_lock import (balanced_reference_spectrum, matrix_parameters,
                                    parameter_matrix, refine_geometry_by_pilot)
from steganet_ml.optical_basis import neural_optical_basis
from steganet_ml.refinement import rectify_with_flow


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("value", [0., .005, .02, .5, .98, .995, 1.])
def test_pedestal_preserves_entire_wave_and_total_psnr(value):
    torch.manual_seed(40117)
    model = StegaNetPipeline()
    with torch.no_grad():
        tile = model.encoder(torch.randint(0, 2, (2, 128)).float())
        host = torch.full((2, 3, 259, 517), value)
        safe, residual = model.embedding_components(host, tile)
        marked = model.apply_to_screen(host, tile, use_pedestal=True)
    assert marked.min() >= 0 and marked.max() <= 1
    assert (-10*(marked-host).square().mean((1,2,3)).log10()).min() >= 40.05
    torch.testing.assert_close(marked-safe, residual, atol=6e-8, rtol=1e-5)
    repeated = tile.repeat(1, 1, 2, 3)[..., :259, :517]
    scale = (residual*repeated).sum((1,2,3)) / repeated.square().sum((1,2,3))
    torch.testing.assert_close(residual, repeated*scale[:, None, None, None], atol=1e-8, rtol=1e-5)
    # Uniform per-screen scaling preserves the color direction at every pixel.
    direction = model.encoder.color_direction()
    torch.testing.assert_close(residual[:, 0]/direction[0], residual[:, 2], atol=2e-9, rtol=1e-5)


def test_zero_watermark_never_changes_host():
    host = torch.rand(2, 3, 273, 319)
    assert torch.equal(StegaNetPipeline.apply_to_screen(host, torch.zeros(1, 3, 256, 256)), host)


def test_center_fixed_parameters_roundtrip():
    parameters = torch.tensor([[4., -3., 2., 6., .8, -.7]], dtype=torch.float64)
    torch.testing.assert_close(matrix_parameters(parameter_matrix(parameters)), parameters)


def test_label_free_lock_keeps_baselines_and_recovers_synthetic_warp():
    basis = neural_optical_basis()
    reference = torch.from_numpy(basis.pilot.copy() + .3*basis.synchronization_template.copy())
    template = balanced_reference_spectrum(reference)
    truth = parameter_matrix(torch.tensor([[4., -2., 2., -3., .5, -.4]]))
    flow = torch.zeros(1, 2, 256, 256)
    # Capture samples source at inverse H, while refinement samples at H.
    captured, _ = rectify_with_flow(reference[None, None], torch.linalg.inv(truth), flow)
    identity = torch.eye(3)[None]
    result = refine_geometry_by_pilot(captured, identity, template,
                                      torch.from_numpy(basis.band_mask.copy()), gradient_steps=16)
    assert (result.score >= result.identity_score).all()
    assert (result.score >= result.coarse_score).all()
    corners = torch.tensor([[[0., 0.], [255., 0.], [255., 255.], [0., 255.]]])
    from steganet_ml.geometry import transform_points
    error = (transform_points(result.matrix, corners)-transform_points(truth, corners)).square().mean().sqrt()
    assert error < 1.0


def test_decoder_is_continuous_without_local_flow():
    model = StegaNetPipeline()
    with torch.no_grad():
        output = model.decoder(torch.full((1, 3, 256, 256), .5))
    assert not hasattr(model.decoder, "local_phase_head")
    assert output.local_phase_flow.count_nonzero() == 0
    assert (output.aligned_reliability > .01).float().mean() > .95
    assert model.max_phase_candidates == 5


def test_fifth_peak_can_recover_payload_with_presence_gate():
    import numpy as np
    from core_crypto_ecc.payload import StegaPayload
    from steganet_ml.model import RectifierOutput, DecoderOutput
    model = StegaNetPipeline()
    payload = StegaPayload(348817, 54119, 2917)
    field = torch.roll(model.encoder.scalar_field(model.encode_payload(payload)), (197, 83), (-2, -1))
    scores = torch.zeros_like(field)
    for rank, (y, x) in enumerate(((10, 20), (40, 50), (70, 80), (100, 110), (197, 83))):
        scores[..., y, x] = 30-rank
    wrong = torch.from_numpy(np.random.default_rng(47811).integers(0, 2, (1, 128))).float()*10-5
    geometry = RectifierOutput(torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 2),
                               torch.eye(3)[None], torch.tensor([[5.]]), torch.ones_like(field))
    output = DecoderOutput(wrong, wrong.abs().sigmoid(), field, field, torch.tensor([[20., 10.]]),
                           torch.tensor([[12.]]), torch.ones_like(field), scores)
    result = model.result_from_tensors(geometry, output, 0)
    assert result.decoded_payload == payload and result.phase_candidate_rank == 4
    geometry.presence_logit.fill_(-20)
    assert model.result_from_tensors(geometry, output, 0).decoded_payload is None


@pytest.mark.parametrize("blue_value", [0., 1.])
def test_saturated_blue_recovers_wave_from_surviving_red_green(blue_value):
    torch.manual_seed(81831)
    model = StegaNetPipeline().eval()
    bits = torch.randint(0, 2, (1, 128)).float()
    with torch.no_grad():
        image = .5 + model.encoder(bits)
        image[:, 2] = blue_value  # Blue has no signal; other channels remain intact.
        output = model.decoder(image)
    assert torch.equal(output.bit_logits > 0, bits.bool())
    assert (output.aligned_reliability > .01).float().mean() > .95
