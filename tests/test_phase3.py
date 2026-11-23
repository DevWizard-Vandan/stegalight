"""Phase 3 unit checks plus retained, strict held-out accuracy acceptance tests.

Train and run steganet_ml.evaluate first. Acceptance failures are intentional
signals of unmet performance, not xfails/skips or tests of expected failure.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from core_crypto_ecc.payload import StegaPayload, machine_name_to_id
from steganet_ml.backgrounds import generate_ui_batch
from steganet_ml.evaluate import FRESH_HOLDOUT_SEED, HELD_OUT_SEED, SEVERITIES, implementation_sha256
from steganet_ml.model import DEFAULT_DELTA, StegaDecoder, StegaNetPipeline
from steganet_ml.noise_layer import DifferentiableS2CChannel
from steganet_ml.train import canonical_visibility

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=DEVICES)
def device(request) -> torch.device:
    return torch.device(request.param)


def test_model_forward_backward_and_shapes(device: torch.device) -> None:
    torch.manual_seed(3301)
    model = StegaNetPipeline().to(device)
    bits = torch.randint(0, 2, (2, 128), device=device).float()
    tile = model.encoder(bits)
    background = generate_ui_batch(2, device=device)
    marked = model.apply_to_screen(background, tile)
    capture = DifferentiableS2CChannel().to(device)(marked, .5)
    geometry, decoded = model(capture.captured_image)
    assert tile.shape == (2, 3, 256, 256)
    assert geometry.rectified_image.shape == tile.shape
    assert geometry.presence_logit.shape == (2, 1)
    assert geometry.predicted_corner_offsets.shape == (2, 4, 2)
    assert geometry.homography_matrix.shape == (2, 3, 3)
    assert decoded.bit_logits.shape == decoded.bit_confidences.shape == (2, 128)
    assert decoded.aligned_field.shape == decoded.denoised_field.shape == (2, 1, 256, 256)
    assert torch.all((decoded.bit_confidences >= .5) & (decoded.bit_confidences <= 1))
    loss = (F.binary_cross_entropy_with_logits(decoded.bit_logits, bits) +
            geometry.predicted_corner_offsets.square().mean() + geometry.presence_logit.square().mean())
    loss.backward()
    for component in (model.encoder, model.rectifier, model.decoder):
        gradients = [p.grad for p in component.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0
    assert model.encoder.refiner[-1].weight.grad is not None
    assert model.decoder.denoiser.output.weight.grad is not None


def test_encoder_band_zero_mean_and_psnr(device: torch.device) -> None:
    model = StegaNetPipeline().to(device)
    bits = torch.randint(0, 2, (4, 128), device=device).float()
    tile = model.encoder(bits)
    assert tile.abs().max() <= DEFAULT_DELTA + 1e-7
    assert tile.mean((-2, -1)).abs().max() < 1e-7
    assert (-10 * tile.square().mean((1, 2, 3)).log10()).min() >= 40
    energy = torch.fft.fft2(tile[:, 2]).abs().square()
    mask = model.encoder.band_mask.bool()
    assert float((energy[:, ~mask].sum() / energy.sum()).detach()) < 1e-10
    signed = bits * 2 - 1
    torch.testing.assert_close(model.encoder(signed), tile)
    for theme in ("light", "dark"):
        screen = generate_ui_batch(4, 259, 517, theme=theme, device=device)
        marked = model.apply_to_screen(screen, tile)
        psnr = -10 * (marked - screen).square().mean((1, 2, 3)).log10()
        assert psnr.min() >= 40
        assert marked.min() >= 0 and marked.max() <= 1


def test_differentiable_cyclic_phase_alignment(device: torch.device) -> None:
    decoder = StegaDecoder().to(device)
    pilot = torch.fft.ifft2(decoder.pilot_spectrum).real
    field = torch.roll(pilot, shifts=(197, 83), dims=(-2, -1)).reshape(1, 1, 256, 256).requires_grad_()
    aligned, lag, score = decoder.align(field)
    torch.testing.assert_close(aligned[0, 0], pilot, atol=1e-4, rtol=1e-4)
    # A 48-pair pilot has only 96 occupied bins: its ideal sample-standard-
    # deviation Z peak is sqrt(96)*sqrt((65536-1)/65536), about 9.798.
    # Check the actual spectrum's analytic peak, independent of pilot count.
    power = decoder.pilot_spectrum.abs().square()
    expected_z = power.sum()/power.square().sum().sqrt()*((power.numel()-1)/power.numel())**.5
    torch.testing.assert_close(score.squeeze(), expected_z, atol=2e-4, rtol=2e-5)
    expected = lag.new_tensor([[83, -59]])
    torch.testing.assert_close(lag, expected, atol=.001, rtol=0)
    aligned.square().mean().backward()
    assert field.grad is not None and torch.isfinite(field.grad).all() and field.grad.abs().sum() > 0


def test_checkpoint_load_save_integrity(tmp_path: Path) -> None:
    torch.manual_seed(3302)
    model = StegaNetPipeline().eval()
    source = generate_ui_batch(1)
    with torch.no_grad():
        before_g, before_d = model(source)
    path = tmp_path / "checkpoint.pt"
    model.save_checkpoint(path, metadata={"test": True})
    loaded = StegaNetPipeline.load_checkpoint(path)
    with torch.no_grad():
        after_g, after_d = loaded(source)
    assert torch.equal(before_d.bit_logits, after_d.bit_logits)
    assert torch.equal(before_g.homography_matrix, after_g.homography_matrix)
    assert model.state_dict().keys() == loaded.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name


def test_crop_visibility_does_not_replicate_hidden_source_pixels(device: torch.device) -> None:
    # A 2x centered crop contains only the central quarter of the source, even
    # though every capture pixel came from valid source coordinates.
    captured_valid = torch.ones((1, 1, 256, 256), device=device, dtype=torch.bool)
    homography = torch.tensor([[[2., 0, -127.5], [0, 2., -127.5], [0, 0, 1.]]], device=device)
    source_valid = canonical_visibility(captured_valid, homography)
    assert torch.count_nonzero(source_valid[..., :32, :]) == 0
    assert torch.count_nonzero(source_valid[..., -32:, :]) == 0
    assert torch.all(source_valid[..., 96:160, 96:160] == 1)
    assert abs(float(source_valid.mean()) - .25) < .01


def test_inference_helper_shapes_and_validation() -> None:
    model = StegaNetPipeline().eval()
    payload = StegaPayload(4829, machine_name_to_id("BLR-FIN-09"), 31415)
    tile = model.encode_payload(payload)
    assert tile.shape == (1, 3, 256, 256) and not tile.requires_grad
    with pytest.raises(ValueError):
        model.encoder(torch.zeros(1, 127))
    with pytest.raises(ValueError):
        model.encoder(torch.zeros(1, 128), max_delta=6)
    with pytest.raises(ValueError):
        model.decode_capture(torch.zeros(2, 3, 256, 256))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 128, 128))
    with pytest.raises(ValueError):
        model.apply_to_screen(torch.zeros(3, 3, 256, 256), torch.zeros(2, 3, 256, 256))


@pytest.fixture(scope="module")
def trained_metrics() -> dict:
    metrics_path = ROOT / "artifacts" / "phase3_metrics.json"
    checkpoint = ROOT / "artifacts" / "steganet_phase3.pt"
    assert metrics_path.exists() and checkpoint.exists(), "Run Phase 3 training and held-out evaluation first"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert metrics["checkpoint_sha256"] == digest, "Benchmark does not match current checkpoint"
    assert metrics["implementation_sha256"] == implementation_sha256(), "Re-evaluate the current inference source"
    assert metrics["checkpoint_format"] == 5
    assert metrics["count_per_severity"] >= 40
    assert len(metrics["records"]) >= 200
    assert metrics["held_out_seed"] == HELD_OUT_SEED
    return metrics


@pytest.mark.parametrize("severity", SEVERITIES)
def test_trained_high_accuracy_unseen_payload_recovery(trained_metrics: dict, severity: float) -> None:
    row = next(row for row in trained_metrics["multitile"]["rows"] if row["severity"] == severity)
    assert row["trained_exact_recovery"] >= .90, (
        f"Unmet Phase 3 acceptance: severity={severity}, exact recovery="
        f"{row['trained_exact_recovery']:.1%}, raw BER={row['trained_raw_ber']:.1%}; target >=90%.")


def test_trained_clean_psnr(trained_metrics: dict) -> None:
    assert min(row["clean_psnr_min_db"] for row in trained_metrics["multitile"]["rows"]) >= 40.05


@pytest.mark.parametrize("severity", SEVERITIES)
def test_trained_oracle_accuracy_unseen_payload_recovery(trained_metrics: dict, severity: float) -> None:
    row = next(row for row in trained_metrics["multitile"]["rows"] if row["severity"] == severity)
    assert row["oracle_exact_recovery"] >= .90, (
        f"Unmet oracle signal target: severity={severity}, exact recovery="
        f"{row['oracle_exact_recovery']:.1%}; target >=90%.")


@pytest.mark.parametrize("severity", SEVERITIES)
def test_fresh_holdout_meets_same_accuracy_and_psnr_targets(trained_metrics: dict, severity: float) -> None:
    fresh = trained_metrics["multitile"]["fresh_holdout"]
    row = next(row for row in fresh["rows"] if row["severity"] == severity)
    assert row["trained_exact_recovery"] >= .90
    assert row["oracle_exact_recovery"] >= .90
    assert row["clean_psnr_min_db"] >= 40.05


@pytest.mark.parametrize("protocol", ("single", "multitile"))
def test_decode_rejection_on_both_cohorts(trained_metrics: dict, protocol: str) -> None:
    main = trained_metrics if protocol == "single" else trained_metrics["multitile"]
    for seed, cohort in ((HELD_OUT_SEED, main), (FRESH_HOLDOUT_SEED, main["fresh_holdout"])):
        assert cohort["held_out_seed"] == seed
        assert cohort["checkpoint_sha256"] == trained_metrics["checkpoint_sha256"]
        assert cohort["implementation_sha256"] == trained_metrics["implementation_sha256"]
        assert cohort["count_per_severity"] == 40
        assert cohort["unmarked_count"] == len(cohort["negative_records"]) == 50
        assert cohort["false_positive_decodes"] == 0
        assert all(not row["decoded"] for row in cohort["negative_records"])
        assert len(cohort["records"]) == 200
        for arm in ("trained", "oracle"):
            assert all(row[f"{arm}_decoded_payload"] is None or row[f"{arm}_exact"] for row in cohort["records"])


@pytest.mark.parametrize("severity,floor", tuple(zip(SEVERITIES, (.90, .90, .70, .45, .45))))
def test_single_tile_main_recovery_regression(trained_metrics: dict, severity: float, floor: float) -> None:
    row = next(row for row in trained_metrics["rows"] if row["severity"] == severity)
    assert min(row["trained_exact_recovery"], row["oracle_exact_recovery"]) >= floor
    assert row["clean_psnr_min_db"] >= 40.05


@pytest.mark.parametrize("severity,floor", tuple(zip(SEVERITIES, (.90, .825, .70, .45, .45))))
def test_single_tile_holdout_measured_recovery_regression(trained_metrics: dict, severity: float, floor: float) -> None:
    # The frozen single-tile holdout already measured 82.5% at severity .25.
    row = next(row for row in trained_metrics["fresh_holdout"]["rows"] if row["severity"] == severity)
    assert min(row["trained_exact_recovery"], row["oracle_exact_recovery"]) >= floor
    assert row["clean_psnr_min_db"] >= 40.05
