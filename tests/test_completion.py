"""Bounded soft decoding, pilot-only embedding and energy-ratio regressions."""

import numpy as np
import pytest
import torch

from core_crypto_ecc.payload import (StegaPayload, decode_bits_to_payload,
                                    decode_soft_bits_to_payload, encode_payload_to_bits)
from steganet_ml.model import StegaNetPipeline
from steganet_ml.optical_basis import neural_optical_basis, NEURAL_SYNC_FREQUENCIES


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


def test_chase_recovers_ten_scattered_weak_bits_without_altering_observations():
    payload = StegaPayload(4829, 37637, 31415)
    bits = encode_payload_to_bits(payload)
    observed = bits.copy()
    errors = np.arange(10)*8
    observed[errors] ^= 1
    before = observed.copy()
    weights = np.full(128, 5.)
    weights[errors] = .01
    logits = (observed.astype(float)*2-1)*weights
    assert decode_bits_to_payload(observed, weights, erasure_counts=(0, 2, 4, 6, 8)) is None
    result = decode_soft_bits_to_payload(observed, bit_logits=logits)
    assert result.payload == payload and result.hamming_distance == 10
    np.testing.assert_array_equal(result.corrected_bits, bits)
    np.testing.assert_array_equal(observed, before)
    assert result.soft_score == pytest.approx(((bits.astype(float)*2-1)*logits).sum())
    assert result.trials <= 469


def test_distance_gate_uses_original_bits_even_after_chase_flips():
    payload = StegaPayload(11817, 5721, 34891)
    observed = encode_payload_to_bits(payload)
    observed[17] ^= 1
    logits = (observed.astype(float)*2-1)*4
    logits[17] *= .001
    assert decode_soft_bits_to_payload(observed, bit_logits=logits, max_hamming_distance=0) is None
    result = decode_soft_bits_to_payload(observed, bit_logits=logits, max_hamming_distance=1)
    assert result.payload == payload and result.hamming_distance == 1


@pytest.mark.parametrize("kwargs", [{"chase_bits": 9}, {"max_chase_flips": 4},
                                    {"max_hamming_distance": -1}, {"max_hamming_distance": True}])
def test_soft_search_limits_are_bounded(kwargs):
    with pytest.raises(ValueError):
        decode_soft_bits_to_payload(np.zeros(128, dtype=np.uint8), **kwargs)


def test_noiseless_soft_word_has_globally_optimal_fast_path():
    payload = StegaPayload(988, 44913, 5511)
    bits = encode_payload_to_bits(payload)
    result = decode_soft_bits_to_payload(bits, bit_logits=bits.astype(float)*8-4)
    assert result.payload == payload and result.trials == 1 and result.hamming_distance == 0


def test_full_strength_active_composition_and_optional_pedestal_are_distinct():
    torch.manual_seed(51119)
    model = StegaNetPipeline()
    with torch.no_grad():
        tile = model.encoder(torch.randint(0, 2, (1, 128)).float())
        host = torch.ones(1, 3, 256, 256)
        marked = model.apply_to_screen(host, tile)
        pedestal = model.apply_to_screen(host, tile, use_pedestal=True)
    assert torch.equal(marked, (host+tile).clamp(0, 1))
    assert not torch.equal(marked, pedestal)
    assert -10*(marked-host).square().mean().log10() >= 40.05


def test_pilot_has_48_pairs_and_noise_bins_are_unoccupied():
    basis = neural_optical_basis()
    pilot = np.abs(np.fft.fft2(basis.pilot)) > 1
    data = np.abs(np.fft.fft2(basis.carriers)).max(0) > 1
    assert pilot.sum() == 96 and data.sum() == 512
    assert basis.noise_mask.sum() >= 64
    assert not np.any(basis.noise_mask & (pilot | data))
    assert not np.any(data & pilot)


def test_emission_omits_sync_and_reference_noise_frequencies():
    torch.manual_seed(9117)
    model = StegaNetPipeline()
    with torch.no_grad():
        tile = model.encoder(torch.randint(0, 2, (2, 128)).float())
    spectrum = torch.fft.fft2(tile[:, 2])
    noise = torch.from_numpy(neural_optical_basis().noise_mask.copy())
    assert spectrum[:, noise].abs().max() < 1e-5
    for kx, ky in NEURAL_SYNC_FREQUENCIES:
        assert spectrum[:, ky % 256, kx % 256].abs().max() < 1e-5
        assert model.decoder.pilot_spectrum[ky % 256, kx % 256].abs() < 1e-5


def test_per_mode_energy_ratio_has_finite_noise_baseline_and_detects_carriers():
    torch.manual_seed(88118)
    decoder = StegaNetPipeline().decoder
    noise = torch.randn(32, 1, 256, 256)
    ratio = decoder.in_band_energy_ratio(noise)
    assert torch.isfinite(ratio).all() and .8 < ratio.mean() < 1.25
    signal = decoder.carriers[0][None, None]
    assert decoder.in_band_energy_ratio(signal).item() > 1000
    assert decoder.in_band_energy_ratio(torch.zeros_like(signal)).item() == 0


def test_in_band_gate_can_reject_an_otherwise_valid_crc_word():
    from steganet_ml.model import RectifierOutput, DecoderOutput
    payload = StegaPayload(731, 2911, 24117)
    bits = torch.from_numpy(encode_payload_to_bits(payload)).float()[None]
    logits = bits*8-4
    field = torch.zeros(1, 1, 256, 256)
    geometry = RectifierOutput(torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 2),
                               torch.eye(3)[None], torch.tensor([[5.]]), torch.ones_like(field))
    decoded = DecoderOutput(logits, logits.abs().sigmoid(), field, field,
                             torch.zeros(1, 2), torch.tensor([[12.]]), in_band_ratio=torch.tensor([[1.]]))
    model = StegaNetPipeline(in_band_threshold=2.)
    assert model.result_from_tensors(geometry, decoded, 0).decoded_payload is None
    decoded.in_band_ratio.fill_(3.)
    assert model.result_from_tensors(geometry, decoded, 0).decoded_payload == payload
