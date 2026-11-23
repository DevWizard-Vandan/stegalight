"""Capture-only fusion and its analytically rectified diagnostic."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from core_crypto_ecc.payload import StegaPayload, decode_soft_bits_to_payload, encode_payload_to_bits
from steganet_ml.backgrounds import generate_ui_batch
from steganet_ml.capture_geometry import unwarp_capture_tiles
from steganet_ml.geometry import transform_points
import steganet_ml.model as model_module
from steganet_ml.model import StegaNetPipeline, _window_geometry
from steganet_ml.noise_layer import STAGES, DifferentiableS2CChannel


@pytest.fixture(scope="module")
def frozen_pipeline():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    yield StegaNetPipeline.load_checkpoint(root / "artifacts/steganet_phase3.pt", device)
    torch.set_num_threads(old_threads)


@pytest.mark.parametrize("shape", ((3, 255, 512), (1, 512, 512), (0, 3, 512, 512), (512, 512), (1, 1, 3, 512, 512)))
def test_invalid_capture_shape(frozen_pipeline, shape):
    with pytest.raises(ValueError, match="capture must have shape"):
        frozen_pipeline.decode_multitile_capture(torch.zeros(shape))


def test_integer_capture_rejected(frozen_pipeline):
    with pytest.raises(TypeError, match="floating point"):
        frozen_pipeline.decode_multitile_capture(torch.zeros((3, 512, 512), dtype=torch.uint8))


@pytest.mark.parametrize("height,width", ((512, 512), (640, 480), (960, 540)))
def test_capture_only_recovers_mark_on_arbitrary_crops(frozen_pipeline, height, width):
    pipeline = frozen_pipeline
    device = pipeline.encoder.carriers.device
    assert tuple(inspect.signature(pipeline.decode_multitile_capture).parameters) == ("captured_image",)
    host = generate_ui_batch(1, height + 38, width + 24, theme="dark", device=device,
                             generator=torch.Generator(device=device).manual_seed(712))
    payload = StegaPayload(83709, 36411, 15743)
    marked = pipeline.apply_to_screen(host, pipeline.encode_payload(payload))
    capture = marked[0, :, 19:height+19, 12:width+12]
    result = pipeline.decode_multitile_capture(capture)
    assert result.decoded_payload == payload
    assert result.hard_bits.shape == result.bit_confidences.shape == (128,)
    assert result.ecc_hamming_distance <= 20


@pytest.mark.parametrize("blinded", (1, 2))
def test_fusion_recovers_with_white_glare(frozen_pipeline, blinded, monkeypatch):
    pipeline = frozen_pipeline
    device = pipeline.encoder.carriers.device
    host = generate_ui_batch(1, 512, 512, theme="dark", device=device,
                             generator=torch.Generator(device=device).manual_seed(119))
    payload = StegaPayload(237091, 61, 17143)
    capture = pipeline.apply_to_screen(host, pipeline.encode_payload(payload))
    capture[..., :256, :256] = 1
    if blinded == 2:
        capture[..., 256:, 256:] = 1
    trials = []

    def observe_fused_decode(bits, confidences, **kwargs):
        assert bits.shape == confidences.shape == (128,)
        assert kwargs["max_hamming_distance"] == 20
        trials.append(bits)
        return decode_soft_bits_to_payload(bits, confidences, **kwargs)

    monkeypatch.setattr(model_module, "decode_soft_bits_to_payload", observe_fused_decode)
    result, = pipeline.decode_multitile_capture(capture)
    assert result.decoded_payload == payload
    assert len(trials) == 1


def test_unmarked_and_saturated_captures_are_rejected(frozen_pipeline):
    device = frozen_pipeline.encoder.carriers.device
    host = generate_ui_batch(1, 512, 512, device=device, generator=torch.Generator(device=device).manual_seed(930))
    results = frozen_pipeline.decode_multitile_capture(torch.cat((host, torch.ones_like(host))))
    assert all(result.decoded_payload is None for result in results)
    assert results[1].ecc_trials == 0


def test_oracle_window_geometry_is_exact():
    h = torch.tensor([[[.96, .24, 33.], [-.21, 1.15, 19.], [.00024, -.00011, 1.]]], dtype=torch.float64)
    origins = torch.tensor([[0., 0.], [128., 256.], [256., 128.]], dtype=torch.float64)
    local, translation = _window_geometry(h, origins)
    corners = h.new_tensor([[0, 0], [255, 255], [127.5, 127.5]])
    expected = transform_points(h, corners + translation[0, :, None]) - origins[:, None]
    torch.testing.assert_close(transform_points(local[0], corners), expected)


def test_zoomed_out_global_unwarp_keeps_every_visible_period():
    y, x = torch.meshgrid(torch.arange(512), torch.arange(512), indexing="ij")
    capture = ((2 * y + 4 * x) % 256 / 255).expand(1, 3, -1, -1)
    homography = torch.diag(torch.tensor([.5, .5, 1.]))[None]
    tiles, masks = unwarp_capture_tiles(capture, homography)
    assert tiles.shape == (16, 3, 256, 256)
    assert int(masks.sum()) == 1023 ** 2
    assert masks[0].all()
    assert not masks[-1, 0, -1].any()
    torch.testing.assert_close(tiles[:, 0, :254:2, :254:2], tiles[:1, 0, :254:2, :254:2].expand(16, -1, -1))


def test_camera_window_uses_the_full_channel():
    channel = DifferentiableS2CChannel(capture_size=512)
    assert channel.stages == STAGES
    luma, chroma = channel.jpeg.quantization_tables(1.)
    torch.testing.assert_close(luma, channel.jpeg.luma_table)
    torch.testing.assert_close(chroma, channel.jpeg.chroma_table)
    screen = torch.full((1, 3, 1024, 1024), .5)
    capture = channel(screen, 1., generator=torch.Generator().manual_seed(17))
    assert capture.captured_image.shape == (1, 3, 512, 512)
    assert not torch.allclose(capture.captured_image, screen[..., :512, :512])


def test_fused_search_corrects_scattered_weak_bits_within_distance_cap():
    payload = StegaPayload(712479, 4316, 39241)
    bits = encode_payload_to_bits(payload)
    observed = bits.copy()
    flipped = np.arange(13) * 8 + 2
    observed[flipped] ^= 1
    reliability = np.ones(128)
    reliability[flipped] = .03
    logits = (2 * observed.astype(float) - 1) * reliability
    decision = decode_soft_bits_to_payload(observed, bit_logits=logits, information_set_search=True)
    assert decision.payload == payload
    assert decision.hamming_distance == 13
    assert decode_soft_bits_to_payload(observed, bit_logits=logits, information_set_search=True,
                                       max_hamming_distance=12) is None


def test_distant_fused_repairs_require_weak_bit_disagreements():
    word = encode_payload_to_bits(StegaPayload(712479, 4316, 39241))
    received = 2 * word.astype(float) - 1
    received[:18] *= -1
    assert not StegaNetPipeline._has_fused_soft_support(received, word)
    received[:18] *= .2
    assert StegaNetPipeline._has_fused_soft_support(received, word)
