"""Independent development ablations, never used as acceptance measurements."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .backgrounds import generate_ui_batch
from .geometry import intrinsic_corner_offsets
from .model import StegaNetPipeline, RectifierOutput, DecoderOutput, high_pass, canonical_corners
from .noise_layer import DifferentiableS2CChannel, warp_perspective, homography_from_corners
from .train import payload_batch, roll_batch


@torch.no_grad()
def run(checkpoint: Path, device: torch.device, count: int = 8) -> dict:
    model = StegaNetPipeline.load_checkpoint(checkpoint, device)
    rng = np.random.default_rng(821314)
    generator = torch.Generator(device=device).manual_seed(821315)
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    rows = []
    for severity in (0, .25, .5, .75, 1):
        payloads, bits = payload_batch(rng, count, device)
        background = generate_ui_batch(count, 512, 512, device=device, generator=generator)
        tile = model.encoder(bits)
        phases = [tuple(map(int, xy)) for xy in rng.integers(0, 256, (count, 2))]
        capture = channel(model.apply_to_screen(background, roll_batch(tile, phases)), severity, generator=generator)
        geometry, full = model(capture.captured_image)
        intrinsic_h, offsets, _ = intrinsic_corner_offsets(capture.homography_matrix)
        oracle_image, oracle_visible = warp_perspective(capture.captured_image, torch.linalg.inv(intrinsic_h))
        oracle = model.decoder(oracle_image, oracle_visible)
        oracle_geometry = RectifierOutput(oracle_image, offsets, intrinsic_h, geometry.presence_logit, oracle_visible)
        corners = canonical_corners(capture.captured_image)
        coarse_h = homography_from_corners(corners, corners + geometry.coarse_corner_offsets * 255)
        coarse_image, coarse_visible = warp_perspective(capture.captured_image, torch.linalg.inv(coarse_h))
        coarse = model.decoder(coarse_image, coarse_visible)
        coarse_geometry = RectifierOutput(coarse_image, geometry.coarse_corner_offsets, coarse_h,
                                         geometry.presence_logit, coarse_visible)
        # Isolate contrast-based spatial rejection with the SAME trained field.
        # This is a readout ablation, not an emulation of the old checkpoint.
        residual = high_pass(oracle_image)
        luma = (residual * residual.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        contrast = F.avg_pool2d(F.pad(luma.square(), (4, 4, 4, 4), mode="replicate"), 9, 1)
        quiet = 1 / (1 + contrast / (5 / 255) ** 2) ** 3
        aligned_quiet = model.decoder.shift(quiet, oracle.phase_lag).clamp(0, 1)
        masked_weight = oracle.aligned_reliability * aligned_quiet
        mask_logits = model.decoder.carrier_readout(oracle.aligned_field * masked_weight, masked_weight)
        masked = DecoderOutput(mask_logits, mask_logits.abs().sigmoid(), oracle.denoised_field,
                               oracle.aligned_field, oracle.phase_lag, oracle.pilot_zscore)
        row = dict(severity=severity, count=count)
        for name, geom, decoded in (("predicted", geometry, full), ("coarse_only", coarse_geometry, coarse),
                                     ("oracle", oracle_geometry, oracle), ("oracle_quiet_readout", oracle_geometry, masked)):
            results = [model.result_from_tensors(geom, decoded, i, apply_gate=False) for i in range(count)]
            row[name + "_ber"] = float(np.mean(np.stack([r.hard_bits for r in results]) != bits.cpu().numpy()))
            row[name + "_exact"] = sum(r.decoded_payload == p for r, p in zip(results, payloads)) / count
        visible = model.decoder.shift(oracle_visible, oracle.phase_lag) > .5
        denominator = visible.float().sum().clamp_min(1)
        row["new_active_fraction_of_visible"] = float(((oracle.aligned_reliability > .01) & visible).sum() / denominator)
        row["quiet_active_fraction_of_visible"] = float(((aligned_quiet > .01) & visible).sum() / denominator)
        row["coarse_corner_rmse_px"] = float(((geometry.coarse_corner_offsets - offsets) * 255).square().mean().sqrt())
        row["final_corner_rmse_px"] = float(((geometry.predicted_corner_offsets - offsets) * 255).square().mean().sqrt())
        rows.append(row)
        print(json.dumps(row), flush=True)
    return dict(seed=821314, count_per_severity=count, diagnostic_only=True,
                checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), rows=rows,
                note="Gate-free diagnostics; oracle uses true geometry. Quiet ablation changes only readout weights on the same trained field; neither labels nor oracle outputs enter deployed inference.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/steganet_phase3.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3_ablations.json"))
    args = parser.parse_args()
    if args.device == "cuda":
        from .performance import prefer_compute_performance
        prefer_compute_performance()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    result = run(args.checkpoint, torch.device(args.device), args.count)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
