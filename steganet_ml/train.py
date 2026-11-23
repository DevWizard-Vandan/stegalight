"""Reproducible Phase 3 curriculum training and honest held-out evaluation.

Training, checkpoint selection, calibration and final benchmarks use disjoint
payload/UI/channel seeds. Ground truth geometry is used only for supervised
losses and explicitly labelled teacher/oracle diagnostics, never inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from core_crypto_ecc.payload import StegaPayload, encode_payload_to_bits
from .backgrounds import generate_ui_batch
from .model import StegaNetPipeline, RectifierOutput, DecoderOutput, canonical_corners
from .noise_layer import DifferentiableS2CChannel, homography_from_corners, warp_perspective
from .geometry import intrinsic_corner_offsets, factor_intrinsic_homography
from .refinement import rectify_with_flow

ROOT = Path(__file__).resolve().parents[1]


def payload_batch(rng: np.random.Generator, count: int, device: torch.device) -> tuple[list[StegaPayload], Tensor]:
    payloads = [StegaPayload(int(rng.integers(1 << 24)), int(rng.integers(1 << 16)), int(rng.integers(1 << 16)))
                for _ in range(count)]
    return payloads, torch.from_numpy(np.stack([encode_payload_to_bits(payload) for payload in payloads])).float().to(device)


def roll_batch(tile: Tensor, phases: list[tuple[int, int]]) -> Tensor:
    return torch.stack([torch.roll(sample, (dy, dx), dims=(-2, -1)) for sample, (dx, dy) in zip(tile, phases)])


def canonical_visibility(valid_mask: Tensor, homography: Tensor) -> Tensor:
    """Back-project validity, also excluding source pixels outside the crop.

    Border replication of an all-valid capture mask is not evidence that the
    hidden source pixels are visible. The inverse sampling mask is essential.
    """
    projected, source_visible = warp_perspective(valid_mask.float(), torch.linalg.inv(homography))
    return projected.clamp(0, 1) * source_visible


def present_geometry_loss(predicted: Tensor, target: Tensor, present: Tensor) -> Tensor:
    """Supervise identifiable geometry only; absent pilots receive no target."""
    error = F.smooth_l1_loss(predicted, target, beta=.01, reduction="none").flatten(1).mean(1)
    return (error * present).sum() / present.sum().clamp_min(1)


@torch.no_grad()
def geometric_field_target(model: StegaNetPipeline, channel: DifferentiableS2CChannel,
                           scalar_tile: Tensor, phases: list[tuple[int, int]],
                           capture_h: Tensor, geometry: RectifierOutput, decoded: DecoderOutput) -> Tensor:
    """Clean signal in the SAME sampling coordinates as the denoiser output.

    Wrong acquired phase or imperfect geometry must not teach a denoiser to
    erase a correctly observed signal. Only noise/photometry is removed from
    this target. Geometry/phase correction has its own supervised objective.
    This function is training-only and never called by deployment/evaluation.
    """
    source = roll_batch(scalar_tile.detach(), phases).repeat(1, 1, 2, 2)
    captured, _ = channel._warp_canvas(source, capture_h.detach())
    rectified, _ = rectify_with_flow(captured, geometry.homography_matrix.detach(), geometry.local_flow.detach())
    identity = torch.eye(3, device=source.device, dtype=source.dtype)[None].expand(source.shape[0], -1, -1)
    local, _ = rectify_with_flow(rectified, identity, decoded.local_phase_flow.detach())
    return model.decoder.shift(local, decoded.phase_lag.detach())


@torch.no_grad()
def validate(model: StegaNetPipeline, device: torch.device, count: int = 8) -> dict:
    model.eval()
    rng = np.random.default_rng(710021)
    generator = torch.Generator(device=device).manual_seed(710022)
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    rows = []
    for severity in (0, 0.25, 0.5, 0.75, 1):
        payloads, bits = payload_batch(rng, count, device)
        background = generate_ui_batch(count, 512, 512, device=device, generator=generator)
        tile = model.encoder(bits)
        model.decoder.watermark_direction = model.encoder.color_direction().detach().clone()
        phases = [tuple(map(int, phase)) for phase in rng.integers(0, 256, (count, 2))]
        marked = model.apply_to_screen(background, roll_batch(tile, phases))
        capture = channel(marked, severity, generator=generator)
        geometry, decoded = model(capture.captured_image)
        results = [model.result_from_tensors(geometry, decoded, i) for i in range(count)]
        ber = float(np.mean(np.stack([result.hard_bits for result in results]) != bits.cpu().numpy()))
        exact = sum(result.decoded_payload == payloads[i] for i, result in enumerate(results)) / count
        _, target_offsets, _ = intrinsic_corner_offsets(capture.homography_matrix)
        corner_rmse = float(((255 * geometry.predicted_corner_offsets - target_offsets * 255) ** 2).mean().sqrt())
        # Separate development oracle diagnostic: supplied only to this
        # diagnostic arm, never the actual inference model above.
        intrinsic_h, offsets, _ = intrinsic_corner_offsets(capture.homography_matrix)
        oracle_image, oracle_visible = warp_perspective(capture.captured_image, torch.linalg.inv(intrinsic_h))
        oracle = model.decoder(oracle_image, oracle_visible)
        oracle_geometry = RectifierOutput(oracle_image, offsets, intrinsic_h, geometry.presence_logit, oracle_visible)
        oracle_results = [model.result_from_tensors(oracle_geometry, oracle, i, apply_gate=False) for i in range(count)]
        oracle_ber = float(np.mean(np.stack([r.hard_bits for r in oracle_results]) != bits.cpu().numpy()))
        oracle_exact = sum(r.decoded_payload == p for r, p in zip(oracle_results, payloads))/count
        rows.append(dict(severity=severity, raw_ber=ber, exact_recovery=exact, corner_rmse_px=corner_rmse,
                         oracle_raw_ber=oracle_ber, oracle_exact_recovery=oracle_exact))
    return {"rows": rows, "mean_ber": float(np.mean([r["raw_ber"] for r in rows])),
            "mean_recovery": float(np.mean([r["exact_recovery"] for r in rows])),
            "mean_oracle_ber": float(np.mean([r["oracle_raw_ber"] for r in rows])),
            "mean_oracle_recovery": float(np.mean([r["oracle_exact_recovery"] for r in rows])),
            "minimum_recovery": min(min(r["exact_recovery"], r["oracle_exact_recovery"]) for r in rows),
            "mean_corner_rmse_px": float(np.mean([r["corner_rmse_px"] for r in rows]))}


def validation_score(validation: dict) -> float:
    """Score BOTH requested signal/geometry goals on development data only."""
    return (validation["minimum_recovery"] + .25*(validation["mean_recovery"]+validation["mean_oracle_recovery"])
            - .15*(validation["mean_ber"]+validation["mean_oracle_ber"])
            - .001*validation["mean_corner_rmse_px"])



def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.steps < 1 or args.batch_size < 4:
        raise ValueError("steps must be positive and batch size at least 4")
    if device.type == "cuda":
        from .performance import prefer_compute_performance
        prefer_compute_performance()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    model = (StegaNetPipeline.load_checkpoint(args.resume, device) if args.resume else StegaNetPipeline().to(device))
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    luminance_parameter = model.encoder.luminance_logit
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p is not luminance_parameter], "lr": args.lr},
        {"params": [luminance_parameter], "lr": args.lr * 10}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * 0.04)
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    checkpoint = output / "steganet_phase3.pt"
    history: list[dict] = []
    best_score = -float("inf")
    start = time.perf_counter()
    initial = validate(model, device)
    # A warm start is a genuine candidate, not an automatic casualty of the
    # first validation tick when a short fine-tune initially gets worse.
    best_score = validation_score(initial)
    model.save_checkpoint(checkpoint, metadata=dict(step=0, config=vars(args), validation=initial,
                                                  elapsed_seconds=time.perf_counter() - start))
    print(json.dumps({"event": "initial_validation", **initial}), flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        fraction = (step - 1) / max(1, args.steps - 1)
        ceiling = 1.0 if args.consolidate else 0.15 + 0.85 * fraction
        # Replay prevents the low-severity/clean decoder from being forgotten
        # as the curriculum becomes harder; the other half uses the ceiling.
        severity = 0.0 if step % 4 == 0 else (float(rng.uniform(0.15, ceiling)) if step % 4 == 1 else ceiling)
        # Decoder warmup uses supervised rectification, then transitions to
        # predicted geometry. All reported validation always uses predictions.
        teacher_fraction = max(0.0, 1 - fraction / 0.75)
        payloads, bits = payload_batch(rng, args.batch_size, device)
        background = generate_ui_batch(args.batch_size, 512, 512, device=device, generator=generator)
        tile = model.encoder(bits)
        model.decoder.watermark_direction = model.encoder.color_direction().detach().clone()
        phases = [tuple(map(int, phase)) for phase in rng.integers(0, 256, (args.batch_size, 2))]
        rolled = roll_batch(tile, phases)
        present = ((torch.arange(args.batch_size, device=device) + step) % 4 != 0).float()
        marked = model.apply_to_screen(background, rolled * present[:, None, None, None])
        # Full encoder strength before the physical [0,1] clamp. Clipping is
        # channel distortion, not a host-dependent reduction of tile strength.
        target_tile = tile * present[:, None, None, None]
        model.rectifier.watermark_direction = model.decoder.watermark_direction.detach().clone()
        capture = channel(marked, severity, generator=generator)
        geometry = model.rectifier(capture.captured_image)
        intrinsic_h, target_offsets, source_translation = intrinsic_corner_offsets(capture.homography_matrix)
        teacher_mask = (torch.arange(args.batch_size, device=device) % 2 == 0).float().view(-1, 1, 1)
        assistance = teacher_mask + (1 - teacher_mask) * teacher_fraction
        # Supervised STN updates come from geometry/presence losses; noisy bit
        # alignment gradients otherwise overwhelmed corner supervision in run 1.
        # With blind refinement removed, teacher samples use exact geometry.
        # Perturbing teacher corners would mislabel their bit/phase supervision.
        perturbed_target = target_offsets
        training_offsets = assistance * perturbed_target + (1 - assistance) * geometry.coarse_corner_offsets.detach()
        source = canonical_corners(marked)
        training_h = homography_from_corners(source, source + training_offsets * 255)
        training_h, _ = factor_intrinsic_homography(training_h)
        training_geometry = model.rectifier.refine(capture.captured_image, training_h, geometry.hidden)
        training_h = training_geometry.homography_matrix
        rectified = training_geometry.rectified_image
        source_valid = canonical_visibility(capture.valid_mask, training_h)
        identity = torch.eye(3, device=device)[None].expand(args.batch_size, -1, -1)
        observed, _ = rectify_with_flow(source_valid, identity, training_geometry.local_flow)
        observed = observed * training_geometry.valid_mask
        phase_truth = tile.new_tensor(phases) - source_translation - 128
        decoded = model.decoder(rectified, observed, teacher_phase=phase_truth, teacher_mask=teacher_mask)
        # Back-project the genuine geometric visibility mask; align it using
        # the same estimated cyclic phase as the decoder's field.
        canonical_valid = canonical_visibility(capture.valid_mask, intrinsic_h)
        aligned_valid = model.decoder.shift(canonical_valid, decoded.phase_lag).detach().clamp(0, 1)
        if args.geometry_aware_target:
            target_field = geometric_field_target(model, channel, model.encoder.scalar_field(target_tile), phases,
                                                   capture.homography_matrix, training_geometry, decoded)
            target_field = target_field * present[:, None, None, None]
            denoise_mask = (decoded.aligned_reliability.detach() > .01).float()
        else:
            target_field = model.encoder.scalar_field(target_tile).detach() * present[:, None, None, None]
            denoise_mask = aligned_valid * (decoded.aligned_reliability.detach() > 0).float()
        loss_denoise = ((decoded.aligned_field - target_field).square() * denoise_mask).sum() / denoise_mask.sum().clamp_min(1)
        dot = (decoded.aligned_field * target_field * denoise_mask).sum((1, 2, 3))
        norm = ((decoded.aligned_field.square() * denoise_mask).sum((1, 2, 3)) *
                (target_field.square() * denoise_mask).sum((1, 2, 3))).clamp_min(1e-8).sqrt()
        loss_cosine = ((1 - dot / norm) * present).sum() / present.sum()
        bit_samples = present
        if args.geometry_aware_target:
            phase_error = ((decoded.phase_lag.detach() - phase_truth + 128) % 256 - 128).abs().amax(-1)
            geometry_error = ((training_geometry.predicted_corner_offsets.detach() - target_offsets) * 255).square().mean((1, 2)).sqrt()
            trusted = teacher_mask.flatten().bool() | ((phase_error < 1) & (geometry_error < 4))
            bit_samples = present * trusted.float()
        loss_bits = (F.binary_cross_entropy_with_logits(decoded.bit_logits, bits, reduction="none").mean(1) * bit_samples).sum() / bit_samples.sum().clamp_min(1)
        if decoded.reliability_logits is not None:
            bit_correct = ((decoded.bit_logits.detach() > 0) == bits.bool()).float()
            loss_reliability = (F.binary_cross_entropy_with_logits(decoded.reliability_logits, bit_correct, reduction="none").mean(1) * bit_samples).sum() / bit_samples.sum().clamp_min(1)
        else:
            loss_reliability = loss_bits.new_zeros(())
        geometry_samples = present if args.mask_negative_geometry else torch.ones_like(present)
        loss_geom_coarse = present_geometry_loss(geometry.coarse_corner_offsets, target_offsets, geometry_samples)
        loss_geom = 2 * loss_geom_coarse
        loss_flow = loss_geom.new_zeros(())
        loss_local_flow = loss_geom.new_zeros(())
        loss_presence = F.binary_cross_entropy_with_logits(geometry.presence_logit[:, 0], present)
        log_probability = (decoded.alignment_scores / .5).flatten(1).log_softmax(-1).reshape(-1, 1, 256, 256)
        padded = F.pad(log_probability, (1, 1, 1, 1), mode="circular")
        query = (((phase_truth % 256) + 1.5) * (2 / 258) - 1).reshape(-1, 1, 1, 2)
        true_log_probability = F.grid_sample(padded, query, align_corners=False).flatten()
        phase_supervised = teacher_mask.flatten() * present
        loss_phase = -(true_log_probability * phase_supervised).sum() / phase_supervised.sum().clamp_min(1)
        mse = (marked-background).square().mean((1, 2, 3))
        loss_invisible = (F.relu(mse - 1e-4) / 1e-4).mean() + 100 * tile.mean((-2, -1)).square().mean()
        loss = (loss_bits + 12 * loss_geom + loss_denoise + .3 * loss_cosine + 12 * loss_flow + 12 * loss_local_flow +
                .5 * loss_presence + 5 * loss_invisible + .05 * loss_phase + 0.2 * loss_reliability)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            raw_ber = float((((decoded.bit_logits > 0) != bits.bool()).float().mean(1) * present).sum() / present.sum())
            corner_rmse = float(((255 * geometry.predicted_corner_offsets.detach() - target_offsets * 255).square().mean()).sqrt())
            row = dict(step=step, severity=severity, teacher_fraction=teacher_fraction, loss=float(loss.detach()),
                       loss_bits=float(loss_bits.detach()), loss_geom=float(loss_geom.detach()), loss_denoise=float(loss_denoise.detach()),
                       loss_presence=float(loss_presence.detach()), loss_phase=float(loss_phase.detach()), grad_norm=float(grad_norm),
                       loss_cosine=float(loss_cosine.detach()), loss_flow=float(loss_flow.detach()),
                       loss_local_flow=float(loss_local_flow.detach()),
                       active_pixel_fraction=float((decoded.aligned_reliability.detach() > 0).float().mean()),
                       mean_pixel_reliability=float(decoded.aligned_reliability.detach().mean()),
                       bit_supervision_fraction=float(bit_samples.detach().sum() / present.sum()),
                       train_raw_ber=raw_ber, corner_rmse_px=corner_rmse,
                       clean_psnr_db=float((-10 * mse.detach()[present.bool()].clamp_min(1e-12).log10()).mean()),
                       elapsed_seconds=time.perf_counter() - start)
            print(json.dumps(row), flush=True)
            history.append(row)
        if step % args.validate_every == 0 or step == args.steps:
            validation = validate(model, device)
            score = validation_score(validation)
            metadata = dict(step=step, config=vars(args), validation=validation, elapsed_seconds=time.perf_counter() - start)
            if score > best_score:
                best_score = score
                model.save_checkpoint(checkpoint, metadata=metadata)
            model.save_checkpoint(output / "steganet_phase3_last.pt", metadata=metadata)
            history.append(dict(step=step, validation=validation, elapsed_seconds=time.perf_counter() - start))
            print(json.dumps({"event": "validation", "step": step, "best_score": best_score, **validation}), flush=True)
            (output / "phase3_training_history.json").write_text(json.dumps({
                "config": vars(args), "initial_validation": initial, "history": history,
                "training_seconds": time.perf_counter() - start,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None,
                "reproducibility": "Seeded draws; CUDA grid_sample backward is nondeterministic."}, indent=2), encoding="utf-8")
    print(f"Best checkpoint saved: {checkpoint}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--seed", type=int, default=3112041)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--resume", default=None, help="Warm-start weights; optimizer/schedule restart explicitly")
    parser.add_argument("--consolidate", action="store_true", help="Replay the entire severity range from the first step")
    parser.add_argument("--geometry-aware-target", action=argparse.BooleanOptionalAction, default=True,
                        help="Track clean signal through training sampling geometry; supervise bits on teacher/reliably acquired samples")
    parser.add_argument("--mask-negative-geometry", action=argparse.BooleanOptionalAction, default=True,
                        help="Exclude unmarked samples from pilot geometry supervision")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
