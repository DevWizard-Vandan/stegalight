"""Held-out Phase 3 benchmark, visual diagnostics and report generation.

Actual inference never receives ground truth. The separately labelled oracle
row only diagnoses channel information loss after perfect geometry correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from core_crypto_ecc.optical_dsss import decode_screen_capture, generate_watermark_tile
from core_crypto_ecc.payload import decode_soft_bits_to_payload
from .backgrounds import generate_ui_batch
from .model import StegaNetPipeline, RectifierOutput
from .noise_layer import DifferentiableS2CChannel, warp_perspective
from .train import ROOT, payload_batch, roll_batch
from .geometry import intrinsic_corner_offsets

SEVERITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
ACCEPTANCE_RECOVERY = 0.90
HELD_OUT_SEED = 811179  # Frozen before final-push checkpoint selection.
FRESH_HOLDOUT_SEED = 941319


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_sha256() -> str:
    digest = hashlib.sha256()
    for filename in ("model.py", "pilot_lock.py", "refinement.py", "optical_basis.py", "acquisition.py",
                     "geometry.py", "capture_geometry.py", "noise_layer.py", "backgrounds.py", "evaluate.py"):
        digest.update(filename.encode())
        digest.update((ROOT / "steganet_ml" / filename).read_bytes())
    digest.update((ROOT / "core_crypto_ecc" / "payload.py").read_bytes())
    return digest.hexdigest()


@torch.no_grad()
def benchmark(checkpoint: Path, device: torch.device, count: int = 40, batch_size: int = 8, *, seed: int = HELD_OUT_SEED) -> dict:
    model = StegaNetPipeline.load_checkpoint(checkpoint, device)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    rows, records = [], []
    start = time.perf_counter()
    for severity in SEVERITIES:
        neural_errors, baseline_errors, oracle_errors = 0, 0, 0
        neural_exact, baseline_exact, oracle_exact = 0, 0, 0
        corner_squared, clean_psnr, baseline_psnr, oracle_phase_errors = [], [], [], []
        coarse_squared, active_fractions = [], []
        for offset in range(0, count, batch_size):
            n = min(batch_size, count - offset)
            payloads, bits = payload_batch(rng, n, device)
            background = generate_ui_batch(n, 512, 512, device=device, generator=generator)
            tile = model.encoder(bits)
            phases = [tuple(map(int, phase)) for phase in rng.integers(0, 256, (n, 2))]
            rolled_tile = roll_batch(tile, phases)
            marked = model.apply_to_screen(background, rolled_tile)
            safe_host = background
            residual = rolled_tile.repeat(1, 1, 2, 2)
            raw_residual = rolled_tile.repeat(1, 1, 2, 2)
            scalar = tile[:, 2]
            coefficients = scalar.flatten(1)@model.encoder.carriers.flatten(1).T/65536
            quadratures = scalar.flatten(1)@model.encoder.quadratures.flatten(1).T/65536
            pilot_coefficient = (scalar*model.encoder.pilot).mean((-2,-1))
            total_power = scalar.square().mean((-2,-1)).clamp_min(1e-12)
            data_fraction = (coefficients.square()+quadratures.square()).sum(-1)/total_power
            pilot_fraction = pilot_coefficient.square()/total_power
            clipping_fraction = ((background+raw_residual < 0) | (background+raw_residual > 1)).float().mean((1,2,3))
            waveform_error = (marked-safe_host-residual).abs().flatten(1).amax(-1)
            embedded_scale = (residual.square().mean((1,2,3))/raw_residual.square().mean((1,2,3))).sqrt()
            baseline_tile = torch.from_numpy(np.stack([generate_watermark_tile(payload, 6) for payload in payloads])).permute(0, 3, 1, 2).to(device) / 255
            baseline_marked = (background + roll_batch(baseline_tile, phases).repeat(1, 1, 2, 2)).clamp(0, 1)
            # Identical scene and parameter/noise draws; each system uses its
            # own encoder. Phase 1 geometric acquisition is explicitly disabled.
            channel_seed = int(rng.integers(1 << 31))
            capture = channel(marked, severity, generator=torch.Generator(device=device).manual_seed(channel_seed))
            baseline_capture = channel(baseline_marked, severity, generator=torch.Generator(device=device).manual_seed(channel_seed))
            geometry, decoded = model(capture.captured_image)
            lock = model.rectifier.last_pilot_lock
            hard = (decoded.bit_logits > 0).cpu().numpy().astype(np.uint8)
            truth = bits.cpu().numpy().astype(np.uint8)
            intrinsic_h, intrinsic_offsets, source_translation = intrinsic_corner_offsets(capture.homography_matrix)
            corner_squared.extend(((255 * geometry.predicted_corner_offsets - intrinsic_offsets * 255).square().mean((1, 2))).cpu().tolist())
            coarse_squared.extend(((255 * geometry.coarse_corner_offsets - intrinsic_offsets * 255).square().mean((1, 2))).cpu().tolist())
            active_fractions.extend((decoded.aligned_reliability > .01).float().mean((1, 2, 3)).cpu().tolist())
            quality = -10 * (marked - background).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
            baseline_quality = -10 * (baseline_marked - background).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
            clean_psnr.extend(quality.cpu().tolist())
            baseline_psnr.extend(baseline_quality.cpu().tolist())
            # Diagnostic only: never used for model selection, predictions,
            # reported trained recovery, or high-accuracy acceptance tests.
            oracle_image, oracle_visible = warp_perspective(capture.captured_image, torch.linalg.inv(intrinsic_h))
            oracle = model.decoder(oracle_image, oracle_visible)
            oracle_geometry = RectifierOutput(oracle_image, intrinsic_offsets, intrinsic_h, geometry.presence_logit, oracle_visible)
            oracle_results = [model.result_from_tensors(oracle_geometry, oracle, i, apply_gate=False) for i in range(n)]
            oracle_hard = np.stack([result.hard_bits for result in oracle_results])
            oracle_errors += int(np.sum(oracle_hard != truth))
            true_phase = tile.new_tensor(phases) - source_translation - 128
            phase_error = (oracle.phase_lag - true_phase + 128) % 256 - 128
            oracle_phase_errors.extend(phase_error.cpu().numpy().tolist())
            # Explicit extra oracle diagnostic: true cyclic phase as well as
            # true geometry. Never used for actual/oracle acquired-phase results.
            unaligned_weight = model.decoder.shift(oracle.aligned_reliability, -oracle.phase_lag).clamp(0, 1)
            truth_field = model.decoder.shift(oracle.denoised_field, true_phase)
            truth_weight = model.decoder.shift(unaligned_weight, true_phase).clamp(0, 1)
            truth_logits = model.decoder.carrier_readout(truth_field*truth_weight, truth_weight)
            truth_phase_hard = (truth_logits > 0).cpu().numpy()
            truth_phase_logits = truth_logits.cpu().numpy()
            truth_phase_results = [decode_soft_bits_to_payload(truth_phase_hard[i].astype(np.uint8), bit_logits=truth_phase_logits[i]) for i in range(n)]
            baseline_images = (baseline_capture.captured_image.permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            for i in range(n):
                prediction = model.result_from_tensors(geometry, decoded, i)
                hard[i] = prediction.hard_bits
                neural_errors += int(np.sum(hard[i] != truth[i]))
                baseline = decode_screen_capture(baseline_images[i], estimate_geometry=False)
                baseline_errors += int(np.sum(baseline.hard_bits != truth[i]))
                correct = prediction.decoded_payload == payloads[i]
                baseline_correct = baseline.decoded_payload == payloads[i]
                oracle_correct = oracle_results[i].decoded_payload == payloads[i]
                neural_exact += correct
                baseline_exact += baseline_correct
                oracle_exact += oracle_correct
                records.append(dict(severity=severity, sample=offset + i, payload=payloads[i].__dict__, phase_xy=list(phases[i]),
                                    trained_raw_ber=float(np.mean(hard[i] != truth[i])), trained_exact=correct,
                                    trained_decoded_payload=(prediction.decoded_payload.__dict__ if prediction.decoded_payload else None),
                                    baseline_raw_ber=float(np.mean(baseline.hard_bits != truth[i])), baseline_exact=baseline_correct,
                                    oracle_raw_ber=float(np.mean(oracle_hard[i] != truth[i])), oracle_exact=oracle_correct,
                                    oracle_true_phase_raw_ber=float(np.mean(truth_phase_hard[i] != truth[i])),
                                    oracle_true_phase_exact=truth_phase_results[i] is not None and truth_phase_results[i].payload==payloads[i],
                                    oracle_decoded_payload=(oracle_results[i].decoded_payload.__dict__ if oracle_results[i].decoded_payload else None),
                                    presence_probability=prediction.presence_probability, pilot_zscore=prediction.pilot_zscore,
                                    phase_candidate_rank=prediction.phase_candidate_rank,
                                    in_band_ratio=prediction.in_band_ratio,
                                    ecc_hamming_distance=prediction.ecc_hamming_distance,
                                    ecc_trials=prediction.ecc_trials,
                                    oracle_initial_phase_error_xy=phase_error[i].cpu().tolist(),
                                    clean_psnr_db=float(quality[i]), corner_rmse_px=float(np.sqrt(corner_squared[-n + i])),
                                    baseline_clean_psnr_db=float(baseline_quality[i]),
                                    coarse_corner_rmse_px=float(np.sqrt(coarse_squared[-n + i])),
                                    active_pixel_fraction=active_fractions[-n + i],
                                    host_naive_clipping_fraction=float(clipping_fraction[i]),
                                    embedding_scale=float(embedded_scale[i]),
                                    tile_data_subspace_energy_fraction=float(data_fraction[i]),
                                    tile_pilot_energy_fraction=float(pilot_fraction[i]),
                                    embedding_waveform_max_error=float(waveform_error[i]),
                                    capture_any_white_saturation_fraction=float((capture.captured_image[i].amax(0)>.9995).float().mean()),
                                    capture_all_white_saturation_fraction=float((capture.captured_image[i].amin(0)>.9995).float().mean()),
                                    geometry_pilot_score=float(lock.score[i]),
                                    geometry_identity_score=float(lock.identity_score[i]),
                                    geometry_coarse_score=float(lock.coarse_score[i])))
        rows.append(dict(severity=severity, count=count, baseline_raw_ber=baseline_errors / (count * 128),
                         baseline_exact_recovery=baseline_exact / count, trained_raw_ber=neural_errors / (count * 128),
                         trained_exact_recovery=neural_exact / count, oracle_raw_ber=oracle_errors / (count * 128),
                         oracle_exact_recovery=oracle_exact / count, corner_rmse_px=float(np.sqrt(np.mean(corner_squared))),
                         oracle_initial_phase_rmse_px=float(np.sqrt(np.mean(np.array(oracle_phase_errors) ** 2))),
                         oracle_initial_phase_max_abs_px=float(np.max(np.abs(oracle_phase_errors))),
                         coarse_corner_rmse_px=float(np.sqrt(np.mean(coarse_squared))),
                         active_pixel_fraction=float(np.mean(active_fractions)),
                         baseline_clean_psnr_mean_db=float(np.mean(baseline_psnr)), baseline_clean_psnr_min_db=min(baseline_psnr),
                         clean_psnr_mean_db=float(np.mean(clean_psnr)), clean_psnr_min_db=min(clean_psnr)))
        selected = [r for r in records if r["severity"] == severity]
        rows[-1]["oracle_true_phase_exact_recovery"] = float(np.mean([r["oracle_true_phase_exact"] for r in selected]))
        rows[-1]["oracle_true_phase_raw_ber"] = float(np.mean([r["oracle_true_phase_raw_ber"] for r in selected]))
        print(json.dumps(rows[-1]), flush=True)
    false_positives, presence_accepts, full_gate_accepts = 0, 0, 0
    negative_records = []
    for i in range(50):
        severity = SEVERITIES[i % len(SEVERITIES)]
        background = generate_ui_batch(1, 512, 512, device=device, generator=generator)
        capture = channel(background, severity, generator=generator)
        result = model.decode_capture(capture.captured_image)
        false_positives += result.decoded_payload is not None
        presence_accepts += result.presence_probability >= model.presence_threshold
        full_gate = (result.presence_probability>=model.presence_threshold and result.pilot_zscore>=model.pilot_threshold
                     and result.in_band_ratio>=model.in_band_threshold)
        full_gate_accepts += full_gate
        negative_records.append(dict(severity=severity, decoded=result.decoded_payload is not None,
                                     presence_probability=result.presence_probability, pilot_zscore=result.pilot_zscore,
                                     in_band_ratio=result.in_band_ratio, ecc_hamming_distance=result.ecc_hamming_distance, full_gate_accept=full_gate))
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint), device=str(device),
                implementation_sha256=implementation_sha256(), checkpoint_format=5,
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                held_out_seed=seed, count_per_severity=count, acceptance_target=ACCEPTANCE_RECOVERY,
                rows=rows, records=records, unmarked_count=50, false_positive_decodes=false_positives,
                false_positive_rejection_rate=1 - false_positives / 50, presence_only_false_accepts=presence_accepts, full_gate_false_accepts=full_gate_accepts,
                negative_records=negative_records, elapsed_seconds=time.perf_counter() - start,
                presence_threshold=model.presence_threshold, pilot_threshold=model.pilot_threshold, in_band_threshold=model.in_band_threshold, max_phase_candidates=model.max_phase_candidates,
                comparison="Paired 512x512 tiled sources, 256x256 windows; original Phase 1 encoder+unrectified decoder versus neural encoder+coarse rectifier and label-free pilot lock+full-resolution color denoiser.")


@torch.no_grad()
def benchmark_multitile(checkpoint: Path, device: torch.device, count: int = 40, batch_size: int = 8,
                        *, seed: int = HELD_OUT_SEED) -> dict:
    model = StegaNetPipeline.load_checkpoint(checkpoint, device)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    channel = DifferentiableS2CChannel(capture_size=512).to(device)
    rows, records, negative_records = [], [], []
    start = time.perf_counter()
    for severity in SEVERITIES:
        samples = []
        for offset in range(0, count, batch_size):
            n = min(batch_size, count - offset)
            payloads, bits = payload_batch(rng, n, device)
            ui = generate_ui_batch(n, height=1024, width=1024, device=device, generator=generator)
            phases = [tuple(map(int, phase)) for phase in rng.integers(0, 256, (n, 2))]
            marked = model.apply_to_screen(ui, roll_batch(model.encoder(bits), phases))
            capture_seed = int(rng.integers(1 << 31))
            capture = channel(marked, severity, generator=torch.Generator(device=device).manual_seed(capture_seed))
            predicted = model.decode_multitile_capture(capture.captured_image)
            oracle = model.decode_multitile_oracle(capture.captured_image, capture.homography_matrix)
            truth = bits.cpu().numpy().astype(np.uint8)
            psnr = -10 * (marked - ui).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
            for i, (prediction, diagnostic) in enumerate(zip(predicted, oracle)):
                record = dict(severity=severity, sample=offset+i, payload=payloads[i].__dict__,
                              clean_psnr_db=float(psnr[i]))
                for name, result in (("trained", prediction), ("oracle", diagnostic)):
                    payload = result.decoded_payload
                    record.update({f"{name}_exact": payload == payloads[i],
                                   f"{name}_raw_ber": float(np.mean(result.hard_bits != truth[i])),
                                   f"{name}_decoded_payload": payload.__dict__ if payload else None,
                                   f"{name}_presence_probability": result.presence_probability,
                                   f"{name}_pilot_zscore": result.pilot_zscore,
                                   f"{name}_in_band_ratio": result.in_band_ratio,
                                   f"{name}_ecc_hamming_distance": result.ecc_hamming_distance,
                                   f"{name}_ecc_trials": result.ecc_trials})
                samples.append(record)
        row = dict(severity=severity, count=count, clean_psnr_min_db=min(r["clean_psnr_db"] for r in samples))
        for name in ("trained", "oracle"):
            row[f"{name}_exact_recovery"] = sum(r[f"{name}_exact"] for r in samples) / count
            row[f"{name}_raw_ber"] = float(np.mean([r[f"{name}_raw_ber"] for r in samples]))
        rows.append(row)
        records.extend(samples)
        print(json.dumps(dict(protocol="multitile", seed=seed, **row)), flush=True)
    for i in range(50):
        severity = SEVERITIES[i % len(SEVERITIES)]
        ui = generate_ui_batch(1, height=1024, width=1024, device=device, generator=generator)
        capture = channel(ui, severity, generator=generator)
        prediction = model.decode_multitile_capture(capture.captured_image[0])
        negative_records.append(dict(severity=severity, decoded=prediction.decoded_payload is not None,
                                     presence_probability=prediction.presence_probability,
                                     pilot_zscore=prediction.pilot_zscore, in_band_ratio=prediction.in_band_ratio,
                                     ecc_trials=prediction.ecc_trials))
    return dict(checkpoint_sha256=file_sha256(checkpoint), implementation_sha256=implementation_sha256(),
                held_out_seed=seed, count_per_severity=count, source_size=[1024, 1024], capture_size=[512, 512],
                camera_stages=channel.stages, rows=rows, records=records, unmarked_count=len(negative_records),
                false_positive_decodes=sum(r["decoded"] for r in negative_records), negative_records=negative_records,
                elapsed_seconds=time.perf_counter() - start)


@torch.no_grad()
def calibrate(model: StegaNetPipeline, device: torch.device) -> dict:
    """Fit one temperature and presence threshold on a separate 80-sample set."""
    rng = np.random.default_rng(610081)
    generator = torch.Generator(device=device).manual_seed(610082)
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    logits, labels, presence_logits, presence_labels, energy_ratios = [], [], [], [], []
    model.decoder.temperature.fill_(1)
    for severity in SEVERITIES:
        _, bits = payload_batch(rng, 16, device)
        background = generate_ui_batch(16, 512, 512, device=device, generator=generator)
        positive = (torch.arange(16, device=device) % 4 != 0).float()
        tile = model.encoder(bits) * positive[:, None, None, None]
        phases = [tuple(map(int, phase)) for phase in rng.integers(0, 256, (16, 2))]
        image = model.apply_to_screen(background, roll_batch(tile, phases))
        capture = channel(image, severity, generator=generator)
        geometry, decoded = model(capture.captured_image)
        logits.append(decoded.bit_logits[positive.bool()])
        labels.append(bits[positive.bool()])
        presence_logits.append(geometry.presence_logit[:, 0])
        presence_labels.append(positive)
        energy_ratios.append(decoded.in_band_ratio.flatten())
    logit = torch.cat(logits)
    label = torch.cat(labels)
    candidates = torch.logspace(-0.6, 1.2, 80, device=device)
    losses = torch.stack([F.binary_cross_entropy_with_logits(logit / temperature, label) for temperature in candidates])
    best_temperature = candidates[losses.argmin()]
    model.decoder.temperature.copy_(best_temperature)
    probabilities = torch.cat(presence_logits).sigmoid()
    targets = torch.cat(presence_labels).bool()
    # Select the most selective presence threshold retaining >=99% positive
    # calibration samples. Payload acceptance still requires pilot + RS + CRC.
    from .calibration import select_presence_threshold
    model.presence_threshold = select_presence_threshold(probabilities, targets)
    model.in_band_threshold = select_presence_threshold(torch.cat(energy_ratios), targets)
    return dict(seed=610081, samples=80, positive_bit_samples=int(label.shape[0]), temperature=float(best_temperature),
                presence_threshold=model.presence_threshold, in_band_threshold=model.in_band_threshold, calibration_bce=float(losses.min()),
                pilot_threshold=model.pilot_threshold, target_calibration_tpr=.99,
                note="Presence operating point constrained to >=99% calibration TPR; independent benchmark measures full CRC/ECC rejection; no universal FPR guarantee.")


@torch.no_grad()
def diagnostics(checkpoint: Path, device: torch.device, output: Path, *, metrics: dict | None = None) -> None:
    history = json.loads((ROOT / "artifacts" / "phase3_training_history.json").read_text(encoding="utf-8"))
    manifest = ROOT / "artifacts/phase3_final_push_runs.json"
    histories = [history]
    if manifest.exists():
        paths = json.loads(manifest.read_text())["history_paths"]
        histories = [json.loads((ROOT / path).read_text()) for path in paths]
    model = StegaNetPipeline.load_checkpoint(checkpoint, device)
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    height_ratios = [1.1, 1.1, 1.6, 1.6, 1.6, 1.6]
    if metrics is not None:
        height_ratios.append(2)
    fig = plt.figure(figsize=(26, 19 if metrics is not None else 16), layout="constrained")
    grid = fig.add_gridspec(len(height_ratios), 8, height_ratios=height_ratios)
    rows, validations, boundaries = [], [], []
    cumulative = 0
    for run in histories:
        if cumulative:
            boundaries.append(cumulative)
            validations.append(dict(step=cumulative, validation=run["initial_validation"]))
        rows.extend({**row, "step": row["step"] + cumulative} for row in run["history"] if "loss" in row)
        validations.extend({**row, "step": row["step"] + cumulative} for row in run["history"] if "validation" in row)
        cumulative += max(row["step"] for row in run["history"])
    x = [row["step"] for row in rows]
    axes = [fig.add_subplot(grid[0, :4]), fig.add_subplot(grid[0, 4:]), fig.add_subplot(grid[1, :4]), fig.add_subplot(grid[1, 4:])]
    axes[0].plot(x, [row["loss"] for row in rows], color="#246BCE")
    axes[0].set_title("Training loss (objectives change at run boundaries)")
    axes[1].plot(x, [row["corner_rmse_px"] for row in rows], label="train", alpha=.7)
    axes[1].plot([row["step"] for row in validations], [row["validation"]["mean_corner_rmse_px"] for row in validations], label="held-out predicted geometry")
    axes[1].set_title("Corner RMSE (pixels)")
    axes[1].legend(fontsize=8)
    axes[2].plot(x, [row["train_raw_ber"] for row in rows], label="train (scheduled teacher geometry)")
    axes[2].plot([row["step"] for row in validations], [row["validation"]["mean_ber"] for row in validations], label="held-out predicted geometry")
    axes[2].set_title("Raw BER")
    axes[2].set_ylim(0, .6)
    axes[2].legend(fontsize=8)
    axes[3].plot([row["step"] for row in validations], [row["validation"]["mean_recovery"] for row in validations], marker="o", color="#208C79")
    axes[3].set_title("Mean validation exact recovery (5 severities; pre-calibration)")
    axes[3].set_ylim(-.02, 1.02)
    for axis in axes:
        axis.set_xlabel("Cumulative saved updates (warm starts marked)")
        for boundary in boundaries:
            axis.axvline(boundary, linestyle="--", color="gray", alpha=.6, linewidth=1)
        axis.grid(alpha=.2)
    rng = np.random.default_rng(910051)
    generator = torch.Generator(device=device).manual_seed(910052)
    for row, (theme, severity) in enumerate((("light", .75), ("dark", .75), ("light", 1), ("dark", 1))):
        payloads, bits = payload_batch(rng, 1, device)
        background = generate_ui_batch(1, 512, 512, theme=theme, device=device, generator=generator)
        tile = model.encoder(bits)
        marked = model.apply_to_screen(background, tile)
        capture = channel(marked, severity, generator=generator)
        geometry, decoded = model(capture.captured_image)
        ber = float(((decoded.bit_logits > 0) != bits.bool()).float().mean())
        _, intrinsic_offsets, _ = intrinsic_corner_offsets(capture.homography_matrix)
        corner = float((255 * geometry.predicted_corner_offsets - intrinsic_offsets * 255).square().mean().sqrt())
        coarse_corner = float((255 * geometry.coarse_corner_offsets - intrinsic_offsets * 255).square().mean().sqrt())
        exact = model.result_from_tensors(geometry, decoded, 0).decoded_payload == payloads[0]
        active = float((decoded.aligned_reliability > .01).float().mean())
        truth_field = model.encoder.scalar_field(tile)
        images = [marked[..., 128:384, 128:384], capture.captured_image, geometry.coarse_rectified_image,
                  geometry.rectified_image, decoded.aligned_field, truth_field, decoded.aligned_reliability,
                  geometry.local_flow.square().sum(1, keepdim=True).sqrt()]
        titles = [f"{theme}, s={severity:.2f}\nMarked / total PSNR {-10 * (marked-background).square().mean().log10():.1f} dB",
                  "Capture", f"Coarse rectification\ncorner RMSE {coarse_corner:.1f}px",
                  f"Pilot-lock rectification\ncorner RMSE {corner:.1f}px",
                  f"Unmasked denoised field\ninitial BER {100*ber:.1f}%, exact={exact}", "Clean carrier ground truth",
                  f"Readout reliability\nactive patch area {100*active:.1f}%", "Local flow (removed; zero)"]
        for column, (image, title) in enumerate(zip(images, titles)):
            axis = fig.add_subplot(grid[row + 2, column])
            array = image[0].detach().cpu().numpy()
            if array.shape[0] == 3:
                axis.imshow(np.clip(array.transpose(1, 2, 0), 0, 1))
            elif column == 6:
                axis.imshow(array[0], cmap="gray", vmin=0, vmax=1)
            elif column == 7:
                axis.imshow(array[0], cmap="magma", vmin=0, vmax=4 * 2 ** .5)
            else:
                axis.imshow(array[0], cmap="RdBu_r", vmin=-1, vmax=1)
            axis.set_title(title, fontsize=9)
            axis.set_axis_off()
    if metrics is not None:
        for i, (protocol, cohort) in enumerate((
                ("256×256 main", metrics), ("256×256 holdout", metrics["fresh_holdout"]),
                ("512×512 main", metrics["multitile"]), ("512×512 holdout", metrics["multitile"]["fresh_holdout"]))):
            axis = fig.add_subplot(grid[6, 2*i:2*i+2])
            for key, label in (("trained", "Predicted"), ("oracle", "Oracle")):
                axis.plot(SEVERITIES, [100 * row[f"{key}_exact_recovery"] for row in cohort["rows"]],
                          marker="o", label=label)
            if i >= 2:
                axis.axhline(90, color="gray", linestyle="--", label="Acceptance")
            axis.set(title=protocol, xlabel="Camera severity", ylabel="Exact recovery (%)", ylim=(0, 105))
            axis.set_xticks(SEVERITIES)
            axis.legend(fontsize=8)
    fig.suptitle("StegaLight Phase 3 | Training, capture diagnostics and exact recovery", fontsize=16)
    fig.savefig(output, dpi=125)
    plt.close(fig)


from .reporting import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = ROOT / "artifacts"
    metrics_path = output / "phase3_metrics.json"
    if args.report_only:
        write_report(metrics_path, output / "phase3_pytest.xml")
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        from .performance import prefer_compute_performance
        prefer_compute_performance()
    checkpoint = output / "steganet_phase3.pt"
    original = torch.load(checkpoint, map_location="cpu", weights_only=True)["metadata"]
    metrics = benchmark(checkpoint, device, args.count)
    metrics["calibration"] = original["calibration"]
    metrics["refinement_calibration"] = original["refinement_calibration"]
    metrics["fresh_holdout"] = benchmark(checkpoint, device, args.count, seed=FRESH_HOLDOUT_SEED)
    metrics["multitile"] = benchmark_multitile(checkpoint, device, args.count)
    metrics["multitile"]["fresh_holdout"] = benchmark_multitile(checkpoint, device, args.count, seed=FRESH_HOLDOUT_SEED)
    diagnostics(checkpoint, device, output / "phase3_diagnostics.png", metrics=metrics)
    temporary = metrics_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temporary.replace(metrics_path)
    write_report(metrics_path)
    print(f"Wrote {metrics_path} and PHASE3_REPORT.md", flush=True)


if __name__ == "__main__":
    main()
