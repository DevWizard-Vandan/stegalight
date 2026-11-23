"""Paired development-only test of host clipping versus budgeted pedestal.

Both arms use identical weights, payloads, UIs, crop phases and channel seeds.
True geometry is provided to BOTH arms only as an oracle signal diagnostic.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .backgrounds import generate_ui_batch
from .geometry import intrinsic_corner_offsets
from .model import RectifierOutput, StegaNetPipeline
from .noise_layer import DifferentiableS2CChannel, warp_perspective
from .pilot_lock import balanced_reference_spectrum
from .train import payload_batch, roll_batch


@torch.no_grad()
def run(checkpoint: Path, device: torch.device, count: int = 16) -> dict:
    model = StegaNetPipeline.load_checkpoint(checkpoint, device)
    model.decoder.watermark_direction = model.encoder.color_direction().detach()
    model.decoder.pilot_spectrum = balanced_reference_spectrum(
        model.encoder.pilot)
    rng = np.random.default_rng(841510)
    generator = torch.Generator(device=device).manual_seed(841511)
    channel = DifferentiableS2CChannel(capture_size=256).to(device)
    records, rows = [], []
    for severity in (0., .25, .5, .75, 1.):
        current = []
        for offset in range(0, count, 4):
            n = min(4, count-offset)
            payloads, bits = payload_batch(rng, n, device)
            background = generate_ui_batch(n, 512, 512, device=device, generator=generator)
            phases = [tuple(map(int, xy)) for xy in rng.integers(0, 256, (n, 2))]
            tile = roll_batch(model.encoder(bits), phases)
            delta = tile.repeat(1, 1, 2, 2)
            arms = {"clipped": (background+delta).clamp(0, 1),
                    "pedestal": model.apply_to_screen(background, tile, use_pedestal=True)}
            seed = int(rng.integers(1 << 31))
            for name, marked in arms.items():
                capture = channel(marked, severity, generator=torch.Generator(device=device).manual_seed(seed))
                matrix, offsets, _ = intrinsic_corner_offsets(capture.homography_matrix)
                image, visible = warp_perspective(capture.captured_image, torch.linalg.inv(matrix))
                decoded = model.decoder(image, visible)
                geometry = RectifierOutput(image, offsets, matrix, image.new_ones(n, 1), visible)
                results = [model.result_from_tensors(geometry, decoded, i, apply_gate=False) for i in range(n)]
                quality = -10*(marked-background).square().mean((1,2,3)).log10()
                for i, result in enumerate(results):
                    current.append(dict(severity=severity, sample=offset+i, arm=name,
                                        oracle_exact=result.decoded_payload == payloads[i],
                                        oracle_ber=float(np.mean(result.hard_bits != bits[i].cpu().numpy())),
                                        total_psnr_db=float(quality[i]),
                                        capture_any_saturation_fraction=float((capture.captured_image[i].amax(0)>.9995).float().mean()),
                                        capture_full_saturation_fraction=float((capture.captured_image[i].amin(0)>.9995).float().mean())))
        row = dict(severity=severity, count=count)
        for name in arms:
            selected = [r for r in current if r["arm"] == name]
            row[name+"_oracle_exact"] = float(np.mean([r["oracle_exact"] for r in selected]))
            row[name+"_oracle_ber"] = float(np.mean([r["oracle_ber"] for r in selected]))
            row[name+"_min_psnr_db"] = min(r["total_psnr_db"] for r in selected)
        records.extend(current)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return dict(seed=841510, count_per_severity=count, diagnostic_only=True,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), rows=rows, records=records,
                note="Paired development oracle-geometry ablation; not final acceptance or a comparison of old versus new encoders.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/steganet_phase3.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device == "cuda":
        from .performance import prefer_compute_performance
        prefer_compute_performance()
    output = run(args.checkpoint, torch.device(args.device), args.count)
    Path("artifacts/phase3_host_ablation.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
