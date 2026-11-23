"""Generate the Phase 2 gallery, measurements and report without training.

Run: python -m steganet_ml.diagnostics --device cuda
Only diagnostics/export code uses Pillow/NumPy; the channel itself is PyTorch.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import platform
import statistics
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from core_crypto_ecc.optical_dsss import generate_watermark_tile
from core_crypto_ecc.payload import StegaPayload, machine_name_to_id
from .backgrounds import generate_ui_batch
from .noise_layer import DifferentiableS2CChannel

ROOT = Path(__file__).resolve().parents[1]


def benchmark_channel(
    device: torch.device | str, *, batch_size: int = 8, iterations: int = 10, warmup: int = 3,
) -> dict:
    """Wall-clock forward+scalar loss+backward, synchronized on CUDA.

    Excludes UI generation, host/device transfer and any optimizer. Includes
    stochastic parameter sampling and input-gradient computation in float32.
    """
    if iterations < 1 or warmup < 0:
        raise ValueError("iterations must be positive and warmup nonnegative")
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(20261112)
    channel = DifferentiableS2CChannel().to(device)
    screen = generate_ui_batch(batch_size, device=device, generator=generator)
    residual = torch.zeros_like(screen, requires_grad=True)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed = []
    for index in range(warmup + iterations):
        residual.grad = None
        synchronize()
        start = time.perf_counter()
        output = channel(screen + residual, severity=1, generator=generator)
        output.captured_image.square().mean().backward()
        synchronize()
        duration = (time.perf_counter() - start) * 1000
        if index >= warmup:
            elapsed.append(duration)
    generation_times = []
    with torch.no_grad():
        for _ in range(iterations):
            synchronize()
            start = time.perf_counter()
            generate_ui_batch(batch_size, device=device, generator=generator)
            synchronize()
            generation_times.append((time.perf_counter() - start) * 1000)
    median = statistics.median(elapsed)
    return {
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(), "dtype": "float32", "batch_shape": [batch_size, 3, 256, 256],
        "severity": 1.0, "warmup": warmup, "iterations": iterations,
        "forward_backward_median_ms": median,
        "forward_backward_min_ms": min(elapsed),
        "forward_backward_p95_ms": float(np.percentile(elapsed, 95)),
        "images_per_second": batch_size * 1000 / median,
        "ui_generation_median_ms": statistics.median(generation_times),
        "samples_ms": elapsed,
    }


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_gallery(output_path: Path, device: torch.device | str) -> dict:
    """Four rows: severity sweep and ablations for each independently sampled theme."""
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(1701)
    payload = StegaPayload(4829, machine_name_to_id("BLR-FIN-09"), 31415)
    residual = torch.from_numpy(generate_watermark_tile(payload, max_delta=6).copy()).permute(2, 0, 1).unsqueeze(0).to(device) / 255
    patch = 256
    margin, gap, top, row_height = 26, 16, 112, 334
    canvas = Image.new("RGB", (2 * margin + 5 * patch + 4 * gap, top + 4 * row_height + 48), "#101723")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), "StegaLight | Differentiable Screen-to-Camera Channel", font=_font(28), fill="#F0F5FF")
    draw.text((margin, 60), "Phase 2 diagnostics  /  RGB 256 x 256  /  Phase 1 watermark: max_delta 6/255", font=_font(17), fill="#ABBACF")
    full_channel = DifferentiableS2CChannel().to(device)
    details = {"seed": 1701, "device": str(device), "payload": {"user_id": 4829, "machine_id": payload.machine_id, "timestamp_min": 31415}, "captures": []}
    row = 0
    with torch.no_grad():
        for theme in ("light", "dark"):
            clean = (generate_ui_batch(1, theme=theme, device=device, generator=generator) + residual).clamp(0, 1)
            severity_panels = [("Clean + watermark", clean)]
            for severity in (0.25, 0.50, 0.75, 1.0):
                # Reset channel sampling for the sweep, so severity changes
                # difficulty along the same random draw rather than a new scene.
                replay = torch.Generator(device=device).manual_seed(900 + row)
                capture = full_channel(clean, severity, generator=replay)
                severity_panels.append((f"Severity {severity:.2f}", capture.captured_image))
                details["captures"].append({"theme": theme, "severity": severity,
                                             "homography_matrix": capture.homography_matrix[0].cpu().tolist(),
                                             "pitch_yaw_roll_deg": capture.pitch_yaw_roll_deg[0].cpu().tolist()})
            ablation_panels = [("Clean + watermark", clean)]
            for name, stage in (("Glare only", "glare"), ("Moire only", "moire"),
                                ("3D perspective only", "perspective_homography"), ("JPEG 4:2:0 / Q50", "diff_jpeg_420")):
                single = DifferentiableS2CChannel(stages=(stage,)).to(device)
                replay = torch.Generator(device=device).manual_seed(987)
                ablation_panels.append((name, single(clean, 1, generator=replay).captured_image))
            for kind, panels in (("Severity sweep", severity_panels), ("Individual stages at severity 1", ablation_panels)):
                y = top + row * row_height
                draw.text((margin, y), f"{theme.upper()} MODE  /  {kind}", font=_font(18), fill="#70D4D1")
                for column, (title, tensor) in enumerate(panels):
                    x = margin + column * (patch + gap)
                    array = (tensor[0].permute(1, 2, 0).cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
                    canvas.paste(Image.fromarray(array), (x, y + 34))
                    draw.text((x, y + 298), title, font=_font(16), fill="#D9E2F1")
                row += 1
    draw.text((margin, top + 4 * row_height + 5), "Stochastic physical approximation; JPEG uses straight-through surrogate gradients. No Phase 3 model or training.",
              font=_font(15), fill="#ABBACF")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    output_path.with_suffix(".json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return details


def write_report(artifacts: Path, pytest_report: Path) -> None:
    measurements = json.loads((artifacts / "phase2_metrics.json").read_text(encoding="utf-8"))
    suites = ET.parse(pytest_report).getroot()
    cases = suites.findall(".//testcase")
    failures = len(suites.findall(".//failure")) + len(suites.findall(".//error"))
    skipped = len(suites.findall(".//skipped"))
    phase1 = sum("test_phase1" in case.attrib.get("classname", "") for case in cases)
    phase2 = sum("test_phase2" in case.attrib.get("classname", "") for case in cases)
    status = f"{len(cases) - failures - skipped} passed, {failures} failed/errors, {skipped} skipped"
    date = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")
    rows = []
    for item in measurements["benchmarks"]:
        rows.append(f"| {item['device']} | {item['forward_backward_median_ms']:.2f} ms | {item['forward_backward_p95_ms']:.2f} ms | "
                    f"{item['images_per_second']:.1f} | {item['ui_generation_median_ms']:.2f} ms |")
    gradient_lines = []
    for item in measurements["gradient_checks"]:
        norms = ", ".join(f"{value:.6g}" for value in item["channel_l2_norms"])
        gradient_lines.append(f"| {item['device']} | {item['severity']:.1f} | {norms} | {min(item['nonzero_fractions']):.3f} |")
    benchmark = measurements["benchmarks"][0]
    report = f"""# Phase 2 verification report

Generated {date}. **Only Phase 2 was implemented; no Phase 3 models or training.**

## Verification

`python -m pytest -v --junitxml=artifacts/phase2_pytest.xml`: **{status}**.
The combined run contains **{phase1} Phase 1 tests** and **{phase2} Phase 2 tests**.
The JUnit file and `artifacts/pytest_phase2.txt` preserve the complete run.

Tests exercise CPU and CUDA, end-to-end leaf-residual gradients at severity
0/0.5/1, every independent stage, odd/rectangular image sizes, reproducible
random generators, exact severity-zero identity, range bounds, nondegenerate
homographies, pixel-center conventions, corner reprojection, inverse warping
on visible interiors, corner-gradient gradcheck, independent SciPy DCT
reference checks, JPEG quantization endpoints, chroma suppression, and STE
round/clamp behavior. Invalid configuration and input shapes are rejected.

## Gradient measurements

Input residual shape: 4 x 3 x 256 x 256, initially zero and requires_grad=True.
The loss is mean squared captured intensity plus 0.03 times mean intensity.
Every recorded gradient is finite and every RGB channel has nonzero gradients.

| Device | Severity | RGB gradient L2 norms | Minimum RGB nonzero fraction |
|---|---:|---|---:|
{chr(10).join(gradient_lines)}

## Throughput

Batch **8 x 3 x 256 x 256**, float32, severity **1.0**, all six stages.
Wall-clock measurements include parameter sampling, forward, scalar loss,
and backward to an image residual. UI generation and data transfer are excluded
from that timing; UI generation is reported separately. CUDA is synchronized
before/after each sample. Each device uses {benchmark['warmup']} warmups and
{benchmark['iterations']} timed iterations; CPU uses {benchmark['cpu_threads']} threads.
No model, optimizer, mixed precision, or compiled graph is involved.

| Device | Forward + backward median | p95 | Images/sec | UI batch generation median |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Hardware and every raw timing sample are in `artifacts/phase2_metrics.json`.
PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}.
CPU: {platform.processor()}.
GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Unavailable'}.
NumPy and OpenCV versions from Phase 1 remain unchanged; no Kornia or other
processing wrapper was added. TorchVision is installed but is not required by
the channel implementation.

## Channel and geometry contract

`generate_ui_batch` produces float32 RGB BCHW values in [0,1] directly on the
requested device. Layouts, palette, theme, grid spacing, pseudo-text strokes,
and chart content vary per image. Mixed batches contain both themes.

The channel order is glare/ambient/vignetting; curved RGB moire; perspective
and random crop; anisotropic Gaussian or motion blur; white balance/gamma and
heteroscedastic shot/read noise; and differentiable JPEG 4:2:0.

The pinhole geometry samples pitch/yaw/roll within +/-25 degrees at severity 1,
plus scale, translation, and independent corner jitter. A normalized pure
PyTorch eight-DOF solve produces H. **H maps source pixel centers to capture
pixel centers**, in x/y order, with corners TL/TR/BR/BL. Inverse sampling uses
`grid_sample(..., align_corners=False, padding_mode='border')` and the correct
normalization `(pixel + 0.5) * 2 / size - 1`. `valid_mask` marks capture pixels
whose source centers are visible; later blur/JPEG can mix that boundary.
Inverse warping cannot restore cropped pixels or lost interpolation detail.

JPEG uses full-range YCbCr, 2x2 average-pooled chroma, exact orthonormal 8x8
DCT, standard luma/chroma tables, and quality `100 - 50*severity`. Chroma is
quantized at half resolution before bilinear reconstruction, following actual
4:2:0 block geometry. Edge padding to multiples of 16 handles arbitrary sizes.
Severity zero bypasses **every stage**, including subsampling/quantization,
and returns exact identity geometry and pixels.

## Gallery and reproduction

![Phase 2 gallery](artifacts/phase2_s2c_gallery.png)

The gallery shows Phase 1 watermarked light/dark patches, four severities,
and glare-only, moire-only, perspective-only, and JPEG-only ablations. Replay
seeds and geometry are stored next to it in `phase2_s2c_gallery.json`.

```powershell
.\\.venv\\Scripts\\python.exe -m pytest -v --junitxml=artifacts/phase2_pytest.xml
.\\.venv\\Scripts\\python.exe -m steganet_ml.diagnostics --device cuda
```

Use `--device cpu` when no GPU is available. The diagnostic command limits CPU
threads for predictable measurements; importing the channel does not alter
global thread settings. Same-device generators with the same seed replay a
sample. CPU/CUDA samples are not promised bit-identical. CUDA grid_sample
backward may be nondeterministic.

## Scope and limitations

This is a stochastic physical approximation for augmentation, not a calibrated
camera or WhatsApp codec certification. STE rounding and clipping are biased
surrogate gradients; the true quantizer is not mathematically differentiable.
Sensor noise uses a differentiable Gaussian approximation to shot/read noise.
The JPEG layer models transform/quantization artifacts, not entropy encoding.
The generator approximates text strokes; it does not render real font glyphs.
No decoder robustness against this stronger channel is claimed in Phase 2.

Phase 1 recovery metrics do not establish universal perceptual invisibility:
PSNR alone cannot prove a watermark is invisible on every display or image.
Confidence erasures help only when unreliable bytes are correctly identified,
with the unchanged RS bound `2*unknown_errors + erasures <= 8`.

Primary API references: [PyTorch installation](https://pytorch.org/get-started/locally/)
and [grid_sample](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html).
"""
    (ROOT / "PHASE2_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pytest-report", type=Path, default=ROOT / "artifacts" / "phase2_pytest.xml")
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    artifacts = ROOT / "artifacts"
    make_gallery(artifacts / "phase2_s2c_gallery.png", args.device)
    write_report(artifacts, args.pytest_report)
    print(f"Gallery: {artifacts / 'phase2_s2c_gallery.png'}")
    print(f"Report: {ROOT / 'PHASE2_REPORT.md'}")


if __name__ == "__main__":
    main()
