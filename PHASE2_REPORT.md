# Phase 2 verification report

Generated 2026-11-12 14:15 IST. **Only Phase 2 was implemented; no Phase 3 models or training.**

## Verification

`python -m pytest -v --junitxml=artifacts/phase2_pytest.xml`: **92 passed, 0 failed/errors, 0 skipped**.
The combined run contains **41 Phase 1 tests** and **51 Phase 2 tests**.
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
| cpu | 0.0 | 0.000860912, 0.000854878, 0.000849539 | 1.000 |
| cpu | 0.5 | 0.00108083, 0.00104846, 0.00110245 | 0.850 |
| cpu | 1.0 | 0.00159093, 0.00172547, 0.00178361 | 0.750 |
| cuda | 0.0 | 0.000833189, 0.000841999, 0.000833908 | 1.000 |
| cuda | 0.5 | 0.00121864, 0.00134067, 0.00129324 | 0.887 |
| cuda | 1.0 | 0.00335462, 0.00436265, 0.00399996 | 0.815 |

## Throughput

Batch **8 x 3 x 256 x 256**, float32, severity **1.0**, all six stages.
Wall-clock measurements include parameter sampling, forward, scalar loss,
and backward to an image residual. UI generation and data transfer are excluded
from that timing; UI generation is reported separately. CUDA is synchronized
before/after each sample. Each device uses 3 warmups and
10 timed iterations; CPU uses 4 threads.
No model, optimizer, mixed precision, or compiled graph is involved.

| Device | Forward + backward median | p95 | Images/sec | UI batch generation median |
|---|---:|---:|---:|---:|
| cpu | 56.80 ms | 60.13 ms | 140.9 | 16.24 ms |
| cuda | 12.37 ms | 14.20 ms | 646.7 | 2.96 ms |

Hardware and every raw timing sample are in `artifacts/phase2_metrics.json`.
PyTorch: 2.11.0+cu128; CUDA runtime: 12.8.
CPU: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel.
GPU: NVIDIA GeForce RTX 4050 Laptop GPU.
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
.\.venv\Scripts\python.exe -m pytest -v --junitxml=artifacts/phase2_pytest.xml
.\.venv\Scripts\python.exe -m steganet_ml.diagnostics --device cuda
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
