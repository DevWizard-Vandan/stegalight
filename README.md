# StegaLight - screen watermarking research prototype

Deterministic screen watermark prototype: 64-bit payload, RS(16,8), and a
periodic 256×256 RGB optical residual. Phase 2 adds randomized UI screen tensors
and a pure-PyTorch differentiable camera channel. Phase 3 adds a trained hybrid
encoder/rectifier/decoder, with measured accuracy limitations documented in
`PHASE3_REPORT.md`. Phase 4 brings the trained model to a browser watermark
demo and photo verification portal, alongside a visible QR packet demo.

## Run the browser demo (Windows PowerShell)

Install the dependencies below and place the Phase 3 checkpoint at
`artifacts/steganet_phase3.pt`. Start the server from the project root.

```powershell
.\.venv\Scripts\python.exe run_server.py
```

Open the [command center](http://127.0.0.1:8000/). The
[Project Helios demo](http://127.0.0.1:8000/demo-screen) applies the live
watermark and can generate a cropped JPEG for simulated leak verification.
The [verification portal](http://127.0.0.1:8000/verify-leak) accepts image
uploads and supports manual four-corner screen cropping. The
[OptiBridge demo](http://127.0.0.1:8000/optibridge) exchanges sample text
through visible QR packets in photos or short video clips.

See the [Phase 4 report](PHASE4_REPORT.md) for the laptop and phone walkthrough,
checkpoint checksum, and API details. Run the Phase 4 integration suite with pytest.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase4.py -q
```

## Install and verify (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pytest tests/test_phase1.py tests/test_phase2.py -v --junitxml=artifacts/phase2_pytest.xml
.\.venv\Scripts\python.exe -m steganet_ml.diagnostics --device cuda
```

`requirements.txt` lists direct dependencies; `requirements-lock.txt` records
the verified Python 3.11 environment with CUDA 12.8 PyTorch/TorchVision.
On CPU-only machines, install `torch torchvision` from the official CPU index
`https://download.pytorch.org/whl/cpu`, then install `requirements.txt` instead
of the CUDA-specific lock file. Use `--device cpu` for gallery generation.
The setup commands verify Phases 1/2; the full Phase 3 suite also requires the
trained checkpoint and held-out benchmark artifacts from the workflow below.
Tests write measured PSNR, pre-ECC BER, confidence, and SNR to
`artifacts/phase1_metrics.json`.

## Usage

```python
from PIL import Image
import numpy as np
from core_crypto_ecc.payload import (
    StegaPayload, machine_name_to_id, timestamp_min_from_datetime,
    timestamp_min_to_datetime, IST,
)
from core_crypto_ecc.optical_dsss import (
    apply_watermark_to_screen, decode_screen_capture, generate_watermark_tile,
)

payload = StegaPayload(
    user_id=4829,
    machine_id=machine_name_to_id("BLR-FIN-09"),
    timestamp_min=timestamp_min_from_datetime(),
)
screen = np.asarray(Image.open("screen.png").convert("RGB"))
marked = apply_watermark_to_screen(screen, payload, max_delta=6.0)
Image.fromarray(marked).save("watermarked.png")

result = decode_screen_capture(marked)
if result.decoded_payload is not None:
    recovered = result.decoded_payload
    print(recovered.user_id, recovered.machine_id)
    print(timestamp_min_to_datetime(recovered.timestamp_min, tz=IST))
    print(result.bit_error_rate, result.confidence_score, result.snr_db)

tile = generate_watermark_tile(payload, strength=15.0)  # camera calibration
```

All images use **RGB** and pixel levels 0–255. The residual tile is float32;
blended screens are uint8. `strength` aliases `max_delta`, a maximum absolute
channel change, not an opacity. The tile is periodic; cropped captures require
no original image, expected payload, machine registry, or crop coordinates.

## Payload format

Big-endian bytes: user ID (3), machine ID (2), UTC Unix minutes modulo 65536
(2), CRC-8/ATM (1). Reed-Solomon adds 8 parity bytes, producing 16 bytes / 128
MSB-first bits. CRC-8 uses polynomial 0x07, initial value 0, no reflection or
final XOR. Machine names use case-sensitive UTF-8 CRC-16/CCITT-FALSE,
polynomial 0x1021, initial value 0xffff.

The name `BLR-FIN-09` hashes to **37637**. Only this ID is encoded. A registry
must map IDs back to machine names and handle 16-bit hash collisions.
Timestamps repeat every 45 days, 12 hours, 16 minutes; conversion selects the
occurrence nearest an aware reference, defaulting to the current UTC time.
An external reference is required for older captures. IST is UTC+05:30.

## Optical implementation

- Seed 42 creates 128 zero-mean, RMS-one orthogonal carriers with disjoint
  conjugate Fourier supports. Payload carriers favor 8.53–20 pixel wavelengths;
  all watermark energy remains strictly within 6–20 pixels.
- Four fixed Fourier peaks and a separate known pilot provide similarity
  acquisition and FFT cyclic phase alignment. All complete and partial tiles
  contribute to folded averages.
- The scalar wave maps to blue-yellow `[-0.5,-0.5,1]` plus a subtle achromatic
  `[0.7,0.7,0.7]` component, normalized to a strict maximum channel delta.
- Tone reservation reduces peaks using unused band-limited degrees of freedom.
  It preserves the payload, pilot, sync peaks, and noise measurement modes;
  hard clipping is not used to create the residual waveform.
- Gaussian background subtraction and local contrast weighting suppress host
  text/UI interference. Chroma decoding is attempted first, then luminance
  decoding for JPEG captures. Soft correlations supply optional RS erasures.
- Similarity acquisition estimates isotropic scale in [0.5,2] and rotation
  from peak pairs. Pilot/ECC decoding resolves the 180° peak ambiguity.

## Limits and diagnostics

RS(16,8) guarantees **four erroneous bytes**, or errors/erasures satisfying
`2*errors + erasures <= 8`. It does **not** guarantee 25 arbitrary scattered
bit errors. The suite verifies 25 random flips confined to four bytes, full
four-byte corruption, and separately demonstrates failure of unrestricted
25-bit flips. A 32-bit burst can span five bytes if not byte aligned.

CRC8 is an additional accidental-error check; it cannot eliminate all false
positives and is not authentication. Deterministic public carriers also do not
provide cryptographic resistance to deliberate watermark removal or forgery.

`bit_error_rate` is hard-bit disagreement with the successfully recovered
codeword, not independently measured ground-truth BER; it is `None` on failure.
Tests know the true payload and measure raw BER independently. `snr_db` estimates
per-bit projection SNR using unoccupied modes. `confidence_score` is a heuristic,
not a calibrated forensic probability. Failed decodes have confidence zero.

The successful JPEG tests are a reproducible simulation (Gaussian sigma=1,
Pillow quality=60, explicitly forced 4:2:0), not a live WhatsApp or real-camera
certification. Similarity transforms are tested separately. Perspective,
nonuniform scale, glare, moiré, arbitrary hosts, and combined geometric/JPEG
distortions require further validation; no universal recovery claim is made.

See [PHASE1_REPORT.md](PHASE1_REPORT.md) for the measured verification results.

## Phase 2: differentiable camera simulation

```python
import torch
from steganet_ml import generate_ui_batch, DifferentiableS2CChannel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = torch.Generator(device=device).manual_seed(42)
background = generate_ui_batch(8, theme="mixed", device=device, generator=rng)
residual = torch.zeros_like(background, requires_grad=True)
channel = DifferentiableS2CChannel().to(device)
capture = channel(background + residual, severity=0.5, generator=rng)
capture.captured_image.square().mean().backward()

print(capture.homography_matrix.shape)  # (8,3,3), source -> capture pixels
print(capture.corner_offsets.shape)    # (8,4,2), TL/TR/BR/BL
print(residual.grad.norm())

# Independent stage ablations use the same return type and identity geometry
# when perspective is disabled.
jpeg_only = DifferentiableS2CChannel(stages=("diff_jpeg_420",)).to(device)
```

Outputs are BCHW RGB tensors in [0,1]. Severity zero is an exact identity,
including the geometric metadata. Homographies use pixel-center coordinates;
`warp_perspective(image, H)` implements source-to-capture H with inverse
sampling. To undo geometry, call it with `torch.linalg.inv(H)`. Only visible
interiors can be restored; cropping and resampling lose information.

The physical order is glare/ambient/vignetting, curved RGB moiré,
perspective/crop, defocus/motion blur, white balance/gamma/shot/read noise,
then JPEG 4:2:0. JPEG uses standard quantization tables, half-resolution chroma,
exact 8×8 DCT, and quality `100 - 50*severity`. Rounding and clipping use
surrogate straight-through gradients; this is a differentiable augmentation,
not a byte-stream codec or calibrated camera model. No Kornia is required.

Same-device generators replay a draw; CPU/CUDA randomness need not agree.
The batch generator and channel never change global random seeds or thread
counts. CUDA `grid_sample` backward can be nondeterministic. Library inputs
must be float32 or float64 in [0,1]; shape/dtype/severity checks avoid copying
or synchronizing the whole image during training.

`PHASE2_REPORT.md` records CPU/GPU throughput and gradient checks. The
diagnostic command consumes `artifacts/phase2_metrics.json` and the JUnit
file from the combined test run, and exports
`artifacts/phase2_s2c_gallery.png`. Benchmark timings exclude UI generation
and transfer and include forward plus backward on batch 8 at 256×256.

For camera windows over a larger screen, Phase 3 uses
`DifferentiableS2CChannel(capture_size=256)` with a 512×512 input canvas or
`capture_size=512` with a 1024×1024 canvas. The warp samples the capture
window from the surrounding screen at the same severity and stage settings.
The default `capture_size=None` preserves the original Phase 2 behavior.

## Phase 3: pilot-only neural optical modem

The 256x256 encoder retains 128 orthogonal data carriers and uses 48 balanced
conjugate pilot frequency pairs. The active sync amplitude is zero. Data/pilot
modes are confined to radial indices 13..19.5; crest reduction stays inside
6..20px wavelengths and leaves all 76 unoccupied annular noise bins empty.
Nominal pilot amplitude is at most 0.65 times aggregate data amplitude;
actual data/pilot/tone-reservation energy shares are measured in the report.

Active composition uses the full tile, `(screen+repeated).clamp(0,1)`.
`apply_to_screen(..., use_pedestal=True)` and `embedding_components` retain
the optional budgeted, clipping-free host pedestal. Tile peak is <=6/255;
RMS <=0.009935 preserves >=40.05dB PSNR. Full strength is the pre-clamp
multiplier; boundary clipping can still lose energy and change color ratios.

The projected spatial/spectral coarse rectifier is followed by capture-only
pilot lock with 48 starts, low-radial acquisition and three local rounds.
Identity and coarse geometry are retained under the FULL pilot/carrier score.
This guarantees a score baseline, not a true-error bound or a convex basin.
The full-patch U-Net and surviving-color seed fallback have no local flow.

Five gated subpixel phase hypotheses use bounded Chase/RS decoding. Fast
paths erase 0/2/4/6/8 bytes; Chase flips up to three of eight weak individual
bits and tries 0/4/6 erasures of remaining weak bytes. All CRC-valid words
are checked against the ORIGINAL hard bits (distance <=20) and ranked by
original-logit likelihood. Recorded BER uses observed, uncorrected bits.
This finite list is neither a universal 20-error decoder nor a zero-FPR proof.
The Phase 1 default `decode_bits_to_payload` remains unchanged.

Presence combines the learned head, local pilot support and calibrated
per-bin data/noise spectral-energy ratio from the SAME annulus. It has no
exact F-distribution guarantee under UI texture, clipping and interpolation.
Calibration uses seed 610081; selection uses development seed 710021.
The benchmarks use seeds 811179 and 941319 with the same frozen checkpoint.
The 256×256 benchmark tracks single-tile regression floors. The 512×512
benchmark measures the 90% acceptance target for predicted and oracle
geometry at every severity. See [PHASE3_REPORT.md](PHASE3_REPORT.md) for
measured recovery, PSNR and false positives.

Multi-tile inference lifts coarse geometry from four corner crops and the
center to a shared projective fit. A folded pilot Z-score below 7 triggers
wider pose acquisition. The decoder unwarps the capture onto a period-aligned
canvas, denoises its visible tiles, and folds their fields and color references
modulo 256 before estimating the common cyclic phase. Visibility and saturation
weights preserve useful pixels across partial tiles. Each capture contributes
one fused bit vector to the presence, pilot and energy gate and the subsequent
RS/CRC8 search. Repairs of 16 or more bits also need strong soft correlation,
with at most 9% of the observed logit magnitude on the changed bits. The oracle
supplies exact global geometry and uses the same unwarp, fold, phase and
decoding policy.

Checkpoint format is 5. Only trainable parameters were migrated from format
4; deterministic pilot/support buffers are regenerated. Prior sources, weights
and reports remain in `artifacts/phase3_before_completion_fix`.

```powershell
.\.venv\Scripts\python.exe -m steganet_ml.evaluate --device cuda
.\.venv\Scripts\python.exe -m pytest -v --junitxml=artifacts/phase3_pytest.xml
.\.venv\Scripts\python.exe -m steganet_ml.evaluate --report-only
```

```python
from steganet_ml.model import StegaNetPipeline
pipeline = StegaNetPipeline.load_checkpoint("artifacts/steganet_phase3.pt", "cuda")
tile = pipeline.encode_payload(payload)
marked = pipeline.apply_to_screen(background, tile)
result = pipeline.decode_capture(captured_image)  # RGB 256x256
result = pipeline.decode_multitile_capture(camera_crop)  # RGB CHW, H and W >= 256
```
