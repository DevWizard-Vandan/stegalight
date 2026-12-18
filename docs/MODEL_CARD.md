# StegaNet model card and release artifacts

## Intended use

StegaNet is a research optical modem used to encode low-amplitude screen signals and recover compact attribution payloads from captured images. Evaluation includes synthetic camera channels and limited real devices. It is not a general-purpose image model or a calibrated probability of wrongdoing.

## Frozen release artifacts

The source repository intentionally ignores `artifacts/`. Obtain the exact files below from the corresponding GitHub release when available, or from an authorized maintainer. Do not substitute an arbitrary checkpoint for reported metrics.

| File | Expected SHA-256 |
| --- | --- |
| `steganet_phase3.pt` | `f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6` |
| `phase3_metrics.json` | `93540c52e3b1bbf2c25ab7354439c0a628ab0e51bab7727ad898807f82c9b63c` |

The model is ~121 MB (decimal), so it is intentionally not a standard git blob. The metrics file records the earlier frozen implementation and evaluation. Keep both under `artifacts/` in a checkout.

```powershell
New-Item -ItemType Directory -Force artifacts
# Copy the trusted release files into this directory, then verify:
Get-FileHash -Algorithm SHA256 artifacts/steganet_phase3.pt,artifacts/phase3_metrics.json
```

Linux/macOS equivalents: `sha256sum` or `shasum -a 256`.

**Availability:** until the release assets are uploaded, the full neural demo and model-dependent tests cannot be reproduced from a clone alone. The classical implementation and synthetic channel tests remain available.

## Training and evaluation

The source uses generated UI backgrounds and a differentiable screen-to-camera simulator covering perspective, glare, moiré, blur, sensor/color effects and JPEG-like distortions. It also provides geometry acquisition, pilot alignment and a gated error-correcting decoder.

Explore the current interfaces:

```powershell
.\.venv\Scripts\python.exe -m steganet_ml.train --help
.\.venv\Scripts\python.exe -m steganet_ml.evaluate --help
```

Training and evaluation write files into `artifacts/`; run experiments in a **different checkout** from the preserved release artifacts. Training from scratch is not expected to recreate the exact frozen weights bit-for-bit. The historical checkpoint resulted from iterative experiments; CUDA nondeterminism and data generation also affect reproducibility. See [Phase 3](../PHASE3_REPORT.md).

## Risks and limitations

Performance depends on device, screen, distance, angle, content, distortion and compression. Signal presence may survive even when no valid payload is recovered. Confidence scores are diagnostic heuristics, not validated forensic probabilities. False positives measured in finite controls cannot establish universal absence of errors. Real-world metadata, capture files and local databases are deliberately excluded.

