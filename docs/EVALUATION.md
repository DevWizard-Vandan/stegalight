# Evaluation and reproducibility

## Fast checks and full suite

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase1.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_phase2.py -q
# Install and check the frozen files first for the model-dependent suite.
.\.venv\Scripts\python.exe -m pytest --collect-only -q
.\.venv\Scripts\python.exe -m pytest -v
```

Full regression tests can take tens of minutes and some cases depend on CUDA or Windows. Treat the reported 340 test IDs as the latest Phase 11.5 checkout's recorded verification, not as a freshly executed CI badge. Its total came from two runs whose IDs matched fresh collection. Other reports reflect earlier snapshots, different hardware, and different experiments.

## Report every outcome

| Metric | Interpretation |
| --- | --- |
| Exact recovery | All expected payload fields match. Distinguish gated detection from exact ground truth. |
| Presence | Signal/presence estimate, not a probability of wrongdoing. |
| Pilot Z | Standardized pilot correlation diagnostic; not physical SNR or a calibrated probability. |
| In-band ratio | Spectral energy diagnostic. Strong energy can exist without valid recovery. |
| Hamming distance | Disagreement with the accepted codeword when available, not necessarily true raw BER. |
| PSNR | Pixel-domain difference; not a substitute for blinded perceptual evaluation. |
| Latency | State device, image resolution, warm/cold status, concurrent load and timer boundaries. |
| False positives | Count accepted detections on explicitly unmarked inputs and report denominator. |

For a new camera test, use generated or explicitly authorized content, preserve the expected synthetic identity separately, and record display, resolution, camera, distance, orientation, angle, lighting, compression, exact verdict, diagnostics and timings. Include failed captures. Avoid screenshots of private work, faces, credentials or sensitive files in reports.

## Historical results

The phase reports record the evolution of the system, not a single uniform benchmark. Phase 11.5 is the latest reported edge-case work: six of thirteen archived real captures detected; two selected 12 MP photos recovered in warm runs under 1.7 s; some glare and media-player captures still missed; 0/25 unmarked controls accepted. No generalized sub-three-second claim is warranted.

Raw field captures and registries remain private. To reproduce independently, create your own consented captures and report both positives and negatives using consistent conditions.

## Research archive

[Phase 1](../PHASE1_REPORT.md) · [Phase 2](../PHASE2_REPORT.md) · [Phase 3](../PHASE3_REPORT.md) · [Phase 4](../PHASE4_REPORT.md) · [Phase 5](../PHASE5_REPORT.md) · [Phase 6](../PHASE6_REPORT.md) · [Phase 7](../PHASE7_REPORT.md) · [Phase 8](../PHASE8_REPORT.md) · [Phase 9](../PHASE9_REPORT.md) · [Phase 9.5](../PHASE95_REPORT.md) · [Phase 10](../PHASE10_REPORT.md) · [Phase 11](../PHASE11_REPORT.md) · [Phase 11.5](../PHASE115_REPORT.md)

