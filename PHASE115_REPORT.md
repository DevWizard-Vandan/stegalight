# Phase 11.5 — Camera decoding and edge cases

**Partial success.** Both 12 MP desktop images decoded in under 1.7 s with a warm service. The first dark request exceeded 3.5 s. The archived media-player photo and both glare cases still lack a verified payload. No Phase B1 work was performed.

## Timing on the RTX 4050 Laptop GPU

The baseline column uses the previous service timer in seconds. The three final runs use wall time around the entire uploaded-image call, including JPEG input and diagnostic generation, excluding model construction. The files alternated in one process, dark first. These are observations, not a tail-latency guarantee. Earlier field timings were 14.3 and 22.9 s. Machine load varied during the baseline.

| Photo | Baseline s | Run 1 s | Run 2 s | Run 3 s | Scale | Baseline Z / HD | Final Z / HD |
|---|---:|---:|---:|---:|---:|---|---|
| 225303 dark | 41.528 | 4.056 | 1.332 | 1.390 | 0.52 | 7.1871 / 3 | 8.0344–8.0348 / 5 |
| 225321 split | 100.0245 | 1.681 | 1.281 | 1.608 | 0.54 | 7.8705 / 2 | 7.7017 / 9 or 7.7633 / 1 |

All six recovered user 4829, machine 18671, timestamp minute 47027. The initial FFT estimates were 0.494 and 0.471. High-resolution inputs now probe the first FFT hint, 0.53, 0.54, 0.52, 0.62 and 0.624 before the ordinary search. Promising candidates get registration on 768, 896 and 1024 px windows with early exit. The short path also checks native rectifications and recomputes hints after rotation. Existing image size limits still apply.

## Final archive replay

All 13 originals ran through the upload or video service during concurrent regression testing. Six returned gated detections. The table uses wall seconds under contention, the returned pilot and candidate scale, and HD only for accepted results. On misses the scale describes a hypothesis. Additional lossless rotations are excluded from the count.

| File | Verdict | Seconds | Pilot Z | HD | Scale |
|---|---|---:|---:|---:|---:|
| 20261122_143704.mp4 | Miss | 41.188 | 4.1335 | — | 0.884616 |
| 20261122_154034.mp4 | Detected | 9.805 | 9.2292 | 0 | 2 |
| 20261122_154054.jpg | Detected | 3.854 | 9.2544 | 0 | 1.006055 |
| 20261128_140622.jpg | Detected | 4.379 | 8.9450 | 0 | 0.493971 |
| 20261128_141421.jpg | Miss | 50.861 | 4.8272 | — | 0.9375 |
| 20261128_225303.jpg | Detected | 10.818 | 8.0345 | 5 | 0.52 |
| 20261128_225321.jpg | Detected | 3.431 | 7.7017 | 9 | 0.54 |
| 20261128_225356.jpg | Miss | 45.653 | 4.5539 | — | 3 |
| 677b6140-feca-49ad-8ef0-193031a06d54.jpeg | Detected | 39.661 | 6.6802 | 20 | 0.9375 |
| c55a31fb-0702-4ccc-a939-b8e69592b482.jpeg | Miss | 84.676 | 4.9778 | — | 2.08 |
| casual_excel_portrait.jpeg | Miss | 62.940 | 4.6377 | — | 1.95 |
| WhatsApp Video 2026-11-22 at 11.36.53 PM.mp4 | Miss | 19.492 | 4.0471 | — | 2.55 |
| WhatsApp Video 2026-11-22 at 4.34.02 PM.mp4 | Miss | 4.639 | 4.2823 | — | 1.62 |

## Media-player diagnosis

The archived file opens upright at 4000×3000. No separate sideways file was present. The two additional inputs are clockwise rotations saved as PNG without EXIF. All six verdicts were misses with HD unavailable and reported applied rotation 0°. Failed rotation retries do not replace the original verdict.

| Input | Baseline Z | Final Z | Baseline scale | Final scale | Final wall s |
|---|---:|---:|---:|---:|---:|
| Original | 4.553876400 | 4.553876400 | 3 | 3 | 45.653 |
| +90° | 4.740084648 | 4.740084648 | 1.388888889 | 1.388888889 | 65.090 |
| +270° | 4.579996109 | 5.211336136 | 2.08 | 0.623623666 | 57.679 |

The detector now snaps near-standard ratios, preserves near-frontal 3:2, and estimates width from vertical span under strong yaw. The original now rectifies to 1920×1200. The detected lower edge extends below the active screen. Moving it up by 8.5–9.5% of the image height did not produce a valid rigid decode. A spectral peak alone cannot establish attribution.

## Glare and optical support

A regional Z of at least 5.5 activates rejection below 3.8. Retained regions use squared excess above 3.6 times visible support. When no strong lock exists, the original weak-signal weighting remains available. Applying rejection to weak peaks alone reduced fold Z to 4.6764 and 5.9414. The median regional axis excess selects suppression before decoding. Field logits and reliability-weighted regional logits compete on signed optical agreement before one piecewise ECC decision. Separate rigid and scale attempts retain their own gates.

| Input | Phase 11 fold Z | Final fold Z | In-band | Presence | Result |
|---|---:|---:|---:|---:|---|
| 141421 | 6.7388 | 6.332939 | 0.947416 | 0.826909 | Miss, lower pilot |
| c55a31fb | 7.1068 | 7.107891 | 1.110309 | 0.972519 | Miss |

Both folds exceeded the checkpoint thresholds for pilot (3.3), presence (0.222352) and in-band ratio (0.900778). Neither yielded an accepted codeword. The gate limits HD to 20 and requires additional soft support at HD 16–20. Public metrics cannot distinguish an ECC miss from a rejected high-HD candidate. Glare pollution alone is unproven. Neither archived case showed a strong regional lock in diagnostic runs.

## Verification

- The five new tests passed. The 1040×840 interior crop retained 37.9% at JPEG Q65. The 35° yaw with stripped orientation recovered with 90° correction. The 47.71 dB dark desktop recovered after 45% white clipping. Synthetic 4000×3000 decoding passed the 3.5 s CUDA limit.
- Zero detections across 25 unmarked controls. This is an observed sample, not a universal guarantee. The compressed controls simulate messaging compression with resizing and JPEG.
- The existing executable passed its layered overlay self-test at 1920×1200. No desktop agent changes or rebuild.
- Five SHA-256 digests were checked against the published Phase 11 values. The report omits individual hashes for the 18 ML modules, so their SHA-256 reference was Git HEAD with each working file’s existing line endings. No protected path was edited.
- **340/340 unique test IDs passed, 0 failed, 0 errors, 0 skipped.** The original verbose run recorded 223 passes before the execution environment disconnected. The remaining 117 passed in a second invocation (541.16 seconds, two warnings). The combined passing IDs exactly matched fresh pytest collection, including multiplicity. This covers 335 pre-existing tests in this checkout and five Phase 11.5 additions. The supplied baseline count was 332.
- Rechecked all 23 SHA-256 values after the final test. They matched the earlier verification byte for byte.
