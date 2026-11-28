# Phase 10 optical verification

The adaptive Windows agent and full-display decoder recovered the exact payload in simulated dark and split-screen camera captures. The detector recovered a more accurate glass outline on the original ROG Strix photo. Its attribution remains unverified.

## Original phone capture

The input was `artifacts/real_captures/20261128_141421.jpg`, EXIF-oriented to 4000 × 3000. Its SHA-256 is `3e9fca7e92de723e38a0aaab4498e8f0ba62980d4c51c45c77cb66038badca0b`.

The pre-change upload reproduced 99.2111% presence, Pilot Z 4.827197, and no attribution. In this checkout, `detect_screen_quad` returned a candidate. The top-right corner followed an interior edge at normalized y = 0.125947. The full-frame result outranked the rectified attempts, so the verdict's rectified size was empty. The dark-glass edge fit moved the top-right point to y = 0.100760, about 76 source pixels higher, and recovered the 1920 × 1200 raster for full-display decoding.

| Processing path | Tiles or equivalent area | Pilot Z | In-band ratio | HD | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Original upload, full-frame fallback | — | 4.827197 | 1.031473 | — | No payload |
| Pre-change diagnostic, manual 512 × 512 center | 4 | 3.309828 | 0.958675 | — | No payload |
| Pre-change diagnostic, manual 1.00× with hard glare mask | 28 complete blocks | 4.287980 | 1.096874 | — | No payload |
| Corrected outline, native 512 × 512 center | 4 | 3.509744 | 0.901891 | — | No payload |
| Corrected outline, native full fold at 1.00× | 40 blocks, 35.156 equivalents | 3.699383 | 1.364816 | — | No payload |
| Production full fold, optically selected 1.0200× | 40 blocks, 36.577 equivalents | 4.038808 | 1.234423 | — | No payload |
| Manual sweep peak at 1.04× | 40 blocks, 38.010 equivalents | 5.308002 | 0.919823 | — | No payload |

At identical native geometry the full fold raised Pilot Z by **0.457 dB** over the center crop. The production pose raised it by **1.220 dB** over that crop and came in **1.549 dB below** the original service's full-frame fallback. The pre-change manual full-block diagnostic raised Pilot Z by **2.249 dB** over its own center. All dB values in this comparison use `20 log10(Z_full / Z_center)` or the stated alternative baseline. Pilot Z is a standardized correlation score. A calibrated physical SNR measurement would also require the underlying optical signal and noise levels.

The fixed-geometry sweep at 0.96, 0.98, 0.99, 1.00, 1.01, 1.02, and 1.04× and two anisotropic offsets produced no valid codeword. The automatic upload kept the no-attribution verdict. Its `display_fold` telemetry records the attempted full-monitor geometry even when a legacy fallback has stronger evidence. HD is absent because the gate never certified a payload from this photo.

## Controlled camera verification

The synthetic positives used the Windows premultiplied source-over simulation, a 1920 × 1200 desktop, perspective tilt, a central glare patch, camera noise, and quality 89 JPEG with 4:2:0 chroma subsampling. The negative cohort included 20 high-resolution dark, mixed, and white displays with varying glare, text, and JPEG quality. Full folding accepted **0 of 20**.

| Desktop | Left PSNR | Right PSNR | Four-tile Pilot Z | Full Pilot Z | Pilot Z gain | HD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Solid #0b1016 | 47.73 dB | 47.70 dB | 3.0652 | 8.8388 | 9.20 dB | 1 |
| #0b1016 IDE and white spreadsheet | 47.63 dB | 39.76 dB | 3.4716 | 9.5558 | 8.79 dB | 0 |

Both four-tile crops produced no payload. Both full folds returned the same encoded identity, machine, and minute. A separate pure-white render measured 39.67–39.69 dB. A stronger-glare upload smoke test exercised the real service entry points and returned the exact payload in manual mode at HD 0 and in automatic mode at HD 4.

A synthetic spreadsheet measured 39.80 dB before the camera transform. The auto and manual upload paths recovered its exact payload at HD 0 from a 1600 × 1200, 190,664-byte JPEG in a simulated WhatsApp forwarding budget. The automatic path used the full-display fold.

The 1920 × 1200 footprint contains 28 complete blocks and 12 partial blocks, or 35.15625 tile equivalents. Independent, equally noisy observations and exact phase alignment would yield `10 log10(35.15625 / 4) = 9.439 dB` over four tiles. Masking, shared camera artifacts, and phase error change the measured gain.

## Desktop and decoder implementation

- The decoder fits the display quadrilateral, uses a bounded six-parameter optical refinement, then denoises the valid blocks in batches and folds their weighted contributions modulo 256. One frozen-model phase alignment and one gated RS/CRC8 decision serve the selected pose. The decision keeps the existing HD cap of 20 and the existing soft support requirements. Keyed deployments still authenticate the recovered tenant payload at the API boundary.
- The Windows default is `adaptive`, `1×` tile scale, and strength `1.0`. The smooth luminance curve uses the optical amplitude of `dark-stealth` at strength **0.54** on dark surfaces and **0.89** of `standard` on bright surfaces. The bright gain was calibrated to clear the 39.5 dB white-floor test. The three fixed profiles and `2×` remain selectable.
- A shared 4 × 4 Bayer threshold for alpha and each premultiplied color channel preserves monotonicity, so `0 ≤ P_c ≤ alpha ≤ 255`. It also maps zero to zero at every threshold. For constant fractional byte value `f`, averaging the 16 thresholds approximates `f` within 1/32 byte. The carrier test measured lower in-band quantization error at the adaptive dark amplitude and recovered the fundamental of a sub-half-byte input that rounded to zero. This result applies to the tested carrier and compositing path.
- The sampler downsizes directly into a 32 × 18 memory bitmap, blurs the luminance before returning it, and clears the temporary bitmap. It runs off the overlay message loop at most every two seconds. It checks the input desktop before and after capture and uses the dark coefficient when sampling is unavailable. The luminance grid stays in process memory. [Microsoft StretchBlt documentation](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-stretchblt) · [Microsoft OpenInputDesktop documentation](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-openinputdesktop)

## Hardware limits and validation

| Check | Observed result |
| --- | --- |
| Windows luminance capture, 1920 × 1200 | 18.25 ms median over six calls. The capture worker keeps the message loop free during the call. |
| RTX 4050, 40-block denoising and accumulation | Approximately 150–160 ms on warmed runs. The requested 80 ms target was missed. |
| Windows secure desktop | Tests exercised simulated access denial and overlay recovery. Physical Win+L and UAC testing remains open. |
| Rebuilt `dist/StegaLightAgent.exe` | 28.48 MB, archive scanned for PyTorch and server dependencies, native `--self-test` exit 0 on 1920 × 1200. |
| Phase 1–3 preservation | All 23 SHA-256 checks matched the pre-existing manifest. |
| Full regression suite | 321 passed, 0 failed, 0 skipped. All security audit patches passed. |

Fresh hardware testing of perceptual invisibility and WhatsApp survival for the adaptive default remains open.

The final suite ran with `python -m pytest -v` and the existing socketless asyncio test shim for the restricted Windows environment. Its output and JUnit results are in `artifacts/phase10-final.log` and `artifacts/phase10-final.xml`. The Phase 4 and Phase 5 unmarked photo cohorts each returned 0 of 20 false positives.

The verified executable SHA-256 is `db74709390521d51f271df863195092cf1cacba671b56bb435dc071adf079fd8`.

Run the tests and verify the protected hashes from the project root.

```powershell
.\.venv\Scripts\python.exe -m pytest -v
$manifest = Get-Content -Raw artifacts/phase75-protected-before.json | ConvertFrom-Json
$manifest | Where-Object { (Get-FileHash -LiteralPath $_.Path -Algorithm SHA256).Hash -ne $_.Hash }
```
