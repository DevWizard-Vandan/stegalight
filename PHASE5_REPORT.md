# StegaLight Phase 5

Phase 5 adds a faster forensic decoder, a lower-contrast browser overlay, and automatic monitor cropping. The existing visible QR OptiBridge workflow remains available.

## Decode performance

| Check | Phase 4 | Phase 5 |
| --- | ---: | ---: |
| Same synthetic 0.74× scaled dark dashboard, JPEG Q60, median warmed decode | 4.875 s | 0.924 s |
| Nine Phase 4 integration tests | 742.43 s in the reported PowerShell run | 33.41 s summed test time in the verification run |
| Confirmed phone photo with manual crop | 30.329 s | Awaiting a repeat with Phase 5 |

The paired synthetic comparison used the same image, checkpoint, and RTX 4050 Laptop GPU. Three runs replayed the Phase 4 sequential scale loop. Five runs used the Phase 5 scheduler. Both recovered the correct payload with Hamming distance 0. The paired improvement was **5.3×**. The Phase 4 integration timing comparison includes different execution environments. The combined Phase 4 and Phase 5 pytest run took **64.19 s** with 14 passing tests.

The median FFT hint took **14.8 ms**. It finds the watermark's radial frequency band after suppressing energy in color directions orthogonal to the model. The scheduler tries fast, bounded decoding across candidate scales, then limited pilot registration and deep recovery for the strongest candidates. Fast acceptance uses the frozen model's presence, pilot, and energy gates, RS and CRC8, and the Hamming-distance cap of 20. Unmarked checks returned **0 detections in 40 synthetic images** across the two test files. Difficult marked images can still enter the slower recovery path.

## Overlay profile at 1.0×

| Dashboard | RGB gain | PSNR | Raw Hamming distance on crop, PNG / JPEG Q60 |
| --- | --- | ---: | ---: |
| Dark | 0.55 / 0.50 / 1.15 | 44.74 dB | 0 / 3 |
| Light | 1.15 / 1.15 / 1.15 | 41.94 dB | 0 / 0 |

Both dashboard crops recovered the exact payload. Dark mode reduces red and green modulation while preserving the blue gain. The live CSS overlay and canvas export share the same channel gains and layer quantization. The SDK accepts `auto`, `light`, and `dark` themes, and the dashboard strength slider runs from `0.4×` to `4.0×`. PSNR measures pixel distortion. Sight tests at 1.0× on the actual display remain pending.

## Automatic monitor crop

Select or drop a photo at `/verify-leak` to begin decoding. The service screens the full frame first. If needed, OpenCV proposes a display boundary using bright and dark regions and closed edges, and the decoder tests the rectified image. If that crop fails to yield a payload, the service can still run targeted recovery on the full image.

The API reports `crop_mode` as `full_frame`, `auto_screen`, or `manual`, and returns `auto_quad` in normalized TL, TR, BR, BL order when it finds a candidate. The portal draws that outline and offers **Adjust detected corners** to start manual adjustment from the proposal. Tilted dark and light synthetic room photos both recovered the exact payload through `auto_screen` in about **1.54 s** and **1.58 s**, respectively.

## Visible QR OptiBridge

Open `/optibridge`, generate the visible QR packet burst, and use the receiver simulation or upload photographs or a short video of the packet cycle. The regression suite verifies out-of-order packet recovery, duplicate handling, missing packets, CRC rejection, and the video receiver. The requested covert transfer mode was omitted.

## Verify on Windows

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase4.py tests/test_phase5.py -v
.\.venv\Scripts\python.exe run_server.py --host 0.0.0.0 --port 8000
```

The automated API checks ran in process because this execution environment restricted local sockets. A fresh phone photo of the live browser overlay is needed to measure the Phase 5 hardware result against the reported 30.329-second Phase 4 baseline.

The Phase 3 checkpoint SHA-256 is `f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6`. The Phase 3 benchmark's recorded implementation digest is checked by the regression suite. `git diff --stat -- steganet_ml core_crypto_ecc` is empty, and the repository has no initial commit, so that command alone provides no baseline for untracked sources.
