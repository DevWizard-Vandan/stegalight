# StegaLight Phase 4

StegaLight now serves a live browser watermark, a forensic upload portal, and an OptiBridge demo with visible QR packets. The application starts from the repository with no Node build step.

## Start the server

```powershell
.\.venv\Scripts\python.exe run_server.py
```

Open [the command center](http://127.0.0.1:8000/) on the laptop. For a phone on the same Wi-Fi, start the server with this command instead.

```powershell
.\.venv\Scripts\python.exe run_server.py --host 0.0.0.0 --port 8000
```

The checked-in dependency lists include FastAPI, Uvicorn Standard, python-multipart and httpx. The frozen model is read from `artifacts/steganet_phase3.pt` at startup.

## Architecture

| Component | Behavior |
| --- | --- |
| `web_sdk/stegalight-sdk.js` | Fetches interleaved little-endian RGB float32 tiles. Two fixed, click-through canvases repeat the tile at native physical pixel density. The canvases follow viewport and DPR changes. The SDK supports identity edits, minute rotation, strength, visibility, 60 Hz-targeted polarity alternation, amplified previews, and deterministic opaque-canvas exports. |
| `decoder_api/service.py` | Loads the format-5 checkpoint once per app instance, selects CUDA or CPU, and caches encoded tiles by employee, machine and packed minute. Uploads are EXIF-oriented before optional perspective rectification. The decoder tries bounded, centered windows across five candidate scales and stops at the first accepted Phase 3 result. |
| `decoder_api/app.py` | Serves the four pages, SDK, tile formats, inference endpoints, and checkpoint health. |
| `decoder_api/static/demo.js` | The Project Helios simulation rasterizes the dashboard SVG, composites the live tile, and optionally retains the center 75% of each axis and encodes JPEG Q60 before upload. |
| `decoder_api/optibridge.py` | OptiBridge uses visibly marked QR packets. It recovers sequenced chunks from photos or short MP4/WebM clips, deduplicates repeat packets, reports gaps, and checks a whole-message CRC16 before releasing the recovered text and hex. |

### Tile and decision details

- `GET /api/tile` accepts `user_id`, `machine_name` and an optional wrapped `timestamp_min`. The default PNG stores `128 + round(255 × residual)` per channel. `format=json` includes base64-encoded lossless float32 bytes and encoder PSNR. `format=f32` sends the same bytes directly.
- The SDK uses `g = 1.5 × strength`, with `p = clamp(g max(Δ, 0), 0, 1)` and `n = clamp(g max(−Δ, 0), 0, 1)`. Before output quantization, compositing is `(b + (1 − b)p)(1 − n)`. The dashboard strength labels refer to encoder tile peaks before the compositor gain. On an extreme background, only one sign modulates a given channel. The photographic effect of temporal alternation depends on display refresh and camera exposure.
- `POST /api/decode` accepts a multipart `file` and optional JSON form fields `quad_points` and `target_size`. Quad order is top-left, top-right, bottom-right, bottom-left, with normalized coordinates in the EXIF-oriented photograph. Target size is `[width, height]` in physical pixels. The reported scale is the outer image resampling factor. The Phase 3 decoder can also compensate for geometry within a level.
- Inference uses the existing Phase 3 presence, pilot and energy gates, soft correlation checks, RS/CRC8, and the outer `HD ≤ 20` cap. The heatmap shows an aligned diagnostic field from a representative rectified tile. The confidence field reflects mean model bit confidence. The wrapped timestamp resolves to the nearest cycle and is displayed in IST.
- The command center shows the Phase 3 metrics with their original cohorts. Minimum clean PSNR was **40.057 dB**. Severe holdout predicted recovery was **90%**. The **95%** figure was the main-cohort oracle result at severity 1.0. The multi-tile holdout measured **0 false positives in 50 unmarked captures** and **0 wrong accepts in 200 marked captures**.

Checkpoint SHA256

```text
f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6
```

## Laptop and smartphone walkthrough

1. Start with the LAN command. Run `ipconfig` on the laptop and note the IPv4 address of the Wi-Fi adapter. Open `http://<laptop-ip>:8000/verify-leak` on the phone while it is on the same Wi-Fi.
2. On the laptop, open [Project Helios](http://127.0.0.1:8000/demo-screen). Select **#4829 Rohan S.** and **BLR-FIN-09**, and wait for **Optical tile ready**. Keep the overlay on and temporal inversion off for the first trial.
3. Run **Simulate & Verify WhatsApp Leak** with the JPEG option checked. Look for **LEAK CONFIRMED**, the expected employee and machine, and the diagnostic heatmap. Repeat after switching the dashboard theme. The simulation also offers a download of the exact uploaded image.
4. Set the strength to **4.0×** for the first camera capture. Collapse the dock. On the phone, fill most of the camera frame with the laptop display, keep all four screen corners in view, and capture a focused photo. Upload the original through the phone’s verification page.
5. If the bezel or desk occupies much of the photo, enable **Manual 4-corner screen crop**, drag the labeled handles onto the display corners, and decode again. Verify the employee and machine in the verdict. Once this works, repeat with a JPEG forwarded and saved through WhatsApp and then try lower strengths. Use an overlay-off photo as your unmarked control.
6. Open [OptiBridge](http://127.0.0.1:8000/optibridge) to test visible packets. Click **Generate Simulated Optical Burst & Test Receiver**, or play the sample at 4 FPS and film several packet cycles. Upload the video in the Receiver tab and check the recovered packet count and **MESSAGE VERIFIED**.

The handset walkthrough requires a real camera and display. Browser or smartphone exposure, distance, glare, and compression can affect detection.
