# StegaLight Phase 6

Phase 6 updates the default watermark gains, tightens the automatic crop around display glass, and adds a visible file-transfer mode to OptiBridge. Test C2, the reported ROG Strix light-mode success at Phase 5 strength 1.5×, provided the starting point for the light profile.

## Watermark calibration

| Default 1.0× profile | Red gain | Green gain | Blue gain | Dashboard base |
| --- | ---: | ---: | ---: | --- |
| Light | 1.80 | 1.80 | 1.80 | Light slate |
| Dark | 1.10 | 1.00 | 2.15 | `#17202b` |

The slider spans 0.5–4.0× and displays the resulting RGB gains. The live CSS layers and exported canvas apply the same profile and quantization. The prior `phase5` profile is still available through the SDK for comparison. The decoder also tries the reciprocal of 0.74 as a fixed scale because rounding to the neighboring anchor missed both lower-gain synthetic captures.

| Synthetic dashboard at 1.0× | Pre-capture PSNR | Hamming distance after 0.74× resize and JPEG Q60 | Median decoder time |
| --- | ---: | ---: | ---: |
| Light | 38.16 dB | 0 | 410 ms |
| Dark | 39.49 dB | 0 | 155 ms |

Both themes recovered the exact payload on the RTX 4050 Laptop GPU. The timing uses three warmed decodes per theme. Fresh screen photographs are needed to validate 1.0× recovery, visibility by eye, and timing on the physical display.

## Display glass crop

The detector rectifies the outer lid provisionally into a 400×250 grayscale preview. It fits brightness transitions across independent strips near all four edges. The bottom search covers 18% of the preview, and the side and top searches cover 8%. The detector maps supported transitions to image coordinates and snaps close estimates to 16:9 or 16:10. The portal continues to offer manual adjustment when a photo is difficult.

Both tilted room fixtures with a 14% bottom chin used automatic cropping and recovered the exact watermark. The detector selected a 1,024×640 rectification target in both fixtures. On the 1,460×1,060 benchmark photos, the maximum vertical error of the two bottom corners dropped from 112.3 px to 0.8 px. End-to-end decode measured 1.12 s for light and 0.88 s for dark in that run.

## OptiBridge Pro

Select **OptiBridge Pro · Authorized Diode Stream** on `/optibridge`. Enter text or choose a file up to 4,096 bytes, select the authorization checkbox, and start the visible transfer. The transmitter displays the session ID, filename, byte size, SHA-256 digest, and payload rate. The receiver accepts image uploads and MP4/WebM recordings, and can scan directly from a camera on a secure page after permission is granted. The live scan reports shard progress and rate, then releases the recovered file and a downloadable JSON receipt once the digest matches. Transmitter and receiver can run on separate instances because the visible packets carry all reconstruction metadata.

Each frame carries up to three 128-byte shards on R, G, and B QR planes. The transmitter sends systematic shards and `ceil(0.4 × N)` repair shards, where `N` is the systematic shard count. The Cauchy Reed–Solomon erasure matrix can recover any missing shards within that total repair budget. Packet CRC32 filters bad reads. The final SHA-256 compares the reconstructed bytes to the digest in the transfer record. The original visible QR mode remains the default and retains its existing API.

| Check | Result |
| --- | --- |
| 512-byte JSON | Recovered byte-for-byte after dropping a complete frame that held 2 of 5 systematic shards |
| 4,096-byte binary | Recovered byte-for-byte after dropping four complete frames that held 12 of 33 systematic shards |
| Compressed MP4 | Recovered the exact 1,536 bytes in each of five synthetic recordings after dropping the first systematic frame. Recovery rate was 18.43 kbps across the recorded acquisition span |
| Live receiver | Reported partial progress and then delivered a verified file over its in-process WebSocket test |
| 4,096-byte playback estimate | 16 frames per cycle, 12.29 kbps at 6 FPS, 30.72 kbps at 15 FPS |

The playback estimates include the repair frames. In a separate processing benchmark, recovery from rendered images took 93 ms for 512 bytes and 518 ms for 4,096 bytes with the same scheduled erasures. These times measure local decoding. Camera throughput depends on how well and how often the receiver reads the symbols. The operator checkbox records an affirmative action in the interface, and the digest confirms file integrity against the advertised value. Hardware isolation and third-party certification have not been validated.

## Verify in Windows PowerShell

Run the API regression tests and start the application from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase4.py tests/test_phase5.py tests/test_phase6.py -v
.\.venv\Scripts\python.exe run_server.py --host 0.0.0.0 --port 8000
```

On the laptop, open [Project Helios](http://127.0.0.1:8000/demo-screen). At 1.0×, capture a phone photo in each theme. On the phone, open the laptop's LAN address with `/verify-leak` and select the original photo. Compare the auto outline with the display glass and record the verdict, Hamming distance, and processing time. On a LAN HTTP page, upload frames or a recording for OptiBridge Pro. The live browser camera requires a secure origin.

For live camera testing on Wi-Fi, serve the receiver over HTTPS with a certificate trusted by the phone and valid for the address used in its browser.

```powershell
.\.venv\Scripts\python.exe -m uvicorn decoder_api.app:app --host 0.0.0.0 --port 8443 --ssl-certfile .\cert.pem --ssl-keyfile .\key.pem
```

The full regression suite passed **219 tests** in 169.13 seconds, including 197 Phase 1–3 tests and zero detections across the 40 Phase 4/5 unmarked images. The automated HTTP and WebSocket tests ran in process because the execution environment restricts local sockets. The frozen Phase 3 checkpoint and its benchmark artifact retained their original hashes. All 23 protected source and artifact files matched the before-and-after SHA-256 manifest.
