# Phase 8A — StegaLight Desktop

StegaLight Desktop places a click-through optical watermark over each selected monitor in the active Windows desktop session. It defaults to the 512 px Broadcast period, 1.0× strength, and the Standard profile. The thin client uses Python, NumPy, Pillow, and Win32. The tray uses pystray, and the server supplies the neural residual as a 768 KiB little-endian float32 RGB tile. The default endpoint can run with PyTorch absent.

## Acceptance results

| Check | Result |
| --- | --- |
| Phone simulation and 1600×1200 JPEG | Exact user, machine ID, and timestamp on all six captures, with HD 0–1 against the limit of 4 |
| Clean-desktop PSNR at 1.0× strength | 38.81–42.59 dB across all six captures. Both strict PSNR tests pass |
| Per-pixel alpha and optical phase | Zero-delta pixels reproduce the desktop exactly. An isolated carrier with StegaEncoder's RGB direction stayed in phase at all 256 gray levels, at both scales and with both profiles |
| Native Windows window lifecycle | Passed on the ROG Strix at 1920×1200. Two bitmap updates, physical bounds, styles, click-through hit testing, foreground focus, and resource release verified |
| Endpoint thin-client import | Passed in a clean subprocess with PyTorch imports blocked |
| Offline cache and identity | Passed cache startup and fallback, rejection of another identity's cache and truncated data, persistent registration, and portal name rendering. Explicit local CPU generation also passed with the server unreachable |
| Tray | pystray 0.19.5 and six 1.17.0 installed in `.venv` from checksum-verified PyPI wheels. Menu callbacks passed with a simulated tray host. Windows denied the native tray backend's message-filter call in the restricted test process. CLI fallback kept the cached overlay active and shut it down cleanly |
| Phase 8 desktop tests | 33 passed, including four new first-harmonic cases and both former expected failures |
| Full regression suite | 286 passed in 12 min 22.93 s, with zero failures, expected failures, errors, or skips |
| Phase 1–3 protected files | 23 of 23 SHA-256 hashes match the baseline |

### Compositing and visual fidelity

Phase 8A.1 applies a 1.5× optical gain at the default 1.0× strength. With $p=\max(0,d_R,d_G,d_B)$ and $n=\max(0,-d_R,-d_G,-d_B)$, it uses $a=\min(p+n,0.25)$ and $P_c=\operatorname{clamp}(d_c+n,0,a)$. Each BGRA8 source channel satisfies $0\le P_c\le a$. Where the residual is zero, both $a$ and $P_c$ are zero, so SrcOver preserves the original desktop byte at every background level.

When the alpha cap is inactive, the normalized SrcOver change over a background channel $b$ is

$$
C_{\mathrm{out},c} - b
= d_c + \frac{n-p}{2} + a\left(\frac12-b\right).
$$

Alpha is even under carrier reversal, so its contribution cancels in the odd part. For an isolated sinusoid, it contributes only even harmonics and leaves the first harmonic independent of $b$. For the encoder's positive RGB direction $k$ and scalar carrier $s$, the first harmonic before byte quantization is $(k_c-\max(k)/2)s$. The calibrated Stealth multipliers are $(0.99,0.98,1.05)$ for RGB. They retain blue emphasis and keep red and green above half the blue amplitude for the frozen encoder. Both profiles passed the post-quantization first-harmonic test. Pixels carrying a nonzero residual can still change at the limits of black or white.

A separate sweep composited the full neural tile over all 256 solid gray levels. The emitted modulation had a positive projection onto the neural residual in every channel. Minimum PSNR was 38.675 and 38.857 dB for Standard at 1× and 2×, and 38.310 and 38.443 dB for Stealth.

The capture test used 1920×1080 source desktops, a perspective transform with lens-plane glare, and 1600×1200 JPEG with 4:2:0 subsampling and a 220,000-byte limit. It supplied the simulated glass corners to `POST /api/decode`. PSNR compares the clean source with the simulated DWM composite before the camera and compression effects. The Standard tile used alpha bytes from 0 to 9 at both scales. The previous uniform compositor used 13 everywhere.

| Source | Period | Previous PSNR | Clean PSNR | JPEG bytes | JPEG quality | HD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| White Excel/PDF-style sheet | 256 px | 31.41 dB | 38.81 dB | 215,521 | 91 | 0 |
| White Excel/PDF-style sheet | 512 px | 31.28 dB | 39.00 dB | 217,591 | 93 | 1 |
| Dark IDE | 256 px | 33.51 dB | 40.50 dB | 207,500 | 93 | 0 |
| Dark IDE | 512 px | 33.73 dB | 40.71 dB | 202,714 | 94 | 1 |
| VLC, Thor frame at 3 s | 256 px | 36.29 dB | 42.39 dB | 202,098 | 93 | 0 |
| VLC, Thor frame at 3 s | 512 px | 36.40 dB | 42.59 dB | 210,735 | 94 | 0 |

### Endpoint throughput and memory

Windows 11, Core i7-13650HX, Python 3.11.9, NumPy 2.4.6, Pillow 13.0.0. Each result uses 40 timed iterations after one warm-up. Composition includes residual resampling, channel gains, alpha calculation, quantization, and tiling to a contiguous BGRA surface. Resolutions above 1920×1200 were measured as NumPy buffers.

| Physical raster | 1× median / p95 | 2× median / p95 |
| --- | ---: | ---: |
| 1920×1200 | 4.71 / 5.01 ms | 15.27 / 16.57 ms |
| 2560×1440 | 4.88 / 5.15 ms | 15.53 / 16.66 ms |
| 3840×2160 | 8.05 / 8.69 ms | 22.40 / 33.62 ms |

Repeating an already-built tile into a 4K buffer took 8.90 ms p95 at 1× and 10.77 ms p95 at 2×. The full 2× composition p95 includes rebuilding and quantizing the 512 px tile.

At 1920×1200, copying an existing surface to the DIB and submitting it through Win32 took 1.89 ms median and 3.43 ms p95. The benchmark process used 29.62 MB working set at import, 54.03 MB with one active overlay, and 73.64 MB holding both polarity buffers. The raw DIB is 9.22 MB at 1920×1200 or 33.18 MB at 4K per monitor. Alternating polarity retains two extra raster buffers per monitor and schedules up to 60 updates per second without display synchronization. A camera exposure can average opposite polarities, so leave this mode off for forensic testing.

## Live ROG Strix walkthrough

1. Open PowerShell in the repository. Install the endpoint dependencies and run the 200 ms Win32 test.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r desktop_agent\requirements.txt
   .\.venv\Scripts\python.exe run_desktop_agent.py --self-test
   ```

2. Start the decoder server with the existing server environment.

   ```powershell
   .\.venv\Scripts\python.exe run_server.py --host 127.0.0.1 --port 8000
   ```

3. In a second PowerShell window, launch the agent. Omit `--machine` and `--display-name` to use the uppercase Windows hostname and current Windows username.

   ```powershell
   .\.venv\Scripts\python.exe run_desktop_agent.py --server http://127.0.0.1:8000 --user-id 4829 --strength 1.0 --tile-scale 2.0
   ```

   The agent covers all monitors by default. Use `--primary-only` for the laptop panel only. Set `--machine BLR-FIN-09` to use that explicit identity. A separate endpoint virtual environment can use `desktop_agent/requirements.txt` without the server's dependencies.

4. Wait for the console or tray to show **Active**. Open a white sheet in Excel, open a white PDF in your desktop viewer, and play a local clip in VLC. In VLC, check windowed mode and the normal fullscreen view. Try typing, dragging a cell selection, and scrolling with the overlay active. Use tray **Pause Protection** to compare the brightness, then resume and leave temporal polarity off.

5. Photograph the full laptop screen, including its edges. Forward the image through WhatsApp and upload the received JPEG at [the local forensic portal](http://127.0.0.1:8000/verify-leak). If the automatic outline misses the glass, adjust the four corners. Compare the decoded user ID, registered display name, hostname, and encoded minute with the running agent. The JPEG results above come from simulation. Live phone forwarding with the native overlay still needs an on-device capture.

6. To check the offline path, stop or disconnect the tile server after the agent shows **Active**. It keeps displaying the last valid tile and retries the server. The displayed payload retains its last successful minute until a fresh tile is available. Quit from the tray or press **Ctrl+C**. Use `--cli-only` in environments where the shell tray is unavailable.

## Endpoint behavior and deployment scope

- The tile rotates at the server's UTC minute boundary. The agent writes the last validated tile atomically to `%LOCALAPPDATA%\StegaLight\tile_cache.bin`. Cache identity includes server URL, user ID, and hostname. Use `--cache` to select a different path. Fresh offline installations require a cached tile or explicit `--offline-local`; local model generation requires a checkpoint and PyTorch on CPU.
- The decoder stores registered names in `artifacts/desktop_registry.sqlite3` by default. `STEGALIGHT_REGISTRY_PATH` changes the location. Registration is scoped to the decoded user and machine pair, and two different hostnames that produce the same machine ID for one user return HTTP 409. When a deployment accepts registration beyond the trusted loopback server, configure `STEGALIGHT_REGISTRY_TOKEN` on the server and endpoints and use HTTPS. The endpoint sends it as a bearer token.
- Windows DWM desktop applications share the selected monitor surface, including content displayed in a local Citrix client. Coverage depends on Windows presenting the content through the current desktop compositor. UAC and other secure desktops, other login sessions, and surfaces that bypass DWM are outside the overlay's reach. An app-only screen capture may omit the overlay. The user can pause or exit the process, and this watermark is for forensic attribution.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -v
$manifest = Get-Content artifacts\phase75-protected-before.json -Raw | ConvertFrom-Json
$manifest | Where-Object { (Get-FileHash -LiteralPath $_.Path -Algorithm SHA256).Hash -ne $_.Hash }
```

The restricted Windows test process ran `artifacts/phase5-socketless.py -v` with the project interpreter because the sandbox blocks the loopback sockets used by FastAPI's in-process test client. The runner changes the test process's asyncio wake-up implementation. The Phase 8A.1 run is recorded in `artifacts/phase8a1-full.log` and `artifacts/phase8a1-full.xml`.

Win32 references include [premultiplied source-over](https://learn.microsoft.com/windows/win32/api/wingdi/ns-wingdi-blendfunction), [layered window updates](https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-updatelayeredwindow), and [per-monitor DPI awareness](https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-setprocessdpiawarenesscontext).
