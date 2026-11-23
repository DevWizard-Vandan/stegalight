# StegaLight Phase 7

Phase 7 adds content-adaptive video watermarking, a cinema mastering preview, and temporal forensic analysis for MP4, MOV, and WebM. The three cinema identities are demo registry entries.

The supplied Phase 6 screenshot records a separate physical still-photo result on the ROG Strix. At 1.0× Dark Mode, the uncropped phone photo recovered ID 4829 with Hamming distance 0 and a processing time of 817.8 ms. The Phase 7 video benchmarks below use simulated screen photography.

## Mastering quality and recovery

| Clip and strength | Pre-compression PSNR | SSIM | Mean ΔE76 | Simulated camera recovery |
| --- | ---: | ---: | ---: | --- |
| Original night flyover, 0.38× | 52.55 dB | 0.99947 | 0.192 | Exact theatre ID, Hamming distance 3 |
| Local Thor clip, 0.38× | 54.73 dB | 0.99951 | 0.129 | Miss |
| Local Thor clip, 0.65× | 49.69 dB | 0.99817 | 0.325 | Miss |
| Local Thor clip, 1.2× | 44.59 dB | 0.99503 | 0.524 | Exact theatre ID, Hamming distance 0 |

The table compares the original and marked first frame before camera simulation and H.264 compression. Peak change on dark, flat pixels in the studio fixture was one 8-bit code value. The local clip test used the first three seconds of the provided 4K BT.709 source, resized to 960×540 for the demo export. The successful calibration capture used automatic cropping and 24 frames, of which 23 were motion-aligned.

The spatial mask combines normalized luminance and local RMS activity. The live WebGL preview shows sampled quality measurements. Server export computes full-frame Gaussian SSIM, ΔE76, and the dark-flat peak on its reference frame. These are objective image comparisons. Visibility on a mastering display, in a theatre, and under a range of viewing conditions requires separate observation.

The HDR helpers implement the ST 2084 inverse and forward PQ transfer, support full-range 10-bit and 12-bit RGB code values, and preserve the supplied RGB space. Both quantized test paths meet the 48 dB PQ-code-space floor. The browser demo exports SDR H.264. Dynamic Dolby Vision and HDR10+ metadata, HDR mastering exports, and DCP authoring remain unvalidated. [ITU-R BT.2100-3](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I%21%21PDF-E.pdf)

## Temporal recovery

| Check | Middle frame | Accumulated result |
| --- | --- | --- |
| 24-frame studio fixture, H.264 with tilt, shake, and glare | Miss, pilot Z 3.72 | Exact demo theatre payload, pilot Z 8.84, Hamming distance 3 |
| Motion and crop | Native-frame probe | Auto crop and 23 motion-aligned frames |
| Measured pilot SNR gain | Median single-frame matched-pilot SNR reference | +6.23 dB for the studio fixture and +5.16 dB for the successful local clip |

The decoder samples up to 24 frames from the first 12 seconds. It checks the middle frame for a strong still watermark. For weaker captures, it estimates a shared view of the display, aligns frame motion around the screen boundary, and searches scale on the stabilized average. It folds per-frame denoised tiles and orthogonal-color references at a shared pose, then uses the frozen model's presence, pilot, and energy gates, Reed-Solomon decoding, CRC8, and Hamming limit of 20. The in-band diagnostic compares correlation power at the same estimated phase to the spread of off-phase correlations. Correlated content, codecs, and alignment errors affect the observed gain.

The API returns the verdict, labelled demo identity, selected crop, frame counts, pilot statistics, first frame preview, and a temporal heatmap. Eight unmarked moving H.264 clips returned zero detections. Separate smoke checks opened an unmarked MOV and an unmarked WebM through the upload API and returned negative verdicts. These results cover the tested clips.

## Laptop and phone walkthrough

Start the app from the repository root with FFmpeg and FFprobe on `PATH`.

```powershell
.\.venv\Scripts\python.exe run_server.py --host 0.0.0.0 --port 8000
```

1. Open [Cinema mastering](http://127.0.0.1:8000/cinema-demo). Play the built-in flyover or choose a local SDR clip. Select the demo theatre, OTT, or VFX identity.
2. Use **Inspect JND mask** to see where the spatial mask allocates watermark gain. Return to normal playback before photographing the display.
3. Use **Export 3-second MP4 & trace** to test the simulated camera path. The export is silent. The panel shows the pre-compression quality sample and offers the generated MP4.
4. For a physical trial, record 4–5 seconds of the display and upload the original clip to `/verify-leak` on the laptop's LAN address. Keep the display boundary visible. The same portal retains manual four-corner correction anchored to the first frame.

The hardware video capture remains pending. Start with the built-in scene to compare with the studio benchmark, and use the calibration preset when testing the supplied local clip against the verified recipe.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The full suite passed **224 tests** in 233.03 seconds. That includes all 219 prior regressions and five Phase 7 tests. The automated API checks ran in process because this execution session restricts local sockets. SHA-256 matched for all 23 protected sources and Phase 3 artifacts, including the frozen checkpoint and benchmark JSON.

## Phase 7.5 fullscreen capture

Open [Cinema mastering](http://127.0.0.1:8000/cinema-demo) and choose the local SDR clip or the reference flyover. Select the theatre identity and **OTT Hybrid (Photo + Video) · 42.5 dB** for the first phone trial. Choose **Fullscreen Cinema Mode** or press **F**. The canvas covers the display and draws one watermark sample per device pixel. **Fill viewport** crops to cover by default. Clearing it preserves the picture aspect ratio and composites the watermark into the resulting letterbox canvas. Fullscreen clears **Inspect JND mask**. The preview warning appears whenever that inspection overlay is enabled.

Record 4–5 seconds in landscape and leave the display boundary visible for automatic screen detection. Press **Esc** to return to the page. Upload the original video to `/verify-leak` with manual corners unchecked. For a still trial, keep the Hybrid profile and upload the original JPEG to the same portal. Use **Export 3-second MP4 & trace** to exercise the simulated path from the same preset before a phone trial.

### SDR profile calibration

| Profile | Target | Intended capture |
| --- | ---: | --- |
| Studio Video | 46.0 dB | Video with several aligned frames |
| OTT Hybrid (default) | 42.5 dB | Video or a cropped still |
| High-Margin Calibration | 39.5 dB | Glare, distance, or stronger compression |

The original JND estimator still computes a mask from luminance and local texture. The target-PSNR path applies a monotone 1.65 power to emphasize texture and suppress visible perturbations on flat shadows. It normalizes with a 0.25 RMS floor, fits the gain to the signed residual, and calibrates against the clipped, ordered-dithered 8-bit output. The WebGL implementation estimates the gain from stratified samples. These presets apply to SDR playback and export.

| Four-shot dark fixture | Output PSNR | SSIM | Mean ΔE76 | Recovery |
| --- | ---: | ---: | ---: | --- |
| Studio | 45.98–45.99 dB | 0.99627–0.99715 | 0.309–0.341 | Exact theatre ID from H.264 |
| Hybrid | 42.496–42.498 dB | 0.99265–0.99441 | 0.459–0.505 | Exact theatre ID from H.264 and a cropped Q60 JPEG |

These quality measurements sample one pre-compression frame from each shot. The video fixture combines three hard cuts, random per-frame displacement up to ±4 pixels, perspective tilt, glare, and H.264. The cropped Q60 JPEG fixture uses a rendered marked frame.

### Video registration and search

The framed path tracks the bezel and surrounding pixels, with a narrow, consistently dark border eligible for alignment. The close-up path tracks bounded inter-frame translation and rejects motion estimates at hard cuts. The decoder compares each folded field to a leave-one-out reference within ±4 pixels, estimates the subpixel peak, and downweights discordant or glare-brightened frames. It checks optical evidence against rigid pooling before applying the original payload gates to the selected pooled field. The radial scale hint and native-scale probes precede bounded pose registration on the best-supported candidates.

| Capture on the RTX 4050 Laptop GPU | Decoder time | Result |
| --- | ---: | --- |
| Reported Phase 7 handheld, windowed movie | 28.7 s | Missed |
| Four-shot Studio fixture | 5.52 s first, 3.60 s repeat | Exact payload, HD 1 |
| Four-shot Hybrid fixture | 3.66–3.93 s | Exact payload, HD 1 |
| Local *Thor Arrives In Wakanda*, Studio, simulated camera | 4.20 s | Missed at 45.98 dB output PSNR |
| Local *Thor Arrives In Wakanda*, Hybrid, simulated camera | 4.80–4.99 s first, 3.62–3.81 s repeat | Exact payload, HD 5 at 42.49 dB output PSNR |

The four-shot fixture gained 6.17 dB of matched-pilot SNR at Studio and 3.91 dB at Hybrid. The local-clip simulation used the first three seconds. Timings cover decoding only. The prior handheld result used a different capture. A new physical fullscreen recording is needed to measure the improvement on the phone and laptop together and to verify phone recovery at both profiles.

### Phase 7.5 regression results

The complete suite passed **228/228 tests** in **219.73 seconds**. It includes all 224 existing regressions. There were zero detections in the eight existing unmarked videos and the new multi-cut MP4, MOV, and WebM uploads. All **23 protected SHA-256 hashes** matched the pre-change snapshot. The headless Chromium smoke check rendered the Hybrid preview at 42.9 dB on its input fixture and verified the 2× device-pixel canvas and cleared mask state under a simulated fullscreen event.

Run the suite from normal Windows PowerShell with:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The verification session ran that suite in process using the existing socketless pytest runner because of its Windows loopback restriction.

## Phase 7.6 browser emission and phone replay

### Browser audit before production changes

The Chromium harness used the production cinema scripts and bytes returned by the FastAPI tile endpoint for theatre 1024, machine PVR-MUM-IMAX4 and timestamp 23014. It captured marked and zero-gain PNGs within one draw callback on the same deterministic flyover frame. FastAPI responses were delivered to the browser fixture in process because Chromium loopback access was restricted. The fullscreen test simulated the browser state and 2× device pixel ratio.

| Hybrid browser view | Raster | Normal | Y flip | X flip | 180° | Period X/Y | PSNR | Pilot Z | HD |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Windowed | 960 × 540 | 0.592253 | 0.038201 | 0.063894 | −0.017744 | 256 / 256 px | 42.61985 dB | 9.18240 | 0 |
| Simulated fullscreen, 2× DPR | 960 × 540 | 0.592253 | 0.038201 | 0.063894 | −0.017744 | 256 / 256 px | 42.61985 dB | 9.18240 | 0 |

The expected signed carrier orientation and pixel period survived the WebGL render. The texture upload, Y conversion, channel order and established SDR mask were retained. A separate regression uses a smooth asymmetric RGB raster to check the emission itself at Hybrid and Studio, with 960 × 540 windowed output and 1000 × 562 simulated fullscreen output. The textured flyover also recovered the correct payload in all four cases, with raw Hamming distances of 0 and 3 in the windowed Hybrid and Studio cases, and 2 and 7 at the larger fullscreen raster.

### Physical ROG Strix replay

Both original phone files recovered theatre 1024, machine PVR-MUM-IMAX4 and timestamp 37953 (15:39 IST on 22 November 2026). The same media bytes were used before and after. The manual comparison used independently selected active-glass corners and a 1024 × 640 rectified raster. Estimated periods refer to the decoder's selected working plane, so they vary with the crop and rectification.

| Capture and crop | Before Z / verdict | After Z / verdict | After scale / period | Before → after sampled / registered / pooled | Before → after processing |
| --- | --- | --- | --- | --- | --- |
| 154054 JPG automatic | 4.0920 / miss | 8.8723 / exact, HD 2 | 1.92950× / 132.68 px | — | 2.36 → 8.02 s |
| 154054 JPG manual | 4.4185 / miss | 8.7527 / exact, HD 2 | 1.90891× / 134.11 px | — | 5.88 → 0.35 s |
| 154034 MP4 automatic | 3.7751 / miss | 9.5332 / exact, HD 0 | 2.00000× / 128.00 px | 24 / 0 / 0 → 24 / 23 / 24 | 2.29 → 11.28 s |
| 154034 MP4 manual | 4.5104 / miss | 9.1985 / exact, HD 0 | 1.86493× / 137.27 px | 24 / 23 / 0 → 24 / 23 / 24 | 3.41 → 6.55 s |

Times are individual measurements, including failed stage probes. The automatic video crop retains part of the lower lid on this clip. Its replay falls above the earlier four-second latency goal.

The in-band ratios changed from 1.00645 to 1.64690 for automatic JPG, 0.92696 to 1.49797 for manual JPG, 1.16388 to 1.89946 for automatic MP4, and 1.01170 to 1.87058 for manual MP4.

Both baseline automatic crops returned no screen quad. The closed contour detector now falls back to RGB/luma edge lines, with independently supported sides and an inset glass-edge check for open outlines and gray bezels. The automatic JPG corners are within 0.006 normalized units per coordinate of the manual picks. Its manual-glass scale sweep peaked at 1.900× with Z 8.9953 and in-band ratio 1.7260. The prior code substituted the 1.85× anchor for the FFT estimate of 1.90891×. The manual first video frame peaked at 1.875× with Z 8.6942 and ratio 1.7507. Its frame-local FFT estimate of 1.06594× was misleading. The estimated period and scale are now reported beside the decoded verdict, and still probes include 1.62× and samples around the fractional FFT hint.

The baseline API labeled selected frames as accumulated during both video misses. The actual coherent stage was skipped in both cases. The corrected API distinguishes sampled frames, frames that received a motion correction above 0.5 input pixels, and frames with nonzero weight in the chosen temporal pool. The perimeter fallback uses ORB and robust affine matching outside the middle 60% of the frame. The folded phase search uses up to ±4 pixels with strong registration or ±12 with weak registration, and requires a distinct peak before applying a fractional shift.

On the original video, the fixed manual-glass 1× pre-registration per-frame pilot Z values were [3.6761, 3.8928, 3.6598, 3.6993, 3.3966, 4.1651, 3.7533, 3.3965, 3.8960, 3.4198, 4.1347, 4.2230, 4.5099, 4.3954, 3.9916, 3.4615, 3.3591, 3.1215, 2.6596, 2.9917, 3.9737, 3.7461, 3.3736, 3.0268]. The automatic baseline phase correlation responses were 0.07234–0.26860, below the 0.60 acceptance threshold. An independent forward/backward perimeter landmark measurement against the first frame gave the following median input-pixel motion per frame:

- Before registration: [0, 7.854, 12.245, 14.691, 16.249, 17.048, 17.645, 17.513, 14.579, 13.501, 11.379, 11.838, 12.635, 13.215, 13.026, 13.306, 14.805, 16.198, 17.386, 17.472, 18.766, 20.906, 22.909, 24.387].
- After registration: [0, 0.866, 3.296, 2.144, 1.433, 1.008, 0.882, 1.017, 1.146, 1.346, 1.290, 1.144, 1.407, 1.087, 1.600, 1.667, 2.478, 1.828, 2.207, 1.668, 2.666, 3.288, 2.847, 2.736].

### Equal-PSNR mask ablation

The comparison used the local *Thor Arrives In Wakanda* clip with 24 sampled frames. Each pair used the same frozen tile and camera/codec transforms. Quality columns are means across the same four source frames. Clipping counts proposed quantized channel values beyond the SDR range before clamping.

| Profile / mask | Actual PSNR | SSIM | Mean ΔE76 | Smooth-midtone correlation | Clipped channels | Simulated H.264 pilot Z / HD | Cropped, tilted, glare JPEG Q60 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Hybrid / current | 42.5004 dB | 0.993490 | 0.4561 | 0.6949 | 0.1163% | 8.4623 / 0 | 0 / 4 |
| Hybrid / bounded | 42.4920 dB | 0.985990 | 0.7910 | 0.9736 | 0.1985% | 9.5041 / 0 | 0 / 4 |
| Studio / current | 45.9767 dB | 0.996295 | 0.3032 | 0.5648 | 0.0877% | 7.9283 / 2 | 0 / 4 |
| Studio / bounded | 45.9628 dB | 0.992819 | 0.5416 | 0.9377 | 0.1585% | 9.3790 / 0 | 0 / 4 |

The bounded mask raised carrier correlation and the video pilot, while increasing clipping and falling below the SSIM floors for both profiles. It also exceeded the Hybrid mean ΔE76 target of 0.7. The current mask was retained in Python and WebGL. Both arms recovered the correct payload from both H.264 encodes. The four source frames were sampled across the longer clip, so these results describe a different segment than the Phase 7.5 first-three-second simulation. The quality columns refer to SDR output before camera simulation and compression.

The final decoder recovered both arms of both H.264 clips again. In order from Hybrid A, Hybrid B, Studio A and Studio B, final pilot Z values were 8.4623, 9.0780, 7.9283 and 9.3790, with Hamming distances 0, 0, 2 and 0. All 16 simulated JPEG probes still missed. The successful physical phone JPG replay uses a different frame, crop and capture path.

### Phase 7.6 verification

The full suite passed **236/236 tests** in **301.23 seconds**, with two existing dependency deprecation warnings. This includes all 197 Phase 1–3 tests and eight new Phase 7.6 cases. The four Chromium cases recovered the exact API payload with pilot Z ≥ 8 and Hamming distance 0. All 11 unmarked MP4, MOV and WebM regression uploads remained negative. The protected source and artifact snapshot matched all **23 SHA-256 hashes**. Both physical capture hashes also matched between replays.

On this Windows session the full suite used the in-process socketless runner. On an unrestricted terminal, the command is `.\.venv\Scripts\python.exe -m pytest -v`. The browser regression finds Chrome, Edge or Chromium, or accepts its executable through `STEGALIGHT_CHROMIUM`.

## Phase 7.7 forwarded captures

### Pre-change diagnosis

Four original media files in the replay directory were decoded before changing the implementation. Manual replays used the same normalized corners before and after. The forwarded corners came from the screenshot values, which are rounded to one decimal place in percent.

| Capture | Raster | Video or image codec | Video bitrate / duration |
| --- | --- | --- | --- |
| 20261122_154054.jpg | 4000 × 3000 | JPEG | Still, 4,438,220 bytes |
| 20261122_154034.mp4 | 1920 × 1080 | HEVC | 13,807,182 bit/s / 9.2569 s |
| c55a31fb-0702-4ccc-a939-b8e69592b482.jpeg | 1600 × 1200 | JPEG | Still, 192,152 bytes |
| WhatsApp Video 2026-11-22 at 4.34.02 PM.mp4 | 848 × 478 | H.264 | 1,351,354 bit/s / 5.759917 s |

The pre-change sweep sampled 0.50×–3.20× in 0.025× steps on manually rectified camera-native working rasters. The weighted radial FFT supplied no credible period on the forwarded still or the registered video average. It nominated 518.25 px on the first video frame, which disagreed with the sweep evidence. The table gives weak scan maxima and the period each would imply. None authenticated a payload.

| Forwarded raster before changes | Best trial scale | Implied period | Pilot Z | In-band ratio |
| --- | ---: | ---: | ---: | ---: |
| JPEG glass, 1267 × 813 | 1.650× | 155.15 px | 4.7967 | 1.1556 |
| MP4 first glass frame, 753 × 462 | 3.125× | 81.92 px | 4.7477 | 1.0152 |
| MP4 registered glass average, 753 × 462 | 2.400× | 106.67 px | 4.8688 | 1.1508 |

The reported 22-registered, zero-pooled screenshot is consistent with the old pooled-path gate. Its in-band ratio was 1.09, below the 1.10 cutoff, even though the pilot passed 4.1. The rounded-corner replay registered 22 and pooled 23 under the old code because its selected proposal cleared that cutoff. It also missed. For the forwarded JPG, the chosen 0.52× proposal had a short side under 512 pixels and the sampler replaced it with the center 256 × 256 tile. That yielded presence 99.93%, Pilot Z 3.8066 and in-band ratio 1.0347. The legacy automatic video quad had an interior left edge and stopped above the glass bottom.

### Decoder changes

Default unwarp dimensions now follow the measured glass span up to 1920 pixels. Default crops are at least 512 pixels tall and preserve the glass aspect. Crop probes keep their repeated-tile support with short sides below 512 pixels after further scale normalization. The lower-resolution warp is available as a retry when the higher-resolution proposal is weak. The original and extended FFT searches retain independent peaks so a high-frequency alias cannot replace the original candidate. Multiscale probes reach approximately 3.2×.

Videos with a registered cohort execute coherent pooling regardless of weak preliminary band evidence. Rigid and guarded micro-phase pooling continue to share one final gated Phase 3 decision at the selected scale, with the existing Hamming limit of 20. Auto quads are checked for angles in 62°–118°, opposite-side ratios of at least 0.72, and consistency with supported frame-edge boundaries. The browser displays the selected rectified size and clears rejected auto-crop overlays.

### Final replay on the same bytes

| Capture and path | Before → after pilot Z / result | Before → after sampled / registered / pooled | Before → after time |
| --- | --- | --- | --- |
| Original JPG, automatic | 8.8723 / HD 2 → 8.8723 / HD 2 | — | 7.9528 → 8.8747 s |
| Original JPG, manual | 4.3548 / miss → 8.7527 / HD 2 | — | 2.7487 → 3.5754 s |
| Original MP4, automatic | 9.5332 / HD 0 → 9.3141 / HD 0 | 24 / 23 / 24 → 24 / 23 / 24 | 9.3180 → 17.2370 s |
| Original MP4, manual | 9.0548 / HD 6 → 9.5049 / HD 0 | 24 / 23 / 24 → 24 / 23 / 24 | 6.5025 → 9.7770 s |
| Forwarded JPG, automatic | 4.2196 / miss → 4.5197 / miss | — | 1.6808 → 11.7459 s |
| Forwarded JPG, manual | 3.8066 / miss → 5.0836 / miss | — | 1.3136 → 20.8883 s |
| Forwarded MP4, automatic | 4.3744 / miss → 3.9920 / miss | 24 / 12 / 0 → 24 / 0 / 0 | 8.0351 → 4.9437 s |
| Forwarded MP4, manual | 4.6353 / miss → 4.4371 / miss | 24 / 22 / 23 → 24 / 22 / 23 | 5.2731 → 12.3398 s |

The successful paths recovered theatre 1024, machine PVR-MUM-IMAX4 and timestamp 37953. Final automatic and manual JPEG matches used scales 1.92950× and 1.90891× on 1024 × 640 retries. Automatic and manual MP4 matches used 2.09350× and 2.00000× on 960 × 643 and 960 × 600 retries. The extended search adds latency in several replay cases. The numbers are single-run wall-clock measurements.

The forwarded JPG stayed multi-tile with manual corners, using a 1024 × 640 retry. Its final in-band ratio was 0.8961. The forwarded MP4 rejected the interior quad and used the full frame automatically. The full-frame matcher found no reliable registration cohort. Manual corners restored 22 motion corrections and allowed 23 frames to enter the pool. The selected 960 × 600 retry produced an in-band ratio of 0.9936. Neither forwarded capture authenticated. The weak peaks across the scale sweep and failed pooled replay establish a recovery limit for these tested inputs and settings. They leave the amount of signal removed by compression unresolved.

The controlled 1280 × 960 Q60 JPEG with a small projected tile and the shaky 848 × 480, 1 Mbps H.264 regression recover the exact theatre payload. Their paired unmarked controls remain negative. The video regression also checks that each execution reaches the decision stage once, after pooling.

### Verification

The full suite passed **241/241 tests** in 757.26 seconds, with two dependency deprecation warnings. It ran with the existing Windows socketless pytest runner because a native loopback socket probe stalled in this environment. The cinema demo compatibility regression passed with the conditional 960-pixel retry. All **23 protected Phase 1–3 SHA-256 hashes** match the pre-change baseline.

## Phase 7.8 broadcast tile and scale scheduling

The interrupted session had already implemented the scale selector, interpolation, two-tier search and matched-compression fixtures. Its last complete suite reported 248 passes and one Fine-Crop JPEG failure. That JPEG recovered the correct payload, but pose recovery reported a 1.875× normalization scale for a tile that projected to roughly 110 pixels. A later change in the recovered workspace tried the extended direct-scale probes before deep pose recovery, and its targeted rerun passed the original period assertion. The resumed audit retained that ordering, checked the recovered code for duplicate implementations, and verified all 23 protected hashes before editing.

The cinema player defaults to **Broadcast / WhatsApp 480p-Proof**, with a 512-pixel carrier period. Fine-Crop uses the existing 256-pixel period. The enterprise Calibration Dock and SDK default to 256 pixels and offer the 512-pixel option. SDK integrations can pass `tileScale: 2` at initialization or call `StegaLight.setTileScale(2)`. The dock passes its initial selector value to the live SDK, including when a browser restores the prior selection. The cinema shader, Python exporter and SDK use seam-wrapped bilinear interpolation on the same signed tile. Hybrid and Studio keep their SDR PSNR targets. The cinema canvas uses physical display pixels in fullscreen. Windowed playback scales the canvas into the page layout.

Still and video decoding first try the FFT hint and common normalization factors of 1.0, 1.35, 0.74, 0.54, 1.62 and 1.95, plus compatibility anchors and geometry-derived factors for rectified glass. Probes above 2.10× run when Tier 1 has no accepted still result or no strong video optical candidate, and its peak presence probability reaches 0.35. Rectified paths can retry at camera-native resolution. The legacy still benefits from a bounded aspect correction after unwarping. Strong, well-registered videos can denoise four interleaved temporal averages before the single gated ECC decision. The API counts the contributing input frames and reports the number of groups. Grouped readout omits per-frame SNR gain telemetry.

### Chromium pixel audit

Headless Chrome rendered the production cinema shader at the page’s default tile scale with the frozen tile returned by `/api/tile`. Marked and clean PNGs came from the same draw callback. Windowed and simulated 2×-DPR fullscreen renders agreed for this fixed midtone and fine-detail fixture at 1920 × 1080. The signed residual correlated most strongly with the upright tile. Flipped correlations had an absolute value below 0.107.

| Broadcast profile | Pixel period | PSNR | SSIM | Mean ΔE76 | Upright correlation | Pilot Z | HD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OTT Hybrid | 512 x 512 | 42.3971 dB | 0.99435 | 0.5812 | 0.7242 | 9.4375 | 0 |
| Studio | 512 x 512 | 45.8759 dB | 0.99713 | 0.3937 | 0.7089 | 9.3551 | 0 |

The same 2x shader on the smooth-only diagnostic at Hybrid measured 42.4436 dB, SSIM 0.99138 and mean ΔE76 0.7824, with exact recovery at Pilot Z 9.7156 and HD 0. The quality metrics depend on scene content. The selected Thor source still, measured before simulated camera capture, gave 42.4908 dB, SSIM 0.99403 and mean ΔE76 0.4657 at 2x Hybrid. At 2x Studio it gave 45.9628 dB, SSIM 0.99611 and mean ΔE76 0.3214.

An additional Chromium smoke test verified 256- and 512-pixel repetition in both the enterprise live overlay and its canvas export. The cinema demo's 2× Hybrid MP4 export and trace also recovered theatre 1024 at Pilot Z 8.8936 and HD 2. Its simulated clip took 3.261 seconds to decode after export.

### Matched compression and physical replays

The paired tests used the local Thor clip, a 1920 x 1080 display raster, Hybrid strength, and identical camera transforms for 1x and 2x. JPEG uses the still at the three-second mark, 1600 x 1200 output, 4:2:0 sampling, a perspective tilt, glare and a 192,152-byte budget. Video uses 24 source frames sampled every third frame beginning at one second, a perspective tilt, glare and up to 24 pixels of horizontal shake, then an 848 x 478 H.264 yuv420p encode targeting 1.35 Mbps. The tests submit the projected glass corners to the API. The comparison matches the measured dimensions and bitrate range of the physical forward. FFmpeg and WhatsApp can make different encoding decisions.

| Controlled fixture | 1x / 256 px | 2x / 512 px | Unmarked control |
| --- | --- | --- | --- |
| 1600 x 1200 JPEG | 188,474 bytes, exact, Z 8.6743, HD 1, 1.111 s | 191,329 bytes, exact, Z 7.9268, HD 6, 0.358 s | 189,629 bytes, negative in 21.403 s |
| 848 x 478 H.264 | 1,373,640 bit/s, exact, Z 7.8485, HD 2, 4.635 s | 1,374,552 bit/s, exact, Z 7.6489, HD 3, 2.785 s | 1,367,416 bit/s, negative in 8.728 s |

Both tile sizes recovered theatre 1024 and machine PVR-MUM-IMAX4 in the matched fixtures. The table combines the interrupted session's 1× diagnostic with the resumed suite's 2× regressions on the RTX 4050 Laptop GPU. The 1× JPEG time includes initial model work. Both marked video sizes registered 23 of 24 sampled frames and pooled all 24. The paired diagnostic measured temporal gain of 9.78 dB at 1× and 10.19 dB at 2×. Both unmarked controls returned negative, for zero false positives in two trials. The extended search and recovery paths can still take considerably longer on some negative inputs. The paired fixtures establish survival at the chosen compression settings. The relative performance of the two scales on a live phone-and-WhatsApp forward remains open.

| Physical replay of existing 1x capture | Phase 7.7 | Phase 7.8 |
| --- | --- | --- |
| Original JPG, automatic | Exact, Z 8.8723, HD 2, 8.875 s | Exact, Z 8.6331, HD 5, 4.905 s |
| Original JPG, manual | Exact, Z 8.7527, HD 2, 3.575 s | Exact, Z 8.7527, HD 2, 0.302 s |
| Original MP4, automatic | Exact, Z 9.3141, HD 0, 17.237 s | Exact, Z 9.1762, HD 0, 4.388 s |
| Original MP4, manual | Exact, Z 9.5049, HD 0, 9.777 s | Exact, Z 9.4440, HD 0, 3.056 s |
| Forwarded JPG, automatic and manual | Both missed. Automatic took 11.746 s | Both missed. Automatic took 29.711 s |
| Forwarded MP4, automatic and manual | Both missed. Automatic took 4.944 s | Both missed. Automatic took 3.926 s. Manual corners yielded 23 registered and 24 pooled |

The resumed automatic replay used the original bytes and the upload APIs. It recovered theatre 1024, machine PVR-MUM-IMAX4 and timestamp 37953 in both originals. The JPG was the first decode in the process. The MP4 ran next and registered 23 of 24 sampled frames, pooling all 24. Neither original used Tier 2. The original JPG made 23 model probes across the full-frame and rectified paths. The original MP4 made three before temporal readout. The slower forwarded JPG examined 40 extended-scale proposals across its candidate paths. The manual measurements are from the interrupted session's diagnostics. The archived WhatsApp files were recorded with the 1× carrier. A fresh physical 2× capture and WhatsApp forward are needed to validate the broadcast mode on the phone and app together.

### Live ROG Strix and WhatsApp test

Start the local server on the ROG Strix. Open the cinema page in Chrome or Edge on the laptop.

```powershell
Set-Location 'C:\Users\VANDAN\Projects\stegalight'
.\.venv\Scripts\python.exe run_server.py --host 127.0.0.1 --port 8000
```

```powershell
Start-Process 'http://127.0.0.1:8000/cinema-demo'
```

1. Select **IMAX Theatre DCP**, **OTT Hybrid (Photo + Video)** and **Broadcast / WhatsApp 480p-Proof**. Choose the local Thor clip, start playback, and press **F** for fullscreen.
2. Take an original still and record a 4–5 second landscape video with all four display edges visible. Send the original still and video as media in WhatsApp at **Standard quality**. Download the forwarded JPEG and MP4 to the laptop.
3. Upload each original and forwarded file at [Verify a capture](http://127.0.0.1:8000/verify-leak) with automatic crop. The same uploads can be made from a second PowerShell window. Run each command for the original and forwarded file when prompted.

```powershell
$photo = Read-Host 'Full path to the JPEG'
$result = curl.exe --silent --show-error --fail-with-body -F "file=@$photo" 'http://127.0.0.1:8000/api/decode' | ConvertFrom-Json
$result | Select-Object detected, crop_mode, payload, metrics | ConvertTo-Json -Depth 5

$video = Read-Host 'Full path to the MP4'
$result = curl.exe --silent --show-error --fail-with-body -F "file=@$video" 'http://127.0.0.1:8000/api/decode-video' | ConvertFrom-Json
$result | Select-Object detected, crop_mode, payload, metrics, frames_sampled, frames_registered, frames_pooled | ConvertTo-Json -Depth 5
```

Check for theatre **1024** and machine **PVR-MUM-IMAX4**. For a matched control run, turn off the watermark by playing the source clip in a normal video player and repeat the same capture and forward steps. Both controls should show `detected: false`. To check the received media dimensions, codec and bitrate, run the following after entering the paths above.

```powershell
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height -of json $photo
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,bit_rate -of json $video
(Get-Item -LiteralPath $photo).Length
```

### Phase 7.8 verification commands

The resumed full suite passed **249/249 tests** in **664.86 seconds** with **0 failures, 0 errors, and 0 skips**. The four archived phone replays and two export and SDK smoke checks also passed in a separate run. Pytest reported two dependency deprecation warnings in each run. Verification used `artifacts/phase5-socketless.py` after a native loopback socket probe timed out. All **23 protected Phase 1–3 SHA-256 hashes** matched `artifacts/phase77-protected-before.json` before and after testing. The checkpoint SHA-256 is `f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6`.

Run the full suite in normal PowerShell. Use the full path to the same Thor clip if it is stored outside Downloads.

```powershell
$env:STEGALIGHT_THOR_CLIP = Join-Path $env:USERPROFILE 'Downloads\Thor Arrives In Wakanda.mp4'
.\.venv\Scripts\python.exe -m pytest -v
```

The matched JPEG and H.264 regressions, their unmarked controls, and the Chromium emission audit can run independently.

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase7_cinema.py -k 'broadcast_2x or live_browser_tile_roundtrip'
```

## Phase 7.9 live 2× WhatsApp captures

### Before changes

| Forwarded capture | Raster and encoding | Size or bitrate |
| --- | --- | --- |
| `677b6140-feca-49ad-8ef0-193031a06d54.jpeg` | 1600 × 1200 JPEG, 4:2:0 | 131,733 bytes |
| `WhatsApp Video 2026-11-22 at 11.36.53 PM.mp4` | 848 × 478 H.264, `yuv420p`, 6.514078 s | 1,354,696 bit/s video stream |

The JPEG's original line fit used the keyboard and lid as one outline, covering 62.33% of the frame and reaching normalized Y 0.95–0.99 at the bottom. `_close_up_boundary` counted the left, right, and horizontal lines as surrounding screen evidence and rejected the crop. Disabling that guard alone left the keyboard inside the proposed display.

The MP4's first frame failed earlier. The closed-contour search discarded 607 of 613 contours by area. The six remaining contours produced no convex quadrilateral across the 18 polygon fits. The original Hough shortlist rejected 140 of 625 line combinations at frame bounds. All 485 in-bounds combinations failed the 0.72 minimum opposite-side length ratio. None reached the four-side support check. Shorter, weaker top and bottom screen edges became usable after direction-specific smoothing and a horizontal-line retry. The screen-shape limits still apply to the resulting proposals.

With the first frame uncropped, ORB found strong but one-sided room matches. One RANSAC fit had 497 inliers out of 531 matches, spanning 80.0 × 265.6 pixels on the 720 × 406 tracking plane. Its horizontal spread failed the 194.4-pixel gate for estimating scale and rotation. The previous perimeter matcher kept only the reference frame. The whole-frame phase-correlation fallback then accepted zero corrections. Its chosen scale trial had Pilot Z 4.0152 and in-band ratio 1.3748, below the 4.1 Pilot Z gate for pooling without registration. Presence was 96.25%. Neither presence nor in-band energy establishes a correct payload on its own.

### Manual scale sweep

The pre-change diagnostic used the screenshot's rounded glass corners and a 1024 × 640 target. It searched 106 normalization factors from 0.40× through 2.50× in 0.02× steps. The video scan used a stabilized 24-frame average, then ran the coherent readout on the winning and expected-band proposals. A 512-pixel tile from a 1920-pixel-wide display would project to about 273.07 pixels on this rectified plane, equivalent to a 0.9375× normalization factor.

| Trial | Scale and rectified period | Pilot Z | In-band ratio | HD / decision |
| --- | --- | ---: | ---: | --- |
| JPEG, highest direct pilot | 0.96× / 266.67 px | 5.2364 | 1.0457 | No authenticated payload |
| JPEG, near predicted period | 0.94× / 272.34 px | 4.5463 | 1.2920 | No authenticated payload |
| MP4, highest pilot on stabilized average | 0.50× / 512.00 px | 4.7498 | 0.8238 | Optical probe only |
| MP4, highest stabilized-average pilot in 0.85×–1.15× | 1.14× / 224.56 px | 4.2990 | 0.9833 | Optical probe only |
| MP4, all 24 frames pooled at best tested pilot | 0.50× / 512.00 px | 4.2595 | 0.9105 | No authenticated payload |
| MP4, all 24 frames pooled near predicted period | 0.94× / 272.34 px | 3.3297 | 1.1063 | No authenticated payload |

The strongest MP4 peak lay outside the expected rectified period range and failed the frozen gates. The live JPEG later authenticated on the automatic crop at 0.9375×, consistent with the 512-pixel browser emission measured in Phase 7.8. The MP4 does not establish an exact carrier period or an authenticated payload. Its apparent 512-pixel period in the sweep refers to the rectified raster.

### Detector and decoder changes

- The close-up guard compares perimeter lines with the proposed screen. For a substantial candidate, rejecting it requires outer evidence on both sides. The line detector can replace a laptop-base outline with a supported glass outline that shares its top. An additional directional edge pass is available when ordinary contour and line proposals fail.
- Full-frame motion estimation matches the outer 15% strips with ORB and RANSAC. Spatially distributed matches can fit a similarity transform. A long, well-supported strip can establish a bounded translation. Independent strips provide a retry when motion inside the picture overwhelms the global fit. On the fresh MP4, direct perimeter-only tracking admitted 23 of 24 samples and corrected 22. The decoder accepts a near-identical frame without inventing a motion correction.
- A coherent cohort reaches temporal pooling even when the initial optical score is weak or every accepted frame is stationary. Frames registered counts corrections above 0.5 input pixels. Frames pooled counts frames that contribute to the readout. Temporal scale proposals still culminate in one gated Phase 3 ECC decision.
- The normal scale tier adds intermediate Broadcast factors from 0.62× to 1.40× alongside the existing 0.50×, 0.54×, 0.74×, 0.9375×, 1.0× and 1.35× proposals. Rectified paths try the width-derived Broadcast anchor and its ±1.25% neighbors. The readout accepts as little as 208 visible pixels on the normalized short side, allowing the 0.50× probe on 478-line video. Only the presence-head input is padded. The carrier readout uses the observed pixels and its existing visibility mask. The API adds candidate scale and period so a trial can be compared with the FFT estimate independently of the authenticated matched scale.

The first implementation authenticated the JPEG in an isolated run and missed it in an archive batch. Additional optical probes around the expected period recovered the same payload with the frozen model's pose search. After the geometry-derived neighboring scales were added, four consecutive automatic replays authenticated the JPEG at 0.9375×, Pilot Z 6.6802, in-band ratio 1.2098 and HD 20. HD 20 is the acceptance limit, leaving little error margin.

### Archived capture replays

All six files were replayed on the RTX 4050 Laptop GPU with automatic and manual crop. The 1× forwarded files are `c55a31fb-0702-4ccc-a939-b8e69592b482.jpeg` and `WhatsApp Video 2026-11-22 at 4.34.02 PM.mp4`. Before values come from the Phase 7.8 replays and the new pre-change run. After values come from a single batch after the final test suite. Processing times are individual measurements.

Arrows show before and after. A single raster, period, or frame-count value applies to both runs. Before misses show the available FFT period estimate. After misses show the selected diagnostic trial's scale and nominal period, which can differ from the FFT estimate. An authenticated result provides evidence for the period in that working raster.

#### Automatic crop requested

| Capture | Pilot Z / in-band / HD | Scale / period | Selected raster | Sampled / registered / pooled | Processing (ms) | After result |
| --- | --- | --- | --- | --- | ---: | --- |
| Original JPG | 8.6331 / 1.4046 / 5 → 8.6331 / 1.4046 / 5 | 1.9295× / 132.68 px | 1024 × 640 | — | 4,905.3 → 3,646.5 | Exact |
| Original MP4 | 9.1762 / 1.5801 / 0 → 9.1762 / 1.5801 / 0 | 2× / 128.00 px | 960 × 644 | 24/23/24 | 4,388.3 → 4,307.1 | Exact |
| 1× forwarded JPEG | 4.9778 / 1.3020 / — → 4.9778 / 1.3020 / — | FFT 109.44 px → 2.08× / 123.08 px | Full frame | — | 29,711.2 → 41,172.5 | Miss |
| 1× forwarded MP4 | 3.9920 / 1.2051 / — → 4.2823 / 1.1040 / — | FFT 365.35 px → 1.62× / 158.02 px | Full frame | 24/0/0 → 24/5/7 | 3,925.9 → 5,238.0 | Miss |
| 2× forwarded JPEG | 3.9740 / 1.1792 / — → 6.6802 / 1.2098 / 20 | FFT 119.20 px → 0.9375× / 273.07 px | Full frame → 1024 × 640 | — | 12,478.3 → 21,316.7 | Exact |
| 2× forwarded MP4 | 4.0152 / 1.3748 / — → 4.0471 / 1.1701 / — | FFT 88.39 px → 2.55× / 100.39 px | Full frame → 1024 × 640 | 24/0/0 → 24/23/24 | 3,614.0 → 14,946.1 | Miss |

#### Manual glass corners

| Capture | Pilot Z / in-band / HD | Scale / period | Selected raster | Sampled / registered / pooled | Processing (ms) | After result |
| --- | --- | --- | --- | --- | ---: | --- |
| Original JPG | 8.7527 / 1.4980 / 2 → 8.7527 / 1.4980 / 2 | 1.9089× / 134.11 px | 1024 × 640 | — | 304.1 → 219.7 | Exact |
| Original MP4 | 9.4440 / 2.0713 / 0 → 9.4440 / 2.0713 / 0 | 2× / 128.00 px | 960 × 600 | 24/23/24 | 3,055.9 → 3,075.0 | Exact |
| 1× forwarded JPEG | 5.0836 / 0.8961 / — → 5.0836 / 0.8961 / — | FFT 88.39 px → 2.25× / 113.78 px | 1024 × 640 | — | 24,191.6 → 11,231.6 | Miss |
| 1× forwarded MP4 | 4.4701 / 0.9621 / — → 4.4701 / 0.9621 / — | FFT 84.69 px → 1.85× / 138.38 px | 960 × 600 | 24/23/24 | 12,055.5 → 10,590.3 | Miss |
| 2× forwarded JPEG | 6.4642 / 1.1050 / — → 6.4100 / 1.1716 / 19 | FFT 100.47 px → 0.75937× / 337.12 px | 1024 × 640 → 1280 × 800 | — | 35,409.0 → 43,860.5 | Exact |
| 2× forwarded MP4 | 4.2595 / 0.9105 / — → 4.2595 / 0.9105 / — | FFT 83.49 px → 0.5× / 512.00 px | 1024 × 640 | 24/23/24 | 9,398.4 → 8,814.6 | Miss |

Both fresh JPEG paths authenticated theatre 1024, machine PVR-MUM-IMAX4, and timestamp 23:34 IST on 22 November 2026. All five automatic replays after the scale adjustment succeeded, including the final archive batch. Both fresh MP4 paths pooled 24 samples and returned no authenticated payload. The automatic path now found a 1024 × 640 glass plane and corrected 23 frames. The original 1× JPG and MP4 also authenticated in both modes. The 1× forwarded clips still missed. The legacy forwarded MP4 now pools a subset of its samples, and the automatic miss on the legacy forwarded JPEG took 41.17 seconds in the final batch.

Raw trials and results are in `artifacts/phase79-before-live.log`, `artifacts/phase79-after-verified.log`, and the corresponding sweep JSON files in `artifacts/`.

### Regression verification

The 71% and 83% coverage monitor fixtures recovered the display corners within 0.025 normalized units. The interior-trapezoid regression passed. Both 848 × 478 multi-cut fixtures used the full frame with a single visible room-side strip. The marked 36.5 dB calibration fixture registered 19 frames and pooled 20 of 24. Its single gated decision authenticated theatre 1024 at Pilot Z 7.6679, HD 6, and scale 0.50×. The unmarked counterpart registered 17 frames and pooled 18, and the gated decision returned no payload. The stationary unmarked fixture pooled all 12 samples with zero motion corrections. All unmarked regression controls stayed negative.

The final full suite passed **253/253 tests** in **739.77 seconds** with **0 failures, 0 errors, and 0 skips**, including all **197 Phase 1–3 tests**. It used the repository's in-process Windows runner after a native loopback probe timed out. Pytest reported two dependency deprecation warnings. The **23 protected SHA-256 hashes** matched the Phase 7.7 manifest before and after the suite.

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
