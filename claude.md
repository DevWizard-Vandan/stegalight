# StegaLight — Optical Screen Watermarking & Air-Gap Data Bridge

## Project Overview
StegaLight encodes a 64-bit payload (User ID, Machine ID, Timestamp) + Reed-Solomon ECC into an imperceptible optical overlay on a screen, and recovers that 64-bit payload from a tilted, glaring, WhatsApp-compressed smartphone photo using a PyTorch deep learning pipeline + frequency-domain synchronization.

## Monorepo Architecture
- `/core_crypto_ecc`: Python & JS Reed-Solomon error correction + 64-bit payload bit-packing/unpacking + CRC8 checksum.
- `/steganet_ml`: PyTorch training pipeline:
  - `model.py`: `StegaEncoder` (maps 96-bit ECC payload -> 256x256 residual watermark tile) & `StegaDecoder` (Spatial Transformer / FFT sync + ResNet/ConvNeXt backbone -> 96-bit logits).
  - `noise_layer.py`: Differentiable Screen-to-Camera (S2C) simulator (3D perspective homography, Moiré sinusoidal grid interference, specular room glare, Gaussian blur, and Differentiable JPEG / Chroma 4:2:0 compression).
  - `train.py`: End-to-end joint training loop using BCEWithLogitsLoss (bit accuracy) + L2/LPIPS perceptual invisibility loss + frequency-domain sync peaks.
- `/web_sdk`: Lightweight TypeScript + WebGL2/Canvas overlay SDK that renders the 256x256 spatial residual tile + 60Hz temporal phase modulation over any webpage (`pointer-events: none`).
- `/decoder_api`: FastAPI backend + web UI where security teams upload a leaked photo and get the decoded User ID, Timestamp, confidence score, and rectified heatmap.

## Engineering Rules for Claude
1. **Tile-Based Encoding**: Never run a neural network over a full 4K screen frame. Always encode payloads into a repeatable `256x256` residual pattern tile (`[-eps, +eps]` RGB deltas) that tiles across the screen.
2. **Synchronization Peaks**: Embed four fixed Fourier/FFT calibration peaks (synchronization template) in the frequency domain of every tile so the decoder can mathematically estimate 3D perspective tilt, scale, and rotation even on cropped photos.
3. **Code Quality**: Write modular, type-hinted Python (3.10+) using PyTorch, Kornia (for differentiable geometric warps), OpenCV, and `reedsolo`. Verify every module with a `pytest` unit test before moving to the next phase.