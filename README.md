<div align="center">

# StegaLight

**Optical screen watermarking and forensic attribution — open research, built for the real world.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Windows agent](https://img.shields.io/badge/Agent-Windows-0078D4.svg)](desktop_agent/)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch-EE4C2C.svg)](steganet_ml/)

[Get started](#get-started) · [Architecture](#architecture) · [Research results](#research-results) · [Documentation](#documentation) · [Contribute](CONTRIBUTING.md)

</div>

---

## Why StegaLight exists

Digital access controls can restrict copying, but they cannot stop someone from pointing a camera at a screen. StegaLight explores another layer of defence: **encoding a low-visibility, machine-readable identity into displayed content so that an authorized investigator can attempt to recover its origin from a later photograph or video.**

The project combines optical signal processing, error-correcting codes, neural screen-to-camera modelling, a Windows desktop overlay, and an on-premises forensic portal. It was developed from the ground up as a research and engineering project in Pune, India.

This is not an EDR, antivirus, screen-capture blocker or replacement for DLP. It does not identify the person holding a camera; a successful decode associates a signal with an encoded identity under the system's enrollment and verification assumptions.

## What you can build with it

| Component | What it does |
| :--- | :--- |
| **Optical modem** | Encodes compact attribution data into a tiled, low-amplitude screen watermark with error correction. |
| **StegaNet** | Models the screen-to-camera channel, aligns captures, and recovers watermark signals using learned and frequency-domain methods. |
| **Windows agent** | Renders a desktop-wide adaptive overlay across monitors; the server-backed packaged agent does not require PyTorch on the endpoint. |
| **Web SDK** | Adds watermark overlays to supported browser content. |
| **Forensic portal** | Accepts authorized image/video uploads, displays diagnostics, and supports incident review, enrollment and evidence export. |
| **Cinema engine** | Experiments with content-adaptive watermarking and temporal recovery from video captures. |
| **OptiBridge** | Experimental optical transfer demos, including visible QR and optical packet modes, intended for authorized testing. |

## Architecture

```mermaid
flowchart LR
    I["Enrolled identity"] --> E["Payload & ECC"]
    E --> M["StegaNet optical encoder"]
    M --> W["Windows agent / Web SDK"]
    W --> S["Marked display"]
    S --> C["Camera photograph / video"]
    C --> R["Screen detection & alignment"]
    R --> F["Multi-tile / temporal recovery"]
    F --> V["ECC & authentication checks"]
    V --> P["Forensic portal"]
    P --> Q["Incident review / signed evidence"]
    P --> A["Optional SIEM webhook"]
```

Embedding and decoding are separate operations. The decoder does not require the original screen image. Multiple visible watermark tiles can contribute to a common signal estimate. Registration, authenticated tenant data, and evidence integrity are handled separately from optical detection.

For the component map, trust boundaries, and intended deployment model, see [Architecture](docs/ARCHITECTURE.md).

## Get started

Use **Python 3.11** for the tested development environment. The core package also declares Python 3.10+ support. A CUDA-capable GPU is recommended for model inference and research benchmarks; CPU use is supported but can be much slower.

### 1. Clone and install

```powershell
git clone https://github.com/DevWizard-Vandan/stegalight.git
cd stegalight
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, substitute `.venv/bin/python` for the Windows interpreter path. For CPU/CUDA-specific PyTorch installation, the pinned environment, and the desktop agent, see the [setup guide](docs/GETTING_STARTED.md).

### 2. Try the classical optical codec without model weights

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase1.py -q
```

The classical codec and generated UI backgrounds are available directly from source. This is useful for evaluating the underlying optical ideas even without a trained model.

### 3. Run the full local demo

The full server requires the frozen Phase 3 checkpoint at `artifacts/steganet_phase3.pt`. For reproducing the recorded benchmarks and running the complete suite, also obtain `artifacts/phase3_metrics.json`. These files are distributed separately from source; check [release notes](docs/MODEL_CARD.md) for asset names, availability and SHA-256 values.

Once the required checkpoint is installed:

```powershell
.\.venv\Scripts\python.exe run_server.py
```

Open [localhost:8000](http://127.0.0.1:8000/). Try the browser screen demo, photograph a **synthetic or otherwise authorized test screen**, and submit that photo in the verification portal. The [setup guide](docs/GETTING_STARTED.md) covers the Windows overlay and production configuration.

> Keep the demo on localhost. Before exposing a service to other users, configure authentication, independent secret keys, TLS, and a deployment-specific threat model.

## Research results

The following are **reported development measurements**, not independent certification, production SLAs, or universal guarantees.

| Experiment | Observed result | Context |
| :--- | :--- | :--- |
| Phase 11.5 regression verification | **340/340 passing test IDs** | Combined runs matched fresh collection; no failures, errors or skips reported. |
| Frozen core integrity | **23/23 SHA-256 checks matched** | Phase 1–3 reference files and artifacts preserved. |
| 12 MP dark and split-screen photos | **1.28–1.68 s** in warm runs | Two selected photos on RTX 4050 Laptop GPU; initial dark run took 4.06 s. |
| Real capture archive replay | **6/13 detected** | Includes difficult smartphone and messaging-compressed captures; seven misses remain. |
| Phase 11.5 unmarked controls | **0/25 detected** | Finite sample; not proof of a zero population false-positive rate. |
| Adaptive dark display, Phase 10 | **47.73 dB rendered PSNR** | Solid dark synthetic surface; PSNR is not a human perceptual certification. |
| Packaged Windows agent, Phase 10 | **~28.48 MB** | Native overlay self-test passed at 1920×1200; build size varies. |

Read [the Phase 11.5 report](PHASE115_REPORT.md), [Phase 11 report](PHASE11_REPORT.md), and [Phase 10 report](PHASE10_REPORT.md) for protocol, conditions and failed cases. The [evaluation guide](docs/EVALUATION.md) explains reporting conventions, reproduction, and limitations.

### Where it still needs work

- High glare, low optical support, difficult orientation and highly compressed captures can fail.
- Screen detection and registration are not reliable for every display or camera.
- Perceptibility depends on display type, brightness, content, viewing conditions and the observer.
- An accepted optical payload is not, by itself, proof of who captured, copied, or distributed content.
- There is no claim of immunity to deliberate removal, replay, collusion or forgery. Do not use the project as the sole basis for disciplinary or legal decisions.

## Repository map

```text
stegalight/
├── core_crypto_ecc/    Classical payloads, ECC and optical encoding
├── steganet_ml/        Neural modem, geometry and camera-channel research
├── decoder_api/        FastAPI service, investigator portal and registry
├── desktop_agent/     Windows overlay, compositor and watchdog
├── cinema_engine/     Video watermarking and temporal recovery
├── web_sdk/           Browser integration
├── deploy/            Reverse proxy example
├── scripts/           Windows build, deployment and evidence tools
├── tests/             Regression and integration tests
├── docs/              Public documentation and technical notes
└── PHASE*_REPORT.md   Historical research reports
```

Generated checkpoints, local registries, raw camera captures, credentials, installation artifacts, and logs do not belong in Git.

## Documentation

- [Getting started](docs/GETTING_STARTED.md) — environment, server, agent and Docker.
- [Architecture and trust boundaries](docs/ARCHITECTURE.md)
- [Model card and artifact verification](docs/MODEL_CARD.md)
- [Evaluation and limitations](docs/EVALUATION.md)
- [Technical optical-engine notes](docs/OPTICAL_ENGINE_NOTES.md)
- [Security and responsible disclosure](SECURITY.md)
- [Contributing](CONTRIBUTING.md)
- [Development history](CHANGELOG.md)
- [Initial release notes](docs/RELEASE_NOTES.md)

## Contributing

Research reproducibility, independent field tests, privacy-preserving deployment, cross-platform support, accessibility and careful security review are particularly useful contributions. Share a minimal synthetic reproduction whenever possible rather than uploading private workplace material.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md).

## Citation

If you build on StegaLight in your research, cite the repository and exact commit or release used. A machine-readable citation is available in [CITATION.cff](CITATION.cff).

## License

StegaLight is released under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party dependencies and bundled assets retain their own licenses.

Use responsibly and only on systems and content you are authorized to test.

---

<div align="center">

Created by **Vandan Sharma** · Research made open for others to inspect, reproduce, and improve.

</div>
