# Getting started

StegaLight is a source-first research project. Use a disposable local or lab environment before involving real users or business data.

## Requirements

- Python 3.11 recommended (Python >=3.10 declared).
- Windows for the native desktop overlay. The backend and classical research code do not inherently require Windows; other host configurations need their own verification.
- GPU recommended for the neural decoder, with a PyTorch/CUDA combination appropriate for your machine.
- FFmpeg available on PATH for video workflows.

## Installation

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For a CPU-only installation, install the appropriate PyTorch and TorchVision wheels first, using the official PyTorch installation instructions, then install the remaining requirements. The CUDA 12.8 development lock can be installed with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The lock reflects the verified development environment, not a guarantee of identical behavior on every host.

## Classical smoke test (no checkpoint)

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase1.py -q
```

Phase 2 exercises generated UI screens, camera simulation, and differentiable transforms. It does not require a trained model:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase2.py -q
```

Tests can write generated metrics beneath the ignored `artifacts/` directory.

## Model and local server

Follow [the model card](MODEL_CARD.md) to obtain and verify the frozen assets. Place them in the exact expected paths under `artifacts/`.

```powershell
.\.venv\Scripts\python.exe run_server.py
```

Open http://127.0.0.1:8000/. In development mode, the available pages include:

| Path | Purpose |
| --- | --- |
| `/` | Command center |
| `/demo-screen` | Browser overlay demonstration |
| `/verify-leak` | Image verification and optional manual quadrilateral |
| `/cinema-demo` | Video research demo |
| `/optibridge` | Optical transfer experiments |
| `/admin` | Investigator/registry controls |

For a practical experiment, mark a synthetic grid or desktop, photograph it from a known device, and submit the authorized photo. Record the expected payload, capture resolution, angle, lighting, compression path, verdict and elapsed time. A miss is a valid experimental outcome; do not change the expected answer after the fact.

The development server binds to localhost by default. Do not expose development routes directly to an untrusted network.

## Windows agent

Install the independent endpoint dependencies and run a native overlay probe:

```powershell
.\.venv\Scripts\python.exe -m pip install -r desktop_agent/requirements.txt
.\.venv\Scripts\python.exe run_desktop_agent.py --self-test
```

With the local server running in its development configuration, launch a synthetic identity:

```powershell
.\.venv\Scripts\python.exe run_desktop_agent.py --server http://127.0.0.1:8000 --user-id 1234 --machine DEMO-WS-01 --profile adaptive
```

Use only test IDs assigned for this experiment. In an authenticated environment, enroll the device, supply the appropriate registry and seat tokens via approved configuration, and never commit them. Use `desktop_agent/stegalight_agent.example.json` as the configuration shape.

Build the standalone Windows agent locally:

```powershell
.\scripts\build_agent_exe.ps1
.\dist\StegaLightAgent.exe --self-test
```

The build is not a signed installer or independently certified deployment. The managed-mode watchdog/autostart scripts should only be used by an authorized administrator who has tested removal, upgrade and recovery procedures.

## Container and private deployment

The provided Dockerfile expects both frozen model files in `artifacts/` when building. Copy `.env.example` to `.env`, create unique high-entropy secrets, and validate all settings (particularly authentication, proxy trust, webhook destinations and evidence signing). Do not use the placeholder values in the example. Keep `.env` private.

```powershell
Copy-Item .env.example .env
# Edit .env before starting the server.
docker compose build
docker compose up -d
docker compose ps
```

Compose binds the application to loopback and persists the SQLite database in a volume. Adapt `deploy/Caddyfile` to your actual DNS, TLS and proxy topology, restrict network access, and test session revocation, quotas, backups, restores and webhook behavior. Review [SECURITY.md](../SECURITY.md) before handling real evidence.

## Troubleshooting

- **Missing checkpoint/metrics**: verify both names and their SHA-256 digests; see the model card.
- **Native overlay error**: run `--self-test` from an interactive Windows desktop and record OS build, monitor settings and error messages.
- **Slow inference or HTTP 503**: verify model/device availability, GPU memory and concurrent jobs; avoid promising benchmark latency on unfamiliar hardware.
- **Decode miss**: try an authorized manual quadrilateral in the portal. Preserve the original input and report misses rather than discarding them.
- **Authentication errors**: verify server policy and enrollment, not by disabling controls in production.

