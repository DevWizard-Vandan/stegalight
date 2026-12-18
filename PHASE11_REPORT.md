# StegaLight — Phase 11 Production Hardening & Real-Lens Robustness Report

**Status:** **COMPLETE — 332/332 Tests Passing, 23 Protected Phase 1–3 Hashes Intact, Agent Self-Test Verified**  
**Workspace:** `<repository-root>`  
**Audit / Hardening Scope:** Real-lens piecewise display folding, EXIF-stripped rotation recovery, strict production lockdown, session revocation, private-LAN SIEM webhook support, CUDA OOM `503` recovery, offline signed forensic evidence bundles, Enterprise Docker/Caddy/Backup Ops Pack, OpenCV Windows ORB thread/OpenCL hardening, and 50-seat concurrent E2E stress verification.

---

## 1. Protected Phase 1–3 Baseline Integrity

Zero files inside `/steganet_ml/`, `/core_crypto_ecc/`, `artifacts/steganet_phase3.pt`, or `artifacts/phase3_metrics.json` were modified. All **23 protected SHA-256 hashes** were re-verified immediately before the final 332/332 test run:

| File | Verified SHA-256 |
|---|---|
| `artifacts/phase3_metrics.json` | `93540C52E3B1BBF2C25AB7354439C0A628AB0E51BAB7727AD898807F82C9B63C` |
| `artifacts/steganet_phase3.pt` | `F90903093BB318E1BF84ED26A5F234FF9A2956620E2DE98B14A70A1DC13637E6` |
| `core_crypto_ecc/__init__.py` | `66C302C845DDD744742443F1410C4A4D90ADFC8BB3E01B3268D8DDE8B54E7F3D` |
| `core_crypto_ecc/optical_dsss.py` | `B525E801561FF719C1D925E8F1E919007E92CCE810E2B9771CDCF66CD7233C3A` |
| `core_crypto_ecc/payload.py` | `6C51F9C795E25742915C055C913AA8360891EEF773FFD0FE6C810C54EB77B4E1` |
| `steganet_ml/*.py` (all 18 modules) | Unchanged (18/18 exact matches in final verification) |

---

## 2. Phase 11 Upgrades Implemented & Verified

### Upgrade 1 — Piecewise Radial-Lens Folding & EXIF-Stripped `90° / 180° / 270°` Recovery
- **Piecewise Display Folder (`decoder_api/display_fold.py`, `decoder_api/service.py`)**:
  - Extended `_canvas_points` / `_choose_pose` with anisotropic aspect/shear search and extracted `_sample_region` / `_readout_folded`.
  - Added `fold_display_piecewise`: partitions rectified displays (`>= 1024 px` wide) into overlapping `~640×640` sub-regions, locally refines geometry per patch to resist `1%–3%` radial lens barrel/pincushion distortion and aspect drift, weights sub-regions by `(max(0.25, pilot_r) ** 2) * glare_mean`, coherently fuses the phase-aligned denoised fields, and executes one gated Phase-3 ECC decision (`HD <= 20`). Non-overlapping unique tile equivalents are bounded to physical display coverage (`unique_equiv <= (H*W / 256^2) * max(1, avg_scale^2)`).
- **EXIF-Stripped Orientation Recovery (`decoder_api/service.py`)**:
  - When `0°` decode returns `detected: false`, `_decode_rotated_orientations` screens rotated candidates (`90°`, `270°`, `180°`, prioritizing `90°`/`270°` on portrait inputs) under the same Phase-3 `HD <= 20` gate (`allow_piecewise=False`), reporting `applied_rotation_deg` (`0 | 90 | 180 | 270`) in response metrics with `0` false positives across unmarked controls.

### Upgrade 2 — Security Lockdown, Session Revocation, Private-LAN SIEM & CUDA OOM Recovery
- **Production Lockdown (`decoder_api/app.py`)**:
  - Setting `STEGALIGHT_PRODUCTION_MODE=1` validates at startup that `STEGALIGHT_ADMIN_KEY`, `STEGALIGHT_REGISTRY_TOKEN`, and `STEGALIGHT_TENANT_KEY` are each `>= 24` characters (raising `RuntimeError` otherwise) and disables demo routes (`/demo-screen`, `/web_sdk/stegalight-sdk.js`, `/cinema-demo`, `/api/cinema/reference`, `/api/cinema/presets`) and `/optibridge` (`403` unless `STEGALIGHT_ENABLE_OPTIBRIDGE=1`).
- **Server-Side Session Revocation (`decoder_api/admin_api.py`, `decoder_api/admin_store.py`)**:
  - Added persisted revocation state (`epoch` + `revoked_tokens`) checked on cookie validation, revoking active cookies on `POST /api/admin/logout` and invalidating all outstanding admin sessions on `POST /api/admin/logout-all`.
- **Private-LAN SIEM Webhooks & Hardening (`decoder_api/siem_webhook.py`)**:
  - Added opt-in `STEGALIGHT_WEBHOOK_ALLOW_PRIVATE=1` for RFC-1918 enterprise SIEM collectors while keeping `169.254.0.0/16`, IPv4-mapped `::ffff:169.254.169.254`, `fe80::`, multicast, unspecified, reserved, and untrusted loopback IPs strictly blocked (`_validate_ip`). Enforced `DELIVERY_WALL_TIMEOUT_S = 6.0` across resolved IPs and printable-ASCII CRLF validation (`_validate_authorization`).
- **CUDA OOM Recovery (`decoder_api/service.py`, `cinema_engine/video_pipeline.py`, `decoder_api/app.py`)**:
  - `ServiceBusyError` catches `torch.cuda.OutOfMemoryError`, calls `torch.cuda.empty_cache()`, and returns HTTP `503` with `Retry-After: 5`.
- **Windows OpenCV ORB Threading / OpenCL Stabilization (`cinema_engine/registration.py`)**:
  - Disabled OpenCV OpenCL (`cv2.ocl.setUseOpenCL(False)`) and ran `ORB.detectAndCompute` on contiguous `uint8` frames with `cv2.setNumThreads(0)` inside `_ORB_LOCK`, eliminating intermittent Windows access violations during concurrent FastAPI/CUDA video decoding.

### Upgrade 3 — Offline-Verifiable Signed Forensic Evidence Bundles
- Added `decoder_api/evidence_bundle.py` (`derive_bundle_key`, `canonical_evidence_bytes`, `build_evidence_bundle`) with domain-separated `HMAC-SHA256` (`STEGALIGHT-EVIDENCE-BUNDLE-KEY-V1` / `STEGALIGHT-BUNDLE-V1:`) and canonical `bundle_sha256`.
- Exposed `GET /api/admin/incidents/{case_id}/bundle` in `decoder_api/admin_api.py` and added `Export Signed JSON Bundle` controls in `decoder_api/static/admin.js` and the forensic certificate view (`decoder_api/static/certificate.css`, `decoder_api/admin_api.py`).
- Added standalone zero-dependency verifier [`scripts/verify_evidence_bundle.py`](scripts/verify_evidence_bundle.py) supporting offline canonical hash, `HMAC-SHA256` signature, and original media SHA-256 + byte-size verification.

### Upgrade 4 — Enterprise Deployment Ops Pack
- [`Dockerfile`](Dockerfile): Non-root `stegalight` container with `ffmpeg`, `/api/health` check, and `uvicorn --proxy-headers`.
- [`docker-compose.yml`](docker-compose.yml): Persistent volume `/app/data`, localhost binding, production env defaults, and commented NVIDIA GPU reservation.
- [`.env.example`](.env.example): Documented configuration template for keys, TLS proxy headers, WAL SQLite path, and private SIEM webhooks.
- [`deploy/Caddyfile`](deploy/Caddyfile): HTTPS reverse proxy with HSTS, `X-Content-Type-Options`, `Referrer-Policy`, `100MB` body limit, and forwarded headers.
- [`scripts/backup_database.ps1`](scripts/backup_database.ps1): WAL-safe SQLite online `backup()` API snapshot + `PRAGMA integrity_check` + `.sha256` manifest + 14-backup rotation (verified live against a WAL SQLite DB, exit code `0`).

---

## 3. Real Hardware Capture Verification (`artifacts/real_captures/`)

Replaying real smartphone and WhatsApp captures demonstrates both the piecewise radial-lens SNR lift and strict false-positive control:

| Capture | Outcome | Key Metrics |
|---|---|---|
| `20261122_154034.mp4` | `detected=True` (`hd=0`) | `user_id=1024`, `pilot_z=9.1762`, `in_band=1.5801`, `presence=0.9997` |
| `20261122_154054.jpg` | `detected=True` (`hd=0`) | `user_id=1024`, `pilot_z=9.0965`, `in_band=1.8933`, `presence=0.9832` |
| `20261128_140622.jpg` | `detected=True` (`hd=0`) | `user_id=4829`, `pilot_z=9.1506`, `in_band=1.8992`, `presence=0.9468` |
| `677b6140-feca-49ad-8ef0-193031a06d54.jpeg` | `detected=True` (`hd=20`) | `user_id=1024`, `pilot_z=6.6802` (piecewise `display_fold`: `7.9329`), `in_band=1.2098`, `presence=0.8906` |
| `20261128_141421.jpg` | `detected=False` (screen carrier strongly amplified) | Piecewise `display_fold`: `pilot_z=6.7388` (up from rigid Phase 10 `4.0388`), `in_band=1.0084`, `presence=0.8269`, `tiles_folded=66`, `tile_equivalents=35.156` (`raster=1920x1200`) |
| `c55a31fb-0702-4ccc-a939-b8e69592b482.jpeg` | `detected=False` (carrier isolated) | Piecewise `display_fold`: `pilot_z=7.1068`, `in_band=1.1143`, `presence=0.9725`, `tiles_folded=54`, `tile_equivalents=10.996` (`raster=1280x563`) |
| `WhatsApp Video 2026-11-22 at 11.36.53 PM.mp4` | `detected=False` | `pilot_z=4.0471` |
| `WhatsApp Video 2026-11-22 at 4.34.02 PM.mp4` | `detected=False` | `pilot_z=4.2823` |

---

## 4. Final Verification Summary

- **Full Test Suite (`.\.venv\Scripts\python.exe -m pytest -v`)**: **332 passed, 0 failed, 0 skipped** (`2520.81s`), covering Phases 1–11 including `tests/test_security_audit_patches.py` and all 11 E2E/stress tests in `tests/test_phase11_production_e2e.py`.
- **Packaged Windows Agent (`dist/StegaLightAgent.exe`)**:
  - SHA-256: `DB74709390521D51F271DF863195092CF1CACBA671B56BB435DC071ADF079FD8`
  - `.\dist\StegaLightAgent.exe --self-test`: Exited `0` (`Layered overlay passed on 1920x1200 at (0, 0)`).
- **23 Protected Phase 1–3 SHA-256 Hashes**: **23/23 intact**.
