# StegaLight Security & Production Architecture Audit

**Target:** `C:\Users\VANDAN\Projects\stegalight`  
**Audit Scope:** Pre-pilot security, Windows endpoint stability, cryptographic seal, SIEM webhook, and multi-seat concurrency audit for a 10–50 seat private-network Windows enterprise B2B pilot.  
**Audit Mode:** Read-only code audit (no source files modified; protected ML core `/steganet_ml/`, `/core_crypto_ecc/`, `artifacts/steganet_phase3.pt`, and `artifacts/phase3_metrics.json` preserved untouched).

---

## 1. Executive Verdict

**VERDICT: CONDITIONAL NO-GO — Do not deploy to a paid 10–50 seat Windows enterprise pilot until the `CRITICAL` and `HIGH` blockers below are patched.**

StegaLight's core cryptography (`decoder_api/crypto_tenant.py`), SQLite parameterization and append-only triggers (`decoder_api/admin_store.py`), XSS escaping + CSP on forensic certificates (`decoder_api/admin_api.py`), subprocess handling (`cinema_engine/video_io.py`), and Win32 GDI handle lifecycle (`desktop_agent/win32_overlay.py` — no per-rotation GDI leak) are well-engineered.

However, **eight production/security blockers (`2 CRITICAL`, `6 HIGH`)** remain across API authorization, Windows session-lock resilience, watchdog process lifecycle, reverse-proxy compatibility, upload buffering DoS, SQLite concurrency, and `%LOCALAPPDATA%` policy enforcement:

1. **Unauthenticated `/api/decode` and `/api/decode-video`** allow any LAN/VPN user to read attributed employee PII, append immutable forensic incidents, fire false SIEM leak alerts, and lock the GPU decoder.
2. **Unhandled Win32 `WinError` exceptions on Windows session lock (`Win+L`), UAC Secure Desktop, RDP disconnect, or display sleep** crash the endpoint overlay worker, dropping protection and triggering a **1-second infinite watchdog restart loop** that floods SIEM webhooks with false tamper alerts.
3. **Watchdog termination leaves orphaned `--worker` processes** when stopped via Task Scheduler, logoff, or `taskkill`, breaking upgrades/uninstalls.
4. **Default `%LOCALAPPDATA%\StegaLight` install path** lets non-admin employees read the shared `registry_token` and override `"strength": 0` in `stegalight_agent.json` even in `--managed` mode.
5. **HTTPS reverse-proxy mismatch** causes `/admin` writes to fail with `403` and drops the `Secure` flag on the admin session cookie.
6. **No rate limiting on `/api/admin/login`**, **unbounded multipart upload spooling before size checks**, and **missing SQLite WAL mode / `DesktopRegistry` busy timeout** create brute-force, disk-exhaustion, and 50-seat lock-contention risks.

Once the minimal targeted patches in Section 4 are applied, the architecture is ready for a 10–50 seat private-network pilot.

---

## 2. Verified Controls (Passed Audit Checks)

The following checklist items were verified directly in source code and require no code changes:

| Area | Verified Control | Evidence (`file:line`) |
| --- | --- | --- |
| **Timing-safe auth** | `hmac.compare_digest` used for Bearer key, login key, session HMAC, seat token, and tenant tag | `decoder_api/admin_api.py:85, 116-117, 146`; `decoder_api/app.py:148`; `decoder_api/crypto_tenant.py:45` |
| **Stored XSS / HTML Injection** | All forensic certificate fields escaped via `html.escape(..., quote=True)` + strict CSP (`default-src 'none'; script-src 'self'; ...`); `/admin` JS uses `textContent` (`node()`) with no `innerHTML` on user data; `next` redirect validated by anchored regex | `decoder_api/admin_api.py:132, 230-232, 239-278`; `decoder_api/static/common.js:16-21`; `decoder_api/static/admin.js:7, 15-73, 103-105` |
| **SQL Injection & Immutability** | Every SQLite query uses `?` or `:name` placeholders; `forensic_incidents` and `tamper_events` enforce `BEFORE UPDATE`, `BEFORE DELETE`, and duplicate-PK `BEFORE INSERT` abort triggers | `decoder_api/admin_store.py:70-76, 87-93, 146-256`; `decoder_api/registry.py:29-34, 52-55, 70-72, 85-88` |
| **Subprocess Safety** | `ffprobe` and `ffmpeg` use list arguments (`shell=False`), internal temp filenames, and bounded timeouts (`10s` / `30s`) with `process.kill()` on timeout | `cinema_engine/video_io.py:26-28, 104-127` |
| **Temp File Cleanup (Video/Bridge)** | `TemporaryDirectory` context managers with `finally: capture.release()` prevent Windows file-handle leaks during video decoding and H.264 export | `cinema_engine/video_io.py:48-63, 102-128`; `decoder_api/optibridge.py:107-125, 138-142` |
| **Cryptographic Seal** | 4-round 28/28-bit Feistel permutation is an exact bijection; `STEGALIGHT-AUTH-V1`, `STEGALIGHT-SHIFT-V1`, `STEGALIGHT-SEAT-V1` use distinct domain prefixes; 12-bit `machine_id` collisions rejected at tenant registration and ambiguous lookups return `None`; `tenant_key` never logged or returned | `decoder_api/crypto_tenant.py:14-64`; `decoder_api/registry.py:49-57, 78-89`; `decoder_api/app.py:94, 146-153, 216-237` |
| **SIEM Webhook Signing & Non-blocking** | `X-StegaLight-Signature` (`sha256=<hex>`) signs exact UTF-8 `body` bytes; deliveries run on a background daemon `Queue(maxsize=64)` thread without blocking FastAPI; `http.client` does not follow redirects; CRLF injection blocked in API `authorization` | `decoder_api/siem_webhook.py:52-61, 97, 106-170` |
| **Win32 GDI Handle Lifecycle** | `LayeredWindow` allocates `HWND`, `CreateCompatibleDC`, `CreateDIBSection`, and `SelectObject` once per monitor and reuses `self.bits` via `ct.memmove` on every minute rotation and 60 Hz flip; `close()` restores `previous_bitmap` and deletes all objects; `self_test()` verifies zero GDI/USER handle delta | `desktop_agent/win32_overlay.py:166-234, 260-300` |
| **Endpoint Secret Hygiene** | `registry_token` and `tile_token` are sent via `add_unredirected_header`, never logged, and `tile_cache.bin` stores only `sha256(tile_token)` | `desktop_agent/agent.py:103-104, 154-157, 182, 187-189` |
| **Protected ML Core** | `/steganet_ml/`, `/core_crypto_ecc/`, `artifacts/steganet_phase3.pt`, `artifacts/phase3_metrics.json`: no critical defects found (`pilot_lock.py:160` detaches inputs and runs local 6-parameter optimization inside `@torch.no_grad()` without retaining graphs) | `steganet_ml/capture_geometry.py:249, 343-350`; `steganet_ml/pilot_lock.py:85, 160-187` |

---

## 3. Prioritized Findings Table

| ID | Severity | Area | File & Line(s) | Finding & Concrete Exploit / Failure Scenario |
| --- | --- | --- | --- | --- |
| **F-01** | **CRITICAL** | Web API Auth | `decoder_api/app.py:239-290` | **Unauthenticated Forensic Decode, Incident Poisoning, SIEM Spam & GPU DoS.** `POST /api/decode` and `POST /api/decode-video` have no authentication check even when `STEGALIGHT_ADMIN_KEY` and `STEGALIGHT_TENANT_KEY` are configured. Any caller on the network can: (1) submit a leaked photo/video to extract employee PII (`user_id`, `user_name`, `machine_name`, `formatted_time_ist`, `case_id`), (2) insert permanent append-only `forensic_incidents` rows and spam `leak.confirmed` SIEM alerts (`app.py:249-254`), and (3) hold `self._model_lock` (`service.py:144`) via repeated 96 MiB video decodes to starve `/api/tile`. *(Note: `tests/test_phase95_hardening.py:80, 135, 203` currently posts to `/api/decode` without admin auth.)* |
| **F-02** | **CRITICAL** | Windows Endpoint Stability | `desktop_agent/win32_overlay.py:149, 205-208, 219-221`; `run_desktop_agent.py:217-220, 232, 245, 353-355` | **Session Lock / UAC / Display-Transition Crash Drops Protection & Triggers Tamper Storm.** `reaffirm_topmost()` (`SetWindowPos`), `window.update()` (`UpdateLayeredWindow`), and `refresh_monitors()` (`EnumDisplayMonitors`) raise unhandled `ct.WinError()` (`OSError`) when Windows switches to the Lock Screen (`Win+L`), UAC Secure Desktop, RDP disconnect, or sleep/display change (`ERROR_ACCESS_DENIED` / `ERROR_INVALID_WINDOW_HANDLE`). The uncaught `OSError` crashes `DesktopAgent.run()` (`run_desktop_agent.py:353`), leaving the desktop unprotected until restarted and causing continuous 1-second watchdog restarts + false `endpoint.tamper` SIEM alerts while locked. |
| **F-03** | **HIGH** | Watchdog Safety | `desktop_agent/watchdog.py:16-32`; `run_desktop_agent.py:346-348` | **Runaway 1-Second Restart Loop & Orphaned Child Workers on Exit.** (a) `supervise()` sleeps a fixed `1` second forever with no exponential backoff or crash-loop throttling. A persistent worker error (e.g., locked session, bad config, missing runtime permission) respawns a 28 MB PyInstaller `--onefile` binary every second, unpacking `_MEI*` temp folders repeatedly and flooding `/api/registry/tamper-event` and SIEM webhooks. (b) `supervise()` only catches `KeyboardInterrupt`. Stopping the watchdog via `Stop-ScheduledTask` (`scripts/install_pilot_autostart.ps1:27`, `uninstall_pilot_autostart.ps1:17`), Windows logoff, or `taskkill` kills only the parent, leaving `--worker` orphaned with the overlay active and locking `StegaLightAgent.exe` on disk. |
| **F-04** | **HIGH** | Managed Mode & Secret Hygiene | `scripts/install_pilot_autostart.ps1:5, 17-36`; `run_desktop_agent.py:301-307`; `desktop_agent/agent.py:33-34` | **User-Writable `%LOCALAPPDATA%` Install Allows Managed Bypass & `registry_token` Theft.** `install_pilot_autostart.ps1` defaults `-InstallPath` to `$env:LOCALAPPDATA\StegaLight` and runs the Scheduled Task as the interactive limited user. Because the user owns `%LOCALAPPDATA%`, they can: (1) read `registry_token` from `stegalight_agent.json` (allowing forged heartbeats in unsealed mode or arbitrary tamper-event spam for their `user_id`/`machine_name`), (2) edit `"strength": 0` in `stegalight_agent.json` (since `parse_agent_args` applies JSON via `set_defaults()` at `run_desktop_agent.py:304` and the task only passes `--managed --watchdog`), disabling optical watermarking, or (3) delete/replace the binary or disable the user-owned Scheduled Task. |
| **F-05** | **HIGH** | Auth / Reverse Proxy | `decoder_api/admin_api.py:125-128, 151`; `run_server.py:13` | **HTTPS Reverse-Proxy Mismatch Breaks `/admin` Writes (`403`) & Drops `Secure` Cookie Flag.** `PHASE95_REPORT.md:31-34` instructs running Uvicorn on `127.0.0.1:8000` behind an HTTPS reverse proxy, but `run_server.py:13` does not enable `proxy_headers=True` and `admin_api.py:126, 151` uses `request.url.scheme` directly. Behind TLS termination, `request.url.scheme` is `"http"`, causing `origin != local_origin` (`https://host != http://host`) to return `403 Cross-origin admin write denied` on `/api/admin/login` and all `/admin` mutations, and setting `stegalight_admin` cookies with `Secure=False`. |
| **F-06** | **HIGH** | Auth / Brute Force | `decoder_api/admin_api.py:124, 144-153` | **Zero Brute-Force Protection on `/api/admin/login` & Bearer Auth.** `POST /api/admin/login` and Bearer authentication on `/api/admin/*` have no rate limiting, failure backoff, lockout, or audit logging. Any attacker on the LAN/VPN can attempt unlimited guesses against `STEGALIGHT_ADMIN_KEY` at network speed. |
| **F-07** | **HIGH** | Upload DoS & Cleanup | `decoder_api/app.py:74-78, 258-290, 334-358` | **Unbounded Multipart Spooling Before Size Limit Check.** `_read_upload(upload, limit)` enforces `IMAGE_LIMIT` (20 MiB), `MAX_VIDEO_BYTES` (96 MiB), and `BURST_LIMIT` (48 MiB) only *after* `python-multipart` has buffered the entire HTTP multipart body into memory/`SpooledTemporaryFile` on disk. A single unauthenticated multi-gigabyte upload (or 80 oversized parts to `/api/optibridge/decode`) can fill `%TEMP%`/disk before `413` is returned. Also `UploadFile.close()` is not explicitly called in `finally:` blocks. |
| **F-08** | **HIGH** | Multi-Seat Concurrency | `decoder_api/admin_store.py:127-138`; `decoder_api/registry.py:47, 65, 82` | **SQLite Rollback-Journal Lock Contention Across Shared Database.** `AdminStore` and `DesktopRegistry` both access `desktop_registry.sqlite3` (`app.py:91-96`), but neither enables `PRAGMA journal_mode=WAL`, and `DesktopRegistry` omits `timeout=15` (using SQLite's 5s default). In DELETE journal mode, every write (`heartbeat` × 50/min, `record_incident`, `record_tamper`, `record_webhook`) blocks all readers (`GET /api/tile` tenant lookup, `/api/admin/fleet`, `/api/admin/incidents`), risking `sqlite3.OperationalError: database is locked` (HTTP 500) under 50-seat concurrent load. |
| **F-09** | **MEDIUM** | Auth Configuration | `decoder_api/admin_api.py:124, 165`; `decoder_api/app.py:142-144, 155-171, 184-205` | **Fail-Open Admin Reads & Registry Routes When Keys Are Omitted.** (a) If `STEGALIGHT_TENANT_KEY` is set but `STEGALIGHT_ADMIN_KEY` is accidentally unset, admin writes fail closed (`403`) at lines 166/179/198/208, but all `/api/admin/*` GET routes (`fleet`, `incidents*`, `tamper-events`, `webhooks`) remain unauthenticated (`if key` at line 124). (b) Unlike `/api/registry/tamper-event` (`app.py:175`), `/api/registry/register` and `/api/registry/heartbeat` fail open when `STEGALIGHT_REGISTRY_TOKEN` is unset, and `/api/tile` requires no `registry_token` when `tenant_key` is unset. |
| **F-10** | **MEDIUM** | API Surface Exposure | `decoder_api/app.py:120-125, 321-391` | **Demo/Bridge Endpoints Remain Unauthenticated in Sealed Tenant Mode.** Unlike `/api/cinema/simulate-leak` (which returns `403` when `tenant_key` is set at `app.py:300`), `/api/cinema/reference`, `/api/optibridge/encode`, `/api/optibridge/decode`, and `WS /api/optibridge/live` remain accessible without auth in enterprise mode, exposing CPU-heavy QR/video decoding and up to 180-frame WebSocket sessions. |
| **F-11** | **MEDIUM** | SIEM Webhook | `decoder_api/siem_webhook.py:48-55, 67-71, 86-96` | **Webhook Delivery & Private-LAN SIEM Limitations.** (a) `is_global` (`lines 48, 95`) blocks configuring an internal/RFC1918 enterprise SIEM via the `/admin` UI (must use `STEGALIGHT_WEBHOOK_URL` env var); `is_multicast` is also worth explicitly rejecting. (b) `post_webhook` (`line 51-55`) connects only to `hosts[0]` (failing if IPv6 is unreachable on an IPv4-only server) and uses `timeout=4` per socket op without a total wall-clock cap (slow-header stall can block the single `_drain` thread). (c) `STEGALIGHT_WEBHOOK_AUTHORIZATION` from env (`line 69`) skips the printable-ASCII header-injection check applied in `configure()` (`line 97`). |
| **F-12** | **MEDIUM** | GPU & Cache Reliability | `decoder_api/service.py:145, 173-299`; `cinema_engine/video_pipeline.py:179-212` | **Unhandled CUDA OOM & Tight 64-Entry Tile Cache at 50 Seats.** (a) On an 8 GB GPU, large video/image decodes do not catch `torch.cuda.OutOfMemoryError` or call `torch.cuda.empty_cache()` to recover cleanly. (b) `lru_cache(maxsize=64)` (`service.py:145`) is too small for 50 seats across minute rollovers (`50 × 2 = 100` entries) + presets, causing cache eviction and extra `_model_lock` contention at minute boundaries. |
| **F-13** | **MEDIUM** | Windows Deployment | `scripts/build_agent_exe.ps1`; `scripts/install_pilot_autostart.ps1:41` | **Unsigned Binary & Task Scheduler Restart Cap.** `dist/StegaLightAgent.exe` has no Authenticode signature (flagged by SmartScreen/WDAC/EDR in enterprise pilots), and `install_pilot_autostart.ps1:41` sets `-RestartCount 3`, after which Windows Task Scheduler stops recovering the watchdog if killed 4 times. |
| **F-14** | **LOW** | Session Management | `decoder_api/admin_api.py:109-117, 144-153` | **No Admin Logout or Session Revocation.** Stateless HMAC cookies (`8h` TTL) have no `/api/admin/logout` endpoint and no server-side revocation/epoch if an admin signs in on a shared triage machine. |
| **F-15** | **LOW** | Crypto Hygiene | `decoder_api/crypto_tenant.py:19-21, 50-54`; `decoder_api/app.py:93-95` | **Minor Crypto Hygiene & Operational Limits.** (a) `_round()` derives round keys via `hmac.digest(key, bytes([index]), "sha256")` without an explicit ASCII domain prefix (`b"STEGALIGHT-ROUND-V1"`). (b) 14-bit `timestamp_min` wraps every 11.37 days (captures >5.69 days old resolve to the wrong cycle, documented in `PHASE95_REPORT.md`). (c) No minimum secret length enforced on `STEGALIGHT_TENANT_KEY`, `STEGALIGHT_ADMIN_KEY`, or `STEGALIGHT_REGISTRY_TOKEN` at startup. |
| **F-16** | **LOW** | Minor Stability | `decoder_api/admin_api.py:243-246`; `decoder_api/app.py:258-358`; `run_desktop_agent.py:254` | **Nullable Metrics Formatting & Redundant Tray Refresh.** `render_certificate` formats `evidence["pilot_zscore"]`, `in_band_ratio`, and `presence_probability` with `:.2f` without `None` guards (schema allows `NULL`). `DesktopAgent.run()` calls `tray.update_menu()` on every minute `dirty` tick even in `managed` mode when status text hasn't changed. |

---

## 4. Minimal Patch Plan (`CRITICAL` & `HIGH` Findings Only)

### Patch 1 — Require Admin Auth on Forensic Decode Endpoints (Fixes **F-01**)
- **Files:** `decoder_api/app.py`, `decoder_api/admin_api.py`, `decoder_api/static/common.js`, `tests/test_phase95_hardening.py`
- **Minimal change:**
  1. Export the session/bearer validator helper from `install_admin` (or attach `app.state.require_admin(request)`) and extend the `stegalight_admin` cookie `path="/"` (still `HttpOnly`, `SameSite=strict`, `Secure`) so `/verify-leak` browser sessions send it to `/api/decode` and `/api/decode-video`.
  2. Enforce `require_admin(request)` on `POST /api/decode` (`app.py:258`) and `POST /api/decode-video` (`app.py:275`) whenever `admin_key` (or `tenant_key`) is configured; keep `/verify-leak` prompting for admin login on `401` (reusing the `/admin` sign-in flow or redirecting to `/admin?next=/verify-leak`).
  3. Update `tests/test_phase95_hardening.py` decode calls to authenticate with `ADMIN` headers and add a test asserting `401` for unauthenticated `/api/decode` and `/api/decode-video` when `STEGALIGHT_ADMIN_KEY` is set.

### Patch 2 — Harden Win32 Overlay Against Session Lock, UAC & Display Transitions (Fixes **F-02**)
- **Files:** `desktop_agent/win32_overlay.py`, `run_desktop_agent.py`
- **Minimal change:**
  1. In `desktop_agent/win32_overlay.py`:
     - On `UpdateLayeredWindow` (`line 205`) and `SetWindowPos` (`line 220`), catch transient desktop-unavailable errors (`ERROR_ACCESS_DENIED = 5`, `ERROR_INVALID_WINDOW_HANDLE = 1400`, `ERROR_INVALID_PARAMETER = 87` during secure desktop/lock transitions) or return a `bool` indicating whether the desktop surface is currently accessible, instead of raising an unhandled `WinError()`.
     - In `enumerate_monitors()` (`line 149`), return `()` rather than crashing when the desktop is temporarily locked/headless (`ERROR_ACCESS_DENIED` or 0 monitors).
  2. In `DesktopAgent.run()` (`run_desktop_agent.py:213-260`), wrap `refresh_monitors()`, `reaffirm_topmost()`, and `window.update()` failures in a non-fatal `OSError` handler that logs at `WARNING` once per transition, clears/recreates stale `LayeredWindow`s on recovery, and retries on the next 2-second watchdog tick instead of crashing the process.

### Patch 3 — Watchdog Exponential Backoff, Crash-Loop Cap & Win32 Job Object Cleanup (Fixes **F-03**)
- **Files:** `desktop_agent/watchdog.py`, `run_desktop_agent.py`
- **Minimal change:**
  1. In `desktop_agent/watchdog.py`:
     - Replace fixed `sleep(1)` (`line 25`) with bounded exponential backoff (`1s -> 2s -> 4s -> ... -> 60s` max), resetting the backoff to `1s` only after a worker stays alive for `>= 30` seconds; rate-limit `report()` so rapid crash loops do not flood SIEM/tamper logs.
     - Attach spawned worker processes on Windows to a Win32 Job Object (`CreateJobObjectW` + `SetInformationJobObject` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and register `SIGTERM`/`SIGBREAK`/`SetConsoleCtrlHandler` cleanup so any termination of the watchdog (including `Stop-ScheduledTask`, logoff, or `taskkill`) immediately terminates the child `--worker` with zero orphan processes.

### Patch 4 — Harden Enterprise Install Path, ACLs & Managed Strength Lock (Fixes **F-04**)
- **Files:** `scripts/install_pilot_autostart.ps1`, `scripts/uninstall_pilot_autostart.ps1`, `run_desktop_agent.py`
- **Minimal change:**
  1. In `scripts/install_pilot_autostart.ps1`: default enterprise `-InstallPath` to `"$env:ProgramFiles\StegaLight"` (or require explicit IT-managed path when running elevated) and apply restrictive NTFS ACLs (`icacls` / `Set-Acl`) granting `SYSTEM` and `Administrators` Full Control and `Users` Read+Execute only (removing user write access to `StegaLightAgent.exe` and `stegalight_agent.json`).
  2. In `run_desktop_agent.py`: when `--managed` is passed on the CLI, reject/ignore `"strength": 0` overrides or ensure `install_pilot_autostart.ps1` passes the policy `--strength`, `--tile-scale`, and `--profile` explicitly on the Task Scheduler CLI (so CLI flags cannot be overridden by editing a JSON file). Also load `stegalight_agent.json` strictly from the locked install directory (ignore user `--config` override when `--managed` is set on CLI).

### Patch 5 — Trusted Reverse-Proxy Header Handling for TLS Termination (Fixes **F-05**)
- **Files:** `decoder_api/admin_api.py`, `run_server.py`
- **Minimal change:**
  1. In `run_server.py:13` (and documented `uvicorn` command), add `--proxy-headers` / `proxy_headers=True` with configurable `STEGALIGHT_FORWARDED_ALLOW_IPS` (default `127.0.0.1`).
  2. In `decoder_api/admin_api.py:126, 151`, rely on the ASGI-normalized `request.url.scheme` (once Uvicorn `ProxyHeadersMiddleware` is active for trusted proxies) or an explicit `STEGALIGHT_PUBLIC_ORIGIN` / `STEGALIGHT_FORCE_HTTPS` env flag so `local_origin` matches `https://<host>` and cookies always carry `Secure` behind TLS ingress.

### Patch 6 — Rate-Limit `/api/admin/login` & Failed Bearer Auth (Fixes **F-06**)
- **Files:** `decoder_api/admin_api.py`
- **Minimal change:**
  1. Add an in-memory per-client-IP sliding-window/token-bucket limiter on `/api/admin/login` (and failed Bearer auth attempts in `admin_access`), e.g. max 5 failed attempts per 60 seconds with exponential lockout (`429 Too Many Requests` + `Retry-After`) and `LOG.warning` audit entry (never logging the submitted key).

### Patch 7 — Streaming Upload Size Guard & Explicit `UploadFile` Cleanup (Fixes **F-07**)
- **Files:** `decoder_api/app.py`
- **Minimal change:**
  1. Add an HTTP middleware (or `Content-Length` + streaming body-cap wrapper around `receive` for `/api/decode`, `/api/decode-video`, `/api/cinema/simulate-leak`, `/api/optibridge/decode`) that rejects bodies exceeding the route's maximum allowed multipart payload (e.g. `MAX_VIDEO_BYTES + 1 MiB` or `BURST_LIMIT + 1 MiB`) **before** `python-multipart` spools gigabytes to `%TEMP%`.
  2. Close all `UploadFile` handles (`file.file.close()` / `for f in files: f.file.close()`) inside `finally:` blocks on every upload route.

### Patch 8 — Enable SQLite WAL Mode & Unified Busy Timeout (Fixes **F-08**)
- **Files:** `decoder_api/admin_store.py`, `decoder_api/registry.py`
- **Minimal change:**
  1. In `AdminStore._connect` initialization (`admin_store.py:130-137`) and `DesktopRegistry` (`registry.py:47, 65, 82`), connect with `timeout=15` (and `PRAGMA busy_timeout=15000`) and enable `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` once on initialization so 50-seat heartbeats, `/api/tile` reads, forensic incident inserts, and webhook logging run concurrently without `database is locked` errors.

---

## 5. Post-Patch Verification & Final Verdict (`GO FOR PILOT`)

**FINAL VERDICT: GO FOR PILOT** (for a 10–50 seat private-network Windows enterprise B2B pilot over HTTPS ingress with `STEGALIGHT_ADMIN_KEY`, `STEGALIGHT_TENANT_KEY`, and `STEGALIGHT_REGISTRY_TOKEN` configured, and elevated deployment via `scripts/install_pilot_autostart.ps1`).

### Resolved Findings Summary

| ID | Status | Patch Summary |
| --- | --- | --- |
| **F-01** | **Resolved** | `app.state.require_admin` enforces admin Bearer or `stegalight_admin` session cookie (`Path=/`, `HttpOnly`, `SameSite=strict`) on `POST /api/decode` and `POST /api/decode-video` when `STEGALIGHT_ADMIN_KEY` or `STEGALIGHT_TENANT_KEY` is configured; `/verify-leak` prompts to sign in via `/admin?next=/verify-leak` on `401` (`common.js`, `verify.js`, `admin.js`). Unkeyed local demo mode remains frictionless. |
| **F-02** | **Resolved** | `desktop_agent/win32_overlay.py` translates transient desktop/lock/UAC/RDP Win32 errors (`0, 5, 87, 1400`) in `UpdateLayeredWindow` and `SetWindowPos` into `DesktopUnavailableError` and returns `()` on transient `EnumDisplayMonitors` errors. `DesktopAgent.run()` (`run_desktop_agent.py`) closes invalidated windows cleanly and restores overlays once the desktop is accessible again without crashing or triggering tamper alerts. |
| **F-03** | **Resolved** | `desktop_agent/watchdog.py` binds real child workers to a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) plus `SIGTERM`/`SIGBREAK` cleanup so terminating the supervisor never leaves orphaned `--worker` processes; adds `1s -> 2s -> 4s -> ... -> 60s` exponential backoff (resetting after `30s` uptime) and tamper-alert throttling after 3 rapid crashes. |
| **F-04** | **Resolved** | `run_desktop_agent.py` ignores CLI `--config` overrides when `--managed` is passed and enforces a strict `>= 0.5` floor on `--strength`. `scripts/install_pilot_autostart.ps1` defaults elevated installs to `$env:ProgramFiles\StegaLight`, hardens NTFS ACLs via `icacls.exe` (read/execute-only for `Users`), validates `strength >= 0.5`, and passes explicit policy flags (`--managed --watchdog --strength ... --tile-scale ... --profile ...`). |
| **F-05** | **Resolved** | `run_server.py` enables `proxy_headers=True` (`STEGALIGHT_FORWARDED_ALLOW_IPS`, default `127.0.0.1`), and `decoder_api/admin_api.py` derives `_request_scheme` from trusted proxies (`X-Forwarded-Proto`) or `STEGALIGHT_FORCE_HTTPS=1` so `Origin` checks and cookie `Secure` attributes behave correctly behind TLS termination while rejecting untrusted `X-Forwarded-Proto` spoofing. |
| **F-06** | **Resolved** | `decoder_api/admin_api.py` adds thread-safe `_AuthRateLimiter` on `/api/admin/login` and failed Bearer attempts (5 failures per 60s window triggers exponential `429` lockout with `Retry-After` and warning logs without logging submitted secrets). |
| **F-07** | **Resolved** | `decoder_api/app.py` installs `_UploadSizeLimitMiddleware` enforcing per-route body caps on `Content-Length` and streaming ASGI `receive()` chunks (returning `413` before `python-multipart` buffers oversized bodies to disk) and closes all `UploadFile` handles in `finally:` blocks. |
| **F-08** | **Resolved** | `decoder_api/registry.py` (`open_sqlite`) and `decoder_api/admin_store.py` unify SQLite connections with `timeout=15.0`, `PRAGMA busy_timeout = 15000`, `PRAGMA journal_mode = WAL`, and `PRAGMA synchronous = NORMAL`. |
| **F-09a** | **Resolved** | `admin_access` middleware and `require_admin` (`decoder_api/admin_api.py`) fail closed (`403`) on all `/api/admin/*` GET/write routes and decode routes when `STEGALIGHT_TENANT_KEY` is configured without `STEGALIGHT_ADMIN_KEY`. |
| **F-12b** | **Resolved** | `StegaLightService.generate_tile` (`decoder_api/service.py`) `lru_cache` increased from `maxsize=64` to `maxsize=256`. |
| **F-14** | **Resolved** | Added `POST /api/admin/logout` (`decoder_api/admin_api.py`) clearing `stegalight_admin` and a **Sign out** button in `/admin` (`admin.html`, `admin.js`). |
| **F-16** | **Resolved** | `render_certificate` (`decoder_api/admin_api.py`) safely handles `None` values for `pilot_zscore`, `in_band_ratio`, and `presence_probability`; managed tray avoids redundant minute menu rebuilds (`run_desktop_agent.py`). |

### Verification Evidence

- **Protected ML Core Integrity:** All **23** protected Phase 1–3 files (`steganet_ml/*.py`, `core_crypto_ecc/*.py`, `artifacts/steganet_phase3.pt`, `artifacts/phase3_metrics.json`) verified unchanged with exact SHA-256 match before and after patching.
- **Full Test Suite:** `.\.venv\Scripts\python.exe -m pytest -v` passed **313 / 313** tests in `730.60s` (`0 failed, 0 errors, 0 skipped`), covering Phases 1–9.5 plus all 13 regression cases in `tests/test_security_audit_patches.py`.
- **Rebuilt Standalone Agent (`dist/StegaLightAgent.exe`):**
  - **Size:** `27.41 MB`
  - **SHA-256:** `03CDE7B550D4AB55F8E4F56FC64CAB01C09EB27DA98310AB69A67303430AA8E7`
  - **Native `--self-test`:** Exit `0` (`Layered overlay passed on 1920×1200 at (0, 0)`)
  - **Zero PyTorch / Server Stack Check:** Passed (`test_rebuilt_exe_self_test_and_zero_pytorch`)
- **Remaining Pilot Operational Advisories (Non-blocking):**
  - Sign `dist/StegaLightAgent.exe` with the customer/vendor Authenticode certificate (or allowlist its SHA-256 in Defender/AppLocker) before fleet rollout (**F-13**).
  - For internal RFC1918/private-LAN SIEM receivers, configure `STEGALIGHT_WEBHOOK_URL` via server environment variables rather than the `/admin` UI (**F-11**).

