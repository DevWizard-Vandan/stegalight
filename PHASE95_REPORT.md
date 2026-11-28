# StegaLight Phase 9.5 · Enterprise Security Hardening

Verified on Windows 11 on 28 November 2026 (IST).

## Tenant payload and evidence seal

Setting `STEGALIGHT_TENANT_KEY` enables tenant encryption and authentication. Run a separate keyed application instance and registry database for each tenant. Leaving the key unset keeps Phase 9's plaintext behavior, including its public demo. Use an isolated unkeyed instance for browser SDK and cinema demonstrations.

| Field | Bits | Encoding |
| --- | ---: | --- |
| Seat ID | 16 | 0–65,535 |
| Machine ID | 12 | Low bits of the registered 16-bit machine ID |
| UTC minute | 14 | Rolling minute resolved nearest to intake UTC |
| Tenant tag | 14 | First 14 bits of HMAC-SHA256 over the domain label and packed 42 data bits |

The data and tag pass through a four-round balanced 28/28-bit Feistel permutation with HMAC-SHA256-derived round keys. The result occupies the existing 56-bit payload. A separate HMAC domain derives the cyclic tile offset for the emitted minute. The existing optical alignment recovers the shifted carrier. SQLite rejects ambiguous machine enrollments for the same tenant seat and resolves verified payloads to their full registered ID, hostname, and display name.

Keyed tile issuance requires an enrolled seat and its own HMAC-derived credential. The shared registry token alone cannot request a tile for another employee. Both forensic decode routes check the tag and directory before returning an attribution or recording an incident. Unverified optical candidates return `detected: false` and `crypto_status: "invalid_signature"`. Accepted cases show **HMAC-SHA256 Authenticated Tenant Seal** in the portal and the printable attribution certificate. The certificate keeps the SHA-256 of the original uploaded file.

The 14-bit field allows a random tag match with probability **1 in 16,384 per independent candidate** before the directory check. The format is deterministic, exposes equality, and permits replay of authentic watermarks. The UTC counter repeats every 11 days, 9 hours, and 4 minutes, so intake-based reconstruction is unambiguous only within about 5.69 days of the original capture. Key rotation replaces seat credentials and affects verification of older captures. Existing sealed case records retain their recorded verification result. The printed seal records verification of the extracted optical payload. It carries no separate digital signature for the PDF, and attribution identifies an enrolled watermark rather than independently establishing who handled the file.

## Managed Windows deployment

1. Set independent high-entropy secrets before starting the existing Uvicorn service. Keep them in the server's secret store for deployment. The following prompts set them for the current PowerShell session.

   ```powershell
   $env:STEGALIGHT_TENANT_KEY = Read-Host 'Tenant key' -MaskInput
   $env:STEGALIGHT_ADMIN_KEY = Read-Host 'Admin key' -MaskInput
   $env:STEGALIGHT_REGISTRY_TOKEN = Read-Host 'Registry token' -MaskInput
   $env:STEGALIGHT_REGISTRY_PATH = 'artifacts/tenant-a.sqlite3'
   .\.venv\Scripts\python.exe -m uvicorn decoder_api.app:app --host 127.0.0.1 --port 8000
   ```

2. Publish the service behind your private HTTPS ingress. Sign in to `/admin`, register the employee ID and exact Windows hostname, and copy that device's tile credential. Use [stegalight_agent.example.json](desktop_agent/stegalight_agent.example.json) to create `stegalight_agent.json`. Set `server_url`, `user_id`, `machine_name`, `registry_token`, and `tile_token`. A dark workstation can use `"profile": "dark_stealth"`. Keep the per-device file and the server keys within IT-managed access controls.
3. Install using Windows PowerShell in the employee's session. For Intune or GPO running as SYSTEM, supply the intended interactive account with `-UserId` and an explicit, IT-controlled `-InstallPath`. Give the employee read and execute access to the agent and policy files. Use a distinct task name per account when staging multiple users on the same device.

   ```powershell
   .\scripts\install_pilot_autostart.ps1 -Agent .\dist\StegaLightAgent.exe -Config .\stegalight_agent.json
   # Start immediately for an IT smoke test, or sign in again to invoke the logon trigger.
   Start-ScheduledTask -TaskName 'StegaLight Enterprise Protection'
   .\scripts\uninstall_pilot_autostart.ps1
   ```

The default destination is `%LOCALAPPDATA%\StegaLight`. The hidden, interactive logon task starts the supervisor with `--managed --watchdog`. The worker's corporate-policy tray shows read-only status. It omits pause, quit, strength, scale, profile, and temporal overrides. The packaged agent restored its cached 1920×1200 overlay **1.429 seconds** after forced worker termination in a native Windows smoke test with an unreachable server. The worker loads its cached tile before starting network requests. First-time startup without a cache needs a successful tile request. The supervisor queues a token-authorized `worker_terminated_restarted` event independently of starting the replacement. SQLite holds append-only tamper events, visible in the admin console. Task Scheduler is configured for up to three restarts at one-minute intervals after task failure.

The supervisor responds to worker exits. A user or administrator who can end both processes or change the task or policy files can stop protection. The default per-user directory is generally writable by that user. Use endpoint-management controls to enforce file and task permissions on managed fleets. The installer and uninstaller were checked using filesystem staging and Task Scheduler cmdlet mocks. Live task registration could not be verified in the execution sandbox because Windows denied Task Scheduler CIM access.

## SIEM and SOC alerts

Set `STEGALIGHT_WEBHOOK_URL`, optionally set `STEGALIGHT_WEBHOOK_SECRET` to sign alerts, and configure `STEGALIGHT_WEBHOOK_AUTHORIZATION` if the receiver requires a credential. An authenticated administrator can configure a destination and choose **Send Test SIEM Alert** in `/admin`. Changes made there apply to the running process. The last 50 attempted deliveries are recorded in SQLite. The in-memory background queue is bounded and has no durable retry. The console shows delivery time, event, HTTP status, success, and latency.

| Item | Wire format |
| --- | --- |
| Content type | `application/json` |
| Event header | `X-StegaLight-Event` with `leak.confirmed`, `endpoint.tamper`, or `webhook.test` |
| Signature header | `X-StegaLight-Signature: sha256=<hex>` over the exact UTF-8 body bytes when a secret is set |
| Generic envelope | `event`, `event_id`, `source`, `timestamp_utc`, and `data` |
| Splunk HEC | HEC event wrapper for `/services/collector`, with an optional `Authorization: Splunk <token>` |
| Microsoft Sentinel | For Azure Monitor DCR URLs, a JSON array of records for the configured stream. Supply a current OAuth bearer token or use a relay that refreshes it |
| CrowdStrike Next-Gen SIEM | Send to a compatible ingestion connector or relay that maps the event and provides the connector's required credential |
| Slack and Teams | A human-readable `text` summary, plus an adaptive card for recognized Teams Workflow URLs |

Local tests verified exact-body signatures on leak and tamper events and checked provider formatting with a mock receiver. Live customer SIEM destinations were not exercised. [Microsoft Logs Ingestion API](https://learn.microsoft.com/en-us/azure/azure-monitor/logs/logs-ingestion-api-overview) · [Splunk HEC](https://help.splunk.com/en/data-management/ingest-data-from-cloud-sources/use-data-inputs/1.17/data-inputs-reference/http-event-collector-hec-configuration-reference) · [CrowdStrike ingestion](https://developer.crowdstrike.com/ngsiem/data-ingestion/)

## Dark Stealth desktop fidelity

At strength 1.0, Dark Stealth uses the Phase 8 minimal-alpha compositor with overall attenuation of 0.60 and relative RGB gains of `[0.97, 0.97, 1.035]`. The lift to red and green preserves their measured first-harmonic alignment after premultiplication and BGRA8 rounding. The default Standard profile keeps its existing calibration. The latest fixture measured positive first-harmonic correlation in all three channels at each of the 256 gray levels for both scales.

| Display fixture | Scale | Clean desktop PSNR | 1600×1200 JPEG after tilt and glare | Recovered payload HD |
| --- | ---: | ---: | ---: | ---: |
| `#0b1016` at 1920×1200 | 1× / 256 px | 42.94 dB | 154,424 bytes | 0 |
| `#0b1016` at 1920×1200 | 2× / 512 px | 43.07 dB | 123,182 bytes | 0 |

A separate clean-DWM sweep across 12 independently sealed payloads per configuration measured 42.92–43.00 dB at 1× and 43.02–43.12 dB at 2× on `#0b1016`. On `#141b24` it measured 43.90–43.96 dB at 1× and 43.99–44.05 dB at 2×. The JPEG results above use simulated phone captures. Phase 9's real Excel capture remains the real-camera result.

## Standalone binary

| Check | Result |
| --- | --- |
| Artifact | `dist/StegaLightAgent.exe` |
| Size | 28,462,911 bytes (28.46 MB) |
| SHA-256 | `DC677DAC19F7E668F62D42C57C4FC2685EAD2AFB840198B453F3892C31CBFBC0` |
| Native `--self-test` | Exit 0. `Layered overlay passed on 1920×1200 at (0, 0)` |
| Packaged modules | Archive inspected for excluded `torch`, `torchvision`, `scipy`, `cv2`, `fastapi`, and `uvicorn` |
| Authenticode | Unsigned |

Build with `.\scripts\build_agent_exe.ps1`. Run `.\dist\StegaLightAgent.exe --self-test` inside an interactive Windows session. The standalone build uses server-issued tiles and its offline tile cache.

## Regression and preservation

The seven Phase 9.5 cases passed in the targeted run. They cover authentic attribution and certificate output, rejection of plaintext and wrong-tenant tiles, managed tray and restart behavior, append-only tamper storage, signed webhook dispatch and delivery history, both Dark Stealth scales, and the rebuilt executable.

A supplemental simulated camrip decoded through `/api/decode-video` with a verified tenant seal and HD 3. A separate endpoint smoke test injected a decoded wrong-tenant optical candidate and verified `invalid_signature` with zero incident rows.

The full suite passed **300 of 300** in 12 minutes and 52 seconds, with zero failures, errors, skips, or expected failures. The JUnit comparison matched all 293 Phase 9 baseline test identities. All 47 desktop and pilot cases passed again after the final cache-first startup change and rebuild. The runner used in-process ASGI for browser-backed tests because the Windows execution sandbox restricts local listening sockets. Native overlay tests ran through Win32.

All **23 protected Phase 1–3 SHA-256 hashes** matched the recorded baseline. The check covered `steganet_ml/`, `core_crypto_ecc/`, `artifacts/steganet_phase3.pt`, and `artifacts/phase3_metrics.json`.
