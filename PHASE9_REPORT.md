# Phase 9 · Enterprise Pilot Pack

StegaLight now provides the `/admin` fleet console, append-only incident records for confirmed image and video decodes, print-ready attribution certificates, and a standalone Windows endpoint agent. The existing desktop registry stays in place. The server creates the Phase 9 tables in the same SQLite database on first use.

## Windows release

| Item | Verified result |
| --- | --- |
| Executable | `dist/StegaLightAgent.exe` |
| Size | 28.46 MB (28,461,947 bytes) |
| SHA-256 | `feaee7c9f8c03027217f1590428686794ae11a0d207551cb93518d0d9ebc2eb7` |
| Builder | PyInstaller 6.22.0, Windows x64, single-file console build |
| Packaged modules | Archive inspection confirmed the absence of torch, torchvision, scipy, cv2, fastapi, uvicorn, and StegaNet model code |
| Native self-test | Exit code 0 on the ROG Strix at 1920×1200 |

```powershell
.\.venv\Scripts\python.exe -m pip install -r desktop_agent\requirements.txt
.\scripts\build_agent_exe.ps1
.\dist\StegaLightAgent.exe --self-test
```

```text
Layered overlay passed on 1920×1200 at (0, 0)
```

The executable uses the server for fresh tiles and its saved tile during outages. Local model generation remains a Python-runner option. Use the executable and a per-seat configuration file from the same folder. Distribute the binary via the pilot organization's software distribution process and verify its SHA-256 before deployment.

## Deploy a 10–50 seat pilot

1. **Choose the server and storage location.** Start from the existing server environment and verified checkpoint. Provision a fixed DNS name and a TLS certificate trusted by the Windows endpoints. Put the SQLite database on a local volume with sufficient space and permissions for the server account. Use a separate database and set of keys for each pilot.

2. **Start the server with separate admin and registry keys.** Run from the repository in PowerShell 7. The port and paths below are deployment examples. For direct TLS, connect the pilot devices through the organization's private network and allowlist access to the chosen port.

   ```powershell
   $env:STEGALIGHT_REGISTRY_PATH = 'D:\StegaLightData\desktop_registry.sqlite3'
   $env:STEGALIGHT_ADMIN_KEY = Read-Host 'Admin access key' -MaskInput
   $env:STEGALIGHT_REGISTRY_TOKEN = Read-Host 'Endpoint registry token' -MaskInput
   .\.venv\Scripts\python.exe -m uvicorn decoder_api.app:app `
     --host 0.0.0.0 --port 8443 --no-proxy-headers `
     --ssl-certfile 'D:\TLS\pilot-fullchain.pem' --ssl-keyfile 'D:\TLS\pilot-key.pem'
   ```

   Give the admin key to administrators and the registry token to the people provisioning endpoints. The admin key protects the fleet, incident, certificate, and directory routes. The registry token protects endpoint registration and heartbeat writes. The decode portal and tile routes remain available on the pilot network, so network access controls cover them. With both keys unset, the server supports a loopback demo through `run_server.py`.

3. **Register seats from `/admin`.** Sign in with the admin key and enter the employee display name, numeric user ID, and exact uppercase Windows hostname. A pre-registered seat appears offline until the first heartbeat. The Windows agent supplies the OS username separately and preserves the admin-managed display name.

4. **Prepare the endpoint folder.** Copy `StegaLightAgent.exe` and `desktop_agent/stegalight_agent.example.json` to the deployment folder. Name the copied configuration `stegalight_agent.json`. Set `server_url` to the certificate hostname and port, fill in the registry token, and set the assigned numeric `user_id`. Set `machine_name` to the registered hostname or omit it to use the uppercase Windows hostname. Keep the configuration in a folder readable by the intended Windows account. Set strength, scale, profile, and `primary_only` for the seat. Command-line flags override file settings, and `--no-primary-only` overrides a file that selects the primary display only.

   ```powershell
   .\StegaLightAgent.exe --self-test
   .\StegaLightAgent.exe
   ```

   The agent runs in the employee's interactive Windows session. For managed startup, launch it at user sign-in with the same working folder. The tray includes the 0.75× **Dark-App Stealth** preset. Verify that the console shows the correct host and one or more monitors. Start with a small group before distributing the same binary to the rest of the assigned seats.

5. **Prove the workflow.** Open a pilot document, photograph it, and pass the photo through the intended channel. On `/verify-leak`, enter any source channel and note before selecting the file. Open the certificate from the confirmed result and use **Print / Save as PDF**. Compare the report digest against the exact received file with `Get-FileHash -Algorithm SHA256`. Pause and resume the agent to check the fleet state changes. An endpoint is online while its last server-observed heartbeat is within 150 seconds.

## Admin and evidence workflow

- The console refreshes fleet and case data every 15 seconds. The checkpoint badge compares the loaded checkpoint's SHA-256 to the frozen Phase 3 digest. Protected online counts include only online devices reporting active coverage.
- The case table is newest first and supports user ID and hostname filtering. Use **Copy** for the entire SHA-256 digest and **View / Export Evidence PDF** for the printable certificate. The detail API returns the thumbnail, heatmap, and full evidence fields.
- On confirmed image and video submissions, the server hashes the received bytes before creating a case. It stores a compact preview, the extracted heatmap, the identity at attribution time, intake time in UTC, the encoded minute in IST and UTC, and the measured decoder signals. The encoded timestamp has minute resolution and its encoded value wraps around the intake date.
- SQLite blocks case updates, deletes, and replacements. Preserve the original submitted file in controlled evidence storage and back up the database through the organization's custody process. The certificate identifies a watermark endpoint and the evidence digest. The executable is an unsigned pilot build.
- The admin browser session uses an eight-hour HttpOnly cookie scoped to `/api/admin`, with SameSite Strict and the Secure flag on HTTPS. API operators can use the admin bearer key. Rotating the admin key invalidates existing sessions.

## Verification

- The full regression suite passed all 293 cases in 12 min 1.72 s, including the 286 Phase 8A.1 baseline cases. There were zero failures, expected failures, errors, or skips. All 23 protected SHA-256 hashes matched.
- The 40 desktop and pilot tests passed, including real image decoding, exact image and video intake hashing, clean-image rejection, case immutability, admin access, heartbeat state changes, and CLI precedence with PyTorch imports blocked.
- The frozen executable loaded its adjacent JSON file and accepted CLI overrides. A separate SQLite test preserved a legacy directory row while ingesting 50 simulated endpoint heartbeats and assigning 20 unique sequential case IDs under concurrent writes.
- Chromium exercised the login and dashboard with mirrored ASGI responses. The certificate printed on one page in each of A4 and Letter formats.
- The regression run used the repository's socket-free FastAPI test runner and an isolated SQLite path. This kept synthetic cases in the test database. See `artifacts/phase9-full.log` and `artifacts/phase9-full.xml`.

Sources for the packaging and session mechanisms include [PyInstaller's Windows packaging guidance](https://pyinstaller.org/en/latest/common-issues-and-pitfalls.html) and [NIST session management guidance](https://pages.nist.gov/800-63-4/sp800-63b/session/).
