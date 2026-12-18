# Security policy

StegaLight is research software with security-sensitive components. It does not carry a warranty, certification or guaranteed security-support SLA.

## Report a vulnerability privately

Use GitHub's **Report a vulnerability** mechanism when enabled for this repository. If it is unavailable, use a private channel offered by the maintainer's GitHub profile, without publicly posting the vulnerability or any personal evidence.

Include the commit/version, affected component, environment, a minimal synthetic reproduction, expected/observed behavior and suggested remediation if known. Never send production passwords, keys, incident data or employee records. Do not test third-party deployments without explicit permission.

The latest source is the primary target for reports; older phase reports and release artifacts are research snapshots and may contain historical issues. Maintenance is best-effort, with no promised patch window.

## Deployment safety

- Keep development mode on loopback; require explicit authorization for any network-accessible deployment.
- Use unique high-entropy secrets, tenant enrollment, restrictive secret storage, HTTPS, firewall controls, least-privilege operators and private evidence storage.
- Validate proxy trust, upload limits, rate limiting, backups and restores, key rotation, session revocation, and webhook destinations in the actual environment.
- Authorize and inform affected users as appropriate; establish lawful purpose, retention, access and deletion policies before collecting evidence.
- Treat webhooks and third-party integrations as sensitive transfers. Disable unnecessary features.
- Keep operator-confirmed attribution separate from optical detection. Preserve original evidence and independent corroboration; never infer culpability from a watermark alone.
- Protect against model/asset supply-chain substitution by verifying release hashes before loading.

The historical [pre-pilot audit](SECURITY_AUDIT.md) describes issues at the time it was written. Later phase reports describe remediation work. Neither constitutes an independent external security assessment; inspect current code, test in context and commission review as appropriate.

