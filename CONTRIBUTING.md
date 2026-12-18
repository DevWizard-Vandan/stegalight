# Contributing to StegaLight

Thank you for helping make optical attribution research more rigorous, reproducible and useful.

## How to contribute

1. Open an issue describing a problem, reproducible experiment or proposed design. For vulnerabilities, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.
2. Fork the repository and create a focused branch.
3. Follow [the setup guide](docs/GETTING_STARTED.md). Keep secrets and generated artifacts outside Git.
4. Add or update tests covering the change; run the relevant subset and report the exact command, environment and result.
5. Make a focused pull request with rationale, implementation, known limitations and evidence. Separate measured results from hypotheses.

Useful contributions include reproducible optical-channel experiments, difficult but authorized capture cases, accessible interfaces, independent model evaluation, deployment testing, documentation and privacy review.

## Preserve the research baseline

The established Phase 1–3 source and frozen model/metrics constitute a versioned experimental baseline. Avoid incidental edits to `core_crypto_ecc/` or `steganet_ml/` and never overwrite the release weights or frozen metrics. Any intentional research revision should use explicit new versioned artifacts, report changed hashes, and establish comparable results rather than silently altering historical measurements.

## Quality and privacy

- Prefer minimal, typed and testable changes.
- Report misses and unmarked controls, not just successful examples.
- Supply command lines, device/OS details and exact conditions for performance claims.
- Do not attach workplace screenshots, real credentials, device databases, personal identifiers, copyrighted test media without permission, or unredacted logs.
- Do not present StegaLight as a proven forensic authority or a universal capture-prevention system.
- Be constructive and respectful; see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

By intentionally submitting a contribution for inclusion, you are licensing it under the project's Apache-2.0 terms unless explicitly stated otherwise under the license's contribution provisions. Submit only work you are authorized to contribute.

