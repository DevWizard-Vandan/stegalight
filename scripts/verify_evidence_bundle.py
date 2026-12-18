"""Zero-dependency CLI verifier for StegaLight offline forensic evidence bundles."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys

BUNDLE_KEY_CONTEXT = b"STEGALIGHT-EVIDENCE-BUNDLE-KEY-V1"
BUNDLE_SIG_PREFIX = b"STEGALIGHT-BUNDLE-V1:"


def _canonical_bytes(record: dict) -> bytes:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def verify_bundle(bundle_path: Path, *, evidence_path: Path | None = None, key: str | None = None) -> tuple[bool, list[str]]:
    errors: list[str] = []
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "evidence" not in data or not isinstance(data["evidence"], dict):
        return False, ["Invalid bundle format: missing 'evidence' object"]

    record = data["evidence"]
    canonical = _canonical_bytes(record)
    computed_sha256 = hashlib.sha256(canonical).hexdigest()
    expected_sha256 = data.get("bundle_sha256")
    if not isinstance(expected_sha256, str) or not hmac.compare_digest(computed_sha256, expected_sha256):
        errors.append("TAMPERED: bundle_sha256 mismatch against canonical evidence record")

    signature = data.get("bundle_signature")
    secret = key if key is not None else (os.getenv("STEGALIGHT_EVIDENCE_SIGNING_KEY") or os.getenv("STEGALIGHT_TENANT_KEY"))
    if secret is not None and secret != "":
        if not isinstance(signature, str) or not signature:
            errors.append("INVALID: bundle does not contain a bundle_signature")
        else:
            derived = hmac.digest(secret.encode("utf-8"), BUNDLE_KEY_CONTEXT, "sha256")
            expected_sig = hmac.digest(derived, BUNDLE_SIG_PREFIX + canonical, "sha256").hex()
            if not hmac.compare_digest(signature, expected_sig):
                errors.append("TAMPERED: HMAC-SHA256 bundle_signature verification failed")
    elif signature:
        errors.append("INVALID: bundle is signed; supply --key or STEGALIGHT_EVIDENCE_SIGNING_KEY / STEGALIGHT_TENANT_KEY")

    if evidence_path is not None:
        if not evidence_path.is_file():
            errors.append(f"MISSING: evidence file not found: {evidence_path}")
        else:
            actual_sha256, actual_size = _file_sha256(evidence_path)
            if not hmac.compare_digest(actual_sha256, str(record.get("file_sha256", ""))):
                errors.append("TAMPERED: evidence file SHA-256 does not match bundle file_sha256")
            if actual_size != record.get("file_size_bytes"):
                errors.append("TAMPERED: evidence file size does not match bundle file_size_bytes")

    return not errors, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="Path to exported JSON evidence bundle")
    parser.add_argument("--evidence", type=Path, help="Optional leaked media file to verify against file_sha256")
    parser.add_argument("--key", help="Signing key (STEGALIGHT_EVIDENCE_SIGNING_KEY or STEGALIGHT_TENANT_KEY)")
    args = parser.parse_args(argv)

    try:
        valid, errors = verify_bundle(args.bundle, evidence_path=args.evidence, key=args.key)
    except (OSError, ValueError, KeyError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    if valid:
        print(f"VALID: {args.bundle}")
        return 0
    for message in errors:
        print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
