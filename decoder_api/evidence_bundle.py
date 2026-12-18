"""Offline-verifiable canonical JSON forensic evidence bundles."""

from __future__ import annotations

import hashlib
import hmac
import json

BUNDLE_KEY_CONTEXT = b"STEGALIGHT-EVIDENCE-BUNDLE-KEY-V1"
BUNDLE_SIG_PREFIX = b"STEGALIGHT-BUNDLE-V1:"


def derive_bundle_key(secret: bytes) -> bytes:
    """Derive a domain-separated HMAC key for offline evidence bundle verification."""
    if not secret:
        raise ValueError("Evidence bundle signing requires a non-empty secret")
    return hmac.digest(secret, BUNDLE_KEY_CONTEXT, "sha256")


def canonical_evidence_bytes(record: dict) -> bytes:
    """Serialize the evidence attribution record deterministically."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_evidence_bundle(
    evidence: dict,
    *,
    checkpoint_sha256: str | None,
    signing_key: bytes = b"",
) -> dict:
    """Build a canonical JSON forensic bundle with SHA-256 digest and optional HMAC-SHA256 signature."""
    record = {
        "bundle_version": "1.0",
        "case_id": evidence["case_id"],
        "media_type": evidence["media_type"],
        "filename": evidence["filename"],
        "file_sha256": evidence["file_sha256"],
        "file_size_bytes": evidence["file_size_bytes"],
        "user_id": evidence["user_id"],
        "display_name": evidence["display_name"],
        "machine_id": evidence["machine_id"],
        "machine_name": evidence["machine_name"],
        "encoded_minute_utc": evidence["encoded_time_utc"],
        "encoded_minute_ist": evidence["encoded_time_ist"],
        "received_utc": evidence["created_utc"],
        "pilot_zscore": evidence.get("pilot_zscore"),
        "presence_probability": evidence.get("presence_probability"),
        "in_band_ratio": evidence.get("in_band_ratio"),
        "hd": evidence.get("hamming_distance"),
        "matched_scale": evidence.get("matched_scale"),
        "crop_mode": evidence.get("crop_mode"),
        "processing_ms": evidence.get("processing_ms"),
        "crypto_verified": bool(evidence.get("crypto_verified")),
        "source_channel": evidence.get("source_channel"),
        "investigator_note": evidence.get("investigator_note"),
        "checkpoint_sha256": checkpoint_sha256,
    }
    canonical = canonical_evidence_bytes(record)
    bundle_sha256 = hashlib.sha256(canonical).hexdigest()
    signature = None
    if signing_key:
        derived = derive_bundle_key(signing_key)
        signature = hmac.digest(derived, BUNDLE_SIG_PREFIX + canonical, "sha256").hex()
    return {
        "bundle_version": "1.0",
        "evidence": record,
        "bundle_sha256": bundle_sha256,
        "signature_algorithm": "HMAC-SHA256" if signature is not None else None,
        "bundle_signature": signature,
    }
