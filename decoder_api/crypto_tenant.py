"""Encode a tenant-authenticated word inside the frozen optical payload."""

from datetime import datetime, timedelta
import hmac

from core_crypto_ecc.payload import EPOCH, StegaPayload

HALF_MASK = (1 << 28) - 1
TIME_MODULUS = 1 << 14
TAG_MASK = TIME_MODULUS - 1
SEAL = "HMAC-SHA256 Authenticated Tenant Seal"


def _tag(key: bytes, data: int) -> int:
    digest = hmac.digest(key, b"STEGALIGHT-AUTH-V1" + data.to_bytes(6, "big"), "sha256")
    return int.from_bytes(digest[:2], "big") >> 2


def _round(key: bytes, index: int, half: int) -> int:
    round_key = hmac.digest(key, bytes([index]), "sha256")
    return int.from_bytes(hmac.digest(round_key, half.to_bytes(4, "big"), "sha256")[:4], "big") >> 4


def pack_authenticated_payload(key: bytes, user_id: int, machine_id: int, timestamp_min: int) -> StegaPayload:
    if not key or not 0 <= user_id <= 0xFFFF:
        raise ValueError("Tenant encoding requires a key and a 16-bit user ID")
    data = (user_id << 26) | ((machine_id & 0xFFF) << 14) | (timestamp_min & TAG_MASK)
    block = (data << 14) | _tag(key, data)
    left, right = block >> 28, block & HALF_MASK
    for index in range(4):
        left, right = right, left ^ _round(key, index, right)
    encrypted = (left << 28) | right
    return StegaPayload(encrypted >> 32, (encrypted >> 16) & 0xFFFF, encrypted & 0xFFFF)


def unpack_authenticated_payload(key: bytes, payload: StegaPayload) -> StegaPayload | None:
    if not key:
        raise ValueError("Tenant decoding requires a key")
    block = (payload.user_id << 32) | (payload.machine_id << 16) | payload.timestamp_min
    left, right = block >> 28, block & HALF_MASK
    for index in reversed(range(4)):
        left, right = right ^ _round(key, index, left), left
    data, tag = left, right & TAG_MASK
    data = (data << 14) | (right >> 14)
    if not hmac.compare_digest(tag.to_bytes(2, "big"), _tag(key, data).to_bytes(2, "big")):
        return None
    return StegaPayload(data >> 26, (data >> 14) & 0xFFF, data & TAG_MASK)


def resolve_tenant_minute(encoded: int, reference: datetime) -> datetime:
    minutes = (reference - EPOCH).total_seconds() / 60
    previous = encoded + int((minutes - encoded) // TIME_MODULUS) * TIME_MODULUS
    nearest = min((previous, previous + TIME_MODULUS), key=lambda candidate: abs(candidate - minutes))
    return EPOCH + timedelta(minutes=nearest)


def tile_shift(key: bytes, minute: int) -> tuple[int, int]:
    digest = hmac.digest(key, b"STEGALIGHT-SHIFT-V1" + minute.to_bytes(2, "big"), "sha256")
    return digest[0], digest[1]


def seat_token(key: bytes, user_id: int, machine_name: str) -> str:
    identity = user_id.to_bytes(3, "big") + machine_name.encode("utf-8")
    return hmac.digest(key, b"STEGALIGHT-SEAT-V1" + identity, "sha256").hex()
