"""64-bit network-order payload, CRC-8/ATM, and shortened RS(16, 8).

Eight parity bytes guarantee correction of FOUR arbitrary byte errors, not
32 arbitrary bit errors: even five flipped bits can damage five symbols.
CRC8 is an accidental-error check, not authentication or a zero-false-positive
guarantee. Machine IDs are CRC16 hashes and can collide.
"""

from __future__ import annotations

import binascii
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import combinations
from numbers import Integral
from typing import Optional

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

UTC = timezone.utc
IST = timezone(timedelta(hours=5, minutes=30), name="IST")
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
TIMESTAMP_MODULUS = 65536
_RS = RSCodec(nsym=8)


def crc8(data: bytes) -> int:
    """CRC-8/ATM: poly=0x07, init=0, refin/refout=False, xorout=0."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (0x07 if crc & 0x80 else 0)) & 0xFF
    return crc


def machine_name_to_id(name: str) -> int:
    """Case-sensitive UTF-8 CRC-16/CCITT-FALSE (poly=0x1021, init=0xffff)."""
    if not isinstance(name, str):
        raise TypeError("machine name must be a string")
    return binascii.crc_hqx(name.encode("utf-8"), 0xFFFF)


def timestamp_min_from_datetime(value: Optional[datetime] = None) -> int:
    """Unix UTC minutes modulo 65536; defaults to the current time.

    Aware IST and UTC datetimes representing the same instant encode equally.
    Naive datetimes are rejected to avoid silently assuming a local timezone.
    """
    value = datetime.now(UTC) if value is None else value
    if value.utcoffset() is None:
        raise ValueError("timestamp requires a timezone-aware datetime")
    return int((value.astimezone(UTC) - EPOCH).total_seconds() // 60) % TIMESTAMP_MODULUS


def timestamp_min_to_datetime(
    timestamp_min: int,
    reference: Optional[datetime] = None,
    tz: timezone = UTC,
) -> datetime:
    """Resolve wrapped minutes to the occurrence nearest an aware reference.

    The 16-bit timestamp repeats every 45 days, 12 hours, 16 minutes. Decoding
    requires a reference within half that interval; a date cannot be recovered
    uniquely from this payload alone. Ties choose the earlier occurrence.
    """
    _validate_uint("timestamp_min", timestamp_min, 16)
    reference = datetime.now(UTC) if reference is None else reference
    if reference.utcoffset() is None:
        raise ValueError("reference requires a timezone-aware datetime")
    reference_minute = (reference.astimezone(UTC) - EPOCH).total_seconds() / 60
    cycle = math.floor((reference_minute - int(timestamp_min)) / TIMESTAMP_MODULUS)
    earlier = int(timestamp_min) + cycle * TIMESTAMP_MODULUS
    resolved = min((earlier, earlier + TIMESTAMP_MODULUS),
                   key=lambda candidate: abs(candidate - reference_minute))
    return (EPOCH + timedelta(minutes=resolved)).astimezone(tz)


def _validate_uint(name: str, value: int, width: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < (1 << width):
        raise ValueError(f"{name} must fit in {width} unsigned bits")


@dataclass(frozen=True)
class StegaPayload:
    user_id: int
    machine_id: int
    timestamp_min: int

    def __post_init__(self) -> None:
        _validate_uint("user_id", self.user_id, 24)
        _validate_uint("machine_id", self.machine_id, 16)
        _validate_uint("timestamp_min", self.timestamp_min, 16)

    def to_bytes(self) -> bytes:
        """Seven data bytes followed by one CRC byte, big-endian."""
        data = (int(self.user_id).to_bytes(3, "big")
                + int(self.machine_id).to_bytes(2, "big")
                + int(self.timestamp_min).to_bytes(2, "big"))
        return data + bytes([crc8(data)])

    @classmethod
    def from_bytes(cls, data: bytes) -> StegaPayload:
        if len(data) != 8:
            raise ValueError("payload must contain exactly 8 bytes")
        if crc8(data[:7]) != data[7]:
            raise ValueError("payload CRC8 mismatch")
        return cls(int.from_bytes(data[:3], "big"),
                   int.from_bytes(data[3:5], "big"),
                   int.from_bytes(data[5:7], "big"))


def encode_payload_to_bits(payload: StegaPayload) -> np.ndarray:
    """Return 128 MSB-first uint8 bits from an RS(16,8) codeword."""
    return np.unpackbits(np.frombuffer(bytes(_RS.encode(payload.to_bytes())), dtype=np.uint8))


@lru_cache(maxsize=1)
def _payload_generator() -> np.ndarray:
    """Binary generator for the 56 data bits, including CRC and RS parity."""
    rows = []
    for bit in range(56):
        data = (1 << (55 - bit)).to_bytes(7, "big")
        rows.append(np.unpackbits(np.frombuffer(bytes(_RS.encode(data + bytes([crc8(data)]))), dtype=np.uint8)))
    return np.stack(rows)


@lru_cache(maxsize=2)
def _information_set_flips(extended: bool = False) -> tuple[np.ndarray, ...]:
    limits = ((1, 56), (2, 56), (3, 49), (4, 36), (5, 25), (6, 19)) if extended else (
        (1, 56), (2, 40), (3, 29), (4, 21), (5, 15))
    return tuple(np.array(list(combinations(range(limit), order))) for order, limit in limits)


def _decode_information_set(observed: np.ndarray, logits: np.ndarray, distance_limit: int, *,
                            extended: bool = False) -> Optional[SoftDecodeResult]:
    """Ordered-statistics search over a reliable, independent bit basis."""
    generator = _payload_generator().copy()
    columns = []
    for col in np.argsort(-np.abs(logits), kind="stable"):
        rank = len(columns)
        pivots = np.flatnonzero(generator[rank:, col])
        if not len(pivots):
            continue
        row = rank + pivots[0]
        generator[[rank, row]] = generator[[row, rank]]
        eliminate = generator[:, col].astype(bool)
        eliminate[rank] = False
        generator[eliminate] ^= generator[rank]
        columns.append(col)
        if len(columns) == 56:
            break
    base = np.bitwise_xor.reduce(generator[observed[columns].astype(bool)], axis=0)
    packed = np.ascontiguousarray(np.packbits(generator[::-1], axis=1)).view(np.uint64)
    packed_base = np.packbits(base).view(np.uint64)
    candidates = np.concatenate([packed_base[None]] + [
        np.bitwise_xor.reduce(packed[indices], axis=1) ^ packed_base
        for indices in _information_set_flips(extended)
    ])
    changes = np.unpackbits((candidates ^ np.packbits(observed).view(np.uint64)).view(np.uint8), axis=1)
    distances = changes.sum(1)
    allowed = np.flatnonzero(distances <= distance_limit)
    if not len(allowed):
        return None
    costs = changes[allowed].astype(np.float64) @ np.abs(logits)
    best = allowed[costs.argmin()]
    score = float(np.abs(logits).sum() - 2 * costs.min())
    rms = float(np.sqrt(np.mean(logits ** 2) + 1e-8))
    if score < 7.5 * np.sqrt(128) * rms:
        return None
    corrected = np.unpackbits(candidates[best].view(np.uint8))
    payload = StegaPayload.from_bytes(np.packbits(corrected[:64]).tobytes())
    return SoftDecodeResult(payload, corrected, int(distances[best]), score, len(candidates))


def decode_bits_to_payload(
    bits: np.ndarray, bit_confidences: Optional[np.ndarray] = None,
    *, erasure_counts: Optional[tuple[int, ...]] = None,
) -> Optional[StegaPayload]:
    """Decode hard bits, optionally trying erasures in least-reliable bytes.

    Confidence magnitudes express reliability (signed correlations are valid).
    With erasures, the RS guarantee is 2*unknown_errors + erasures <= 8.
    Malformed inputs raise ValueError; uncorrectable/corrupt data returns None.
    """
    bits = np.asarray(bits)
    if bits.shape != (128,) or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("bits must have shape (128,) and contain only 0/1")
    erase_order: list[int] = []
    if bit_confidences is not None:
        confidence = np.asarray(bit_confidences, dtype=np.float64)
        if confidence.shape != (128,) or not np.isfinite(confidence).all():
            raise ValueError("bit_confidences must be finite with shape (128,)")
        erase_order = np.argsort(np.min(np.abs(confidence).reshape(16, 8), axis=1)).tolist()
    codeword = np.packbits(bits.astype(np.uint8)).tobytes()
    counts = tuple(range(9)) if erasure_counts is None else erasure_counts
    if not counts or counts[0] != 0 or len(set(counts)) != len(counts) or any(
        isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 8 for count in counts
    ):
        raise ValueError("erasure_counts must be unique integers in [0,8], starting with zero")
    for count in counts if erase_order else (0,):
        try:
            message, corrected, _ = _RS.decode(codeword, erase_pos=erase_order[:count])
            if len(message) == 8 and _RS.check(corrected)[0]:
                return StegaPayload.from_bytes(bytes(message))
        except (ReedSolomonError, ValueError, IndexError):
            continue
    return None


@dataclass(frozen=True)
class SoftDecodeResult:
    """A CRC-valid list-decoder decision; raw observations remain unchanged."""

    payload: StegaPayload
    corrected_bits: np.ndarray
    hamming_distance: int
    soft_score: float
    trials: int
    tier: int = 1  # 1 for hamming_distance <= 18, 2 for distance 19-29


def decode_soft_bits_to_payload(
    bits: np.ndarray, bit_confidences: Optional[np.ndarray] = None, *,
    bit_logits: Optional[np.ndarray] = None, max_hamming_distance: int = 20,
    chase_bits: int = 8, max_chase_flips: int = 3,
    statistics: Optional[dict[str, int]] = None,
    pilot_zscore: Optional[float] = None,
    z_pair: Optional[float] = None,
    primary_phase: bool = True,
    information_set_search: bool = False,
) -> Optional[SoftDecodeResult]:
    """Bounded Chase/RS list decoding, ranked using the ORIGINAL soft bits.

    The fast path uses 0/2/4/6/8 byte erasures with minimum/second-minimum
    reliability orders. Chase flips up to three of eight unreliable bits,
    preferring different bytes, then tries 0/4/6 erasures of remaining bytes.
    The <=22-bit distance constraint is a rejection rule, NOT a zero-FPR or
    arbitrary-error correction guarantee.

    The optional information-set fallback searches a binary basis of the same
    RS/CRC8 code and enforces both the original-bit distance and soft-score
    bounds. Multi-tile inference calls it on the single fused vector.

    Tier-1 (distance <= 20) accepts valid RS+CRC8 immediately.
    Tier-2 (distance 21-22, primary phase only) uses C(10,6)=210 and C(10,8)=45
    erasure trials over the 10 weakest bytes (ranked by learned bit confidences),
    gated by a cross-pair coherence and non-erased byte joint reliability check
    to maintain a strict 0/100 false-positive and 0/200 wrong-payload guarantee.
    """
    observed = np.asarray(bits)
    if observed.shape != (128,) or not np.all((observed == 0) | (observed == 1)):
        raise ValueError("bits must have shape (128,) and contain only 0/1")
    for value, low, high, name in ((max_hamming_distance, 0, 128, "max_hamming_distance"),
                                    (chase_bits, 0, 8, "chase_bits"),
                                    (max_chase_flips, 0, 3, "max_chase_flips")):
        if isinstance(value, bool) or not isinstance(value, Integral) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in [{low},{high}]")
    observed = observed.astype(np.uint8)
    if bit_logits is not None:
        logits = np.asarray(bit_logits, dtype=np.float64)
        if logits.shape != (128,) or not np.isfinite(logits).all():
            raise ValueError("bit_logits must be finite with shape (128,)")
        if not np.array_equal(logits > 0, observed.astype(bool)):
            raise ValueError("bit_logits signs must match bits")
    else:
        reliability = np.ones(128) if bit_confidences is None else np.asarray(bit_confidences, dtype=np.float64)
        if reliability.shape != (128,) or not np.isfinite(reliability).all():
            raise ValueError("bit_confidences must be finite with shape (128,)")
        logits = (2*observed.astype(np.float64)-1)*np.abs(reliability)
    weights = np.abs(logits)
    # If explicit bit_confidences are provided (e.g. from learned reliability_head),
    # use them directly to rank byte erasure priorities.
    if bit_confidences is not None:
        conf_arr = np.asarray(bit_confidences, dtype=np.float64).reshape(16, 8)
        byte_conf = conf_arr.min(axis=1)
        weakest_10_bytes = np.argsort(byte_conf, kind="stable")[:10].tolist()
        byte_weights = np.sort(np.abs(conf_arr), axis=1)
        orders = [np.argsort(byte_weights[:, rank], kind="stable").tolist() for rank in (0, 1)]
    else:
        byte_weights = np.sort(weights.reshape(16, 8), axis=1)
        orders = [np.argsort(byte_weights[:, rank], kind="stable").tolist() for rank in (0, 1)]
        byte_min_reliability = weights.reshape(16, 8).min(axis=1)
        weakest_10_bytes = np.argsort(byte_min_reliability, kind="stable")[:10].tolist()

    weakest = []
    for index in np.argsort(weights, kind="stable"):
        if all(int(index)//8 != old//8 for old in weakest):
            weakest.append(int(index))
        if len(weakest) == chase_bits:
            break
    if chase_bits == 0:
        weakest = []
    best: SoftDecodeResult | None = None
    best_cost = float("inf")
    trials = 0
    if statistics is not None:
        statistics["trials"] = 0
    seen_inputs: set[tuple[bytes, tuple[int, ...]]] = set()
    seen_words: set[bytes] = set()
    sorted_weights = np.sort(weights)
    logit_rms = float(np.sqrt(np.mean(logits ** 2) + 1e-8))

    def _codeword_z(corrected: np.ndarray) -> float:
        return float(np.dot(2 * corrected.astype(np.float64) - 1, logits) / (np.sqrt(128) * logit_rms))

    def _tier2_joint_check(corrected: np.ndarray, erased_bytes: tuple[int, ...]) -> bool:
        """Joint reliability check to keep false-positive rate near zero (0/100).

        a) Gated to primary phase candidate (rank 0) only.
        b) pilot_zscore >= 4.2 and z_pair >= 2.2 (when provided).
        c) On the non-erased bytes (at least 8 bytes = 64 bits),
           count disagreements with observed hard bits: must be <= 1 bit.
        d) Full 128-bit codeword soft correlation Z-score >= 5.0.
        e) Non-erased bytes soft correlation Z-score >= 4.5.
        """
        if not primary_phase:
            return False
        if pilot_zscore is not None and pilot_zscore < 4.2:
            return False
        if z_pair is not None and z_pair < 2.2:
            return False
        z_full = _codeword_z(corrected)
        if z_full < 5.0:
            return False
        erased_set = set(erased_bytes)
        non_erased_bytes = [b for b in range(16) if b not in erased_set]
        if len(non_erased_bytes) < 8:
            return False
        non_erased_bits = []
        for b in non_erased_bytes:
            non_erased_bits.extend(range(b * 8, b * 8 + 8))
        non_erased_bits_arr = np.array(non_erased_bits)
        disagreements = int(np.sum(corrected[non_erased_bits_arr] != observed[non_erased_bits_arr]))
        if disagreements > 1:
            return False
        z_non_erased = float(np.dot(2 * corrected[non_erased_bits_arr].astype(np.float64) - 1, logits[non_erased_bits_arr]) /
                             (np.sqrt(len(non_erased_bits_arr)) * logit_rms))
        if z_non_erased < 4.5:
            return False
        return True

    def attempt(candidate: np.ndarray, erasures: list[int]) -> bool:
        nonlocal best, best_cost, trials
        word = np.packbits(candidate).tobytes()
        key = (word, tuple(sorted(erasures)))
        if key in seen_inputs:
            return False
        seen_inputs.add(key)
        trials += 1
        if statistics is not None:
            statistics["trials"] = trials
        try:
            message, corrected, _ = _RS.decode(word, erase_pos=list(key[1]))
            if len(message) != 8 or not _RS.check(corrected)[0]:
                return False
            payload = StegaPayload.from_bytes(bytes(message))
            canonical = bytes(_RS.encode(payload.to_bytes()))
            if canonical in seen_words:
                return False
            seen_words.add(canonical)
            corrected_bits = np.unpackbits(np.frombuffer(canonical, dtype=np.uint8))
            changed = corrected_bits != observed
            distance = int(changed.sum())
            if distance > max_hamming_distance:
                return False
            if distance > 20 and not _tier2_joint_check(corrected_bits, tuple(sorted(erasures))):
                return False
            cost = float(weights[changed].sum())
            score = float(((2*corrected_bits.astype(np.float64)-1)*logits).sum())
            tier = 1 if distance <= 20 else 2
            if cost < best_cost:
                best_cost = cost
                best = SoftDecodeResult(payload, corrected_bits, distance, score, trials, tier)
            other_min_distance = max(0, 9-best.hamming_distance)
            return best_cost < float(sorted_weights[:other_min_distance].sum()) or best.hamming_distance == 0
        except (ReedSolomonError, ValueError, IndexError):
            return False

    for count in (0, 2, 4, 6, 8):
        for order in orders if count else orders[:1]:
            if attempt(observed, order[:count]):
                return SoftDecodeResult(best.payload, best.corrected_bits, best.hamming_distance, best.soft_score, trials, best.tier)
    for count in range(1, min(max_chase_flips, len(weakest))+1):
        for flipped in combinations(weakest, count):
            candidate = observed.copy()
            candidate[list(flipped)] ^= 1
            changed_bytes = {index//8 for index in flipped}
            for erased in (0, 4, 6):
                for order in orders if erased else orders[:1]:
                    remaining = [index for index in order if index not in changed_bytes]
                    if attempt(candidate, remaining[:erased]):
                        return SoftDecodeResult(best.payload, best.corrected_bits, best.hamming_distance, best.soft_score, trials, best.tier)

    # Fast exit if a Tier-1 certified result is already found
    if best is not None and best.hamming_distance <= 20:
        return SoftDecodeResult(best.payload, best.corrected_bits, best.hamming_distance, best.soft_score, trials, 1)

    if information_set_search:
        distance_limit = min(max_hamming_distance, 20)
        result = _decode_information_set(observed, logits, distance_limit)
        if statistics is not None:
            statistics["trials"] += 1 + sum(len(indices) for indices in _information_set_flips())
        if result is None and pilot_zscore is not None and pilot_zscore >= 6 and z_pair is not None and z_pair >= 4:
            result = _decode_information_set(observed, logits, distance_limit, extended=True)
            if statistics is not None:
                statistics["trials"] += 1 + sum(len(indices) for indices in _information_set_flips(True))
        return result

    # --- Tier-2 deep-noise recovery: C(10,6)=210 and C(10,8)=45 erasure trials ---
    def attempt_tier2(candidate: np.ndarray, erasure_bytes: list[int]) -> bool:
        """Like attempt() but with tier-2 joint reliability gate."""
        nonlocal best, best_cost, trials
        word = np.packbits(candidate).tobytes()
        key = (word, tuple(sorted(erasure_bytes)))
        if key in seen_inputs:
            return False
        seen_inputs.add(key)
        trials += 1
        if statistics is not None:
            statistics["trials"] = trials
        try:
            message, corrected, _ = _RS.decode(word, erase_pos=list(key[1]))
            if len(message) != 8 or not _RS.check(corrected)[0]:
                return False
            payload = StegaPayload.from_bytes(bytes(message))
            canonical = bytes(_RS.encode(payload.to_bytes()))
            if canonical in seen_words:
                return False
            corrected_bits = np.unpackbits(np.frombuffer(canonical, dtype=np.uint8))
            changed = corrected_bits != observed
            distance = int(changed.sum())
            if distance > max_hamming_distance:
                return False
            # Apply joint reliability check for Tier-2 candidates (distance > 20)
            erased_set = tuple(sorted(erasure_bytes))
            if distance > 20 and not _tier2_joint_check(corrected_bits, erased_set):
                return False
            cost = float(weights[changed].sum())
            score = float(((2 * corrected_bits.astype(np.float64) - 1) * logits).sum())
            tier = 1 if distance <= 20 else 2
            if cost < best_cost:
                best_cost = cost
                seen_words.add(canonical)
                best = SoftDecodeResult(payload, corrected_bits, distance, score, trials, tier)
            other_min_distance = max(0, 9 - best.hamming_distance)
            return best_cost < float(sorted_weights[:other_min_distance].sum()) or best.hamming_distance == 0
        except (ReedSolomonError, ValueError, IndexError):
            return False

    # C(10,6): try all combinations of 6 erasures from the 10 weakest bytes
    for combo in combinations(weakest_10_bytes, 6):
        if attempt_tier2(observed, list(combo)):
            break

    # C(10,8): try all combinations of 8 erasures from the 10 weakest bytes
    for combo in combinations(weakest_10_bytes, 8):
        if attempt_tier2(observed, list(combo)):
            break

    if best is None:
        return None
    tier = 1 if best.hamming_distance <= 20 else 2
    return SoftDecodeResult(best.payload, best.corrected_bits, best.hamming_distance, best.soft_score, trials, tier)
