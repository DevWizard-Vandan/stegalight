"""Visible RGB QR transfer with systematic erasure coding and file verification."""

from __future__ import annotations

import base64
import binascii
import hashlib
import secrets
import struct
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from .screen_detector import _order
from .service import png_bytes

PREFIX = 'SLP1:'
MAX_FILE_BYTES = 4096
MAX_NAME_BYTES = 96
SHARD_BYTES = 128
CHANNELS = 3
QR_VERSION = 10
MODULE_PIXELS = 8
QR_FRAME_SIDE = (17 + 4 * QR_VERSION + 12) * MODULE_PIXELS  # Symbol plus quiet zone.
PACKET = struct.Struct('>8sBB')  # Session ID, data shard count, shard index
RECORD = struct.Struct('>HB32s')  # File size, UTF-8 filename size, SHA-256
MAX_DATA = (MAX_FILE_BYTES + MAX_NAME_BYTES + RECORD.size + SHARD_BYTES - 1) // SHARD_BYTES


def _repair_count(count: int) -> int:
    return (2 * count + 4) // 5


@lru_cache(maxsize=1)
def _field_tables() -> tuple[np.ndarray, np.ndarray]:
    """GF(256) multiplication and inverses using polynomial 0x11d."""
    log = np.zeros(256, dtype=np.int16)
    power = np.zeros(255, dtype=np.uint8)
    value = 1
    for step in range(255):
        power[step], log[value] = value, step
        value <<= 1
        if value & 256:
            value ^= 0x11d
    product = power[(log[:, None] + log) % 255]
    product[0, :] = product[:, 0] = 0
    return product, power[-log % 255]


def _parity_matrix(data_count: int) -> np.ndarray:
    _, inverse = _field_tables()
    rows = np.arange(_repair_count(data_count), dtype=np.uint8)[:, None] + data_count
    columns = np.arange(data_count, dtype=np.uint8)
    return inverse[rows ^ columns]


def _solve(matrix: np.ndarray, values: np.ndarray) -> np.ndarray:
    multiply, inverse = _field_tables()
    augmented = np.concatenate((matrix, values), axis=1)
    count = len(matrix)
    for column in range(count):
        pivot = column + int(np.flatnonzero(augmented[column:, column])[0])
        augmented[[column, pivot]] = augmented[[pivot, column]]
        augmented[column] = multiply[inverse[augmented[column, column]], augmented[column]]
        coefficients = augmented[:, column].copy()
        coefficients[column] = 0
        augmented ^= multiply[coefficients[:, None], augmented[column][None, :]]
    return augmented[:, count:]


def _name_bytes(filename: str) -> bytes:
    name = filename.encode('utf-8')
    if (not 1 <= len(name) <= MAX_NAME_BYTES or filename != filename.strip() or filename in ('.', '..')
            or any(char in '/\\:<>"|?*' or not char.isprintable() for char in filename)):
        raise ValueError('Use a plain filename of up to 96 UTF-8 bytes')
    return name


def _render_frames(shards: np.ndarray, session: bytes, count: int) -> list[dict]:
    settings = cv2.QRCodeEncoder_Params()
    settings.version = QR_VERSION
    settings.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    encoder = cv2.QRCodeEncoder_create(settings)
    frames = []
    # Keep data and repair frames separate so losing a data frame spends only its data shards.
    for group in (range(count), range(count, len(shards))):
        for start in range(0, len(group), CHANNELS):
            indices = list(group[start:start + CHANNELS])
            planes = []
            for index in indices:
                packet = PACKET.pack(session, count, index) + shards[index].tobytes()
                raw = packet + struct.pack('>I', binascii.crc32(packet))
                qr = encoder.encode(PREFIX + base64.b64encode(raw).decode('ascii'))
                qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
                planes.append(cv2.resize(qr, None, fx=MODULE_PIXELS, fy=MODULE_PIXELS, interpolation=cv2.INTER_NEAREST))
            planes.extend([planes[-1]] * (CHANNELS - len(planes)))
            image = png_bytes(np.stack(planes, axis=-1))
            frames.append({'shard_indices': indices, 'png_b64': base64.b64encode(image).decode('ascii')})
    return frames


def encode_pro_frames(data: bytes, filename: str) -> dict:
    if not 1 <= len(data) <= MAX_FILE_BYTES:
        raise ValueError('OptiBridge Pro accepts 1–4096 bytes')
    name = _name_bytes(filename)
    digest = hashlib.sha256(data).digest()
    record = RECORD.pack(len(data), len(name), digest) + name + data
    count = (len(record) + SHARD_BYTES - 1) // SHARD_BYTES
    systematic = np.frombuffer(record.ljust(count * SHARD_BYTES, b'\0'), np.uint8).reshape(count, SHARD_BYTES)
    multiply, _ = _field_tables()
    repair = np.bitwise_xor.reduce(multiply[_parity_matrix(count)[..., None], systematic[None]], axis=1)
    session = secrets.token_bytes(8)
    frames = _render_frames(np.concatenate((systematic, repair)), session, count)
    return {'session_id': session.hex(), 'filename': filename, 'byte_size': len(data), 'sha256': digest.hex(),
            'data_shards': count, 'repair_shards': len(repair), 'frames': frames}


def _read_shard(text: str) -> tuple[bytes, int, int, bytes] | None:
    if not text.startswith(PREFIX) or len(text) != len(PREFIX) + 4 * ((PACKET.size + SHARD_BYTES + 6) // 3):
        return None
    try:
        raw = base64.b64decode(text[len(PREFIX):], validate=True)
    except ValueError:
        return None
    if len(raw) != PACKET.size + SHARD_BYTES + 4:
        return None
    packet, crc = raw[:-4], raw[-4:]
    if binascii.crc32(packet) != int.from_bytes(crc, 'big'):
        return None
    session, count, index = PACKET.unpack_from(packet)
    if not 1 <= count <= MAX_DATA or index >= count + _repair_count(count):
        return None
    return session, count, index, packet[PACKET.size:]


def _rectify_packet(rgb: np.ndarray) -> np.ndarray | None:
    """Use the shared, white quiet zone to align all three color planes."""
    quiet = cv2.compare(np.min(rgb, axis=2), 195, cv2.CMP_GE)
    contours, _ = cv2.findContours(quiet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outer = max(contours, key=cv2.contourArea)
    if cv2.contourArea(outer) < .06 * quiet.size:
        return None
    approx = cv2.approxPolyDP(outer, .025 * cv2.arcLength(outer, True), True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None
    quad = _order(approx.reshape(4, 2).astype(np.float32))
    edges = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    if edges.min() < 90 or edges.max() / edges.min() > 1.45:
        return None
    side = QR_FRAME_SIDE
    corners = np.float32([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]])
    transform = cv2.getPerspectiveTransform(quad, corners)
    return cv2.warpPerspective(rgb, transform, (side, side))


def _scan_channel(detector: cv2.QRCodeDetector, channel: np.ndarray) -> str:
    # A rectified square can be read from its quiet zone even if finder detection fails.
    if channel.shape[0] == channel.shape[1]:
        mask = cv2.compare(channel, 120, cv2.CMP_LT)
        x, y, width, height = cv2.boundingRect(mask)
        side = channel.shape[0]
        if abs(width - height) <= 5 and .78 * side <= width <= .94 * side:
            boundary = np.float32([[[x, y], [x + width - 1, y], [x + width - 1, y + height - 1], [x, y + height - 1]]])
            text, _ = detector.decode(cv2.bitwise_not(mask), boundary)
            if text:
                return text
    text, _, _ = detector.detectAndDecode(channel)
    return text


@dataclass
class _Session:
    count: int
    received: dict[int, bytes] = field(default_factory=dict)
    conflict: bool = False
    first_frame: float | None = None
    last_frame: float | None = None
    attempted_shards: int = 0

    def add(self, index: int, shard: bytes, frame_time: float | None) -> None:
        if index not in self.received and frame_time is not None:
            if self.first_frame is None:
                self.first_frame = frame_time
            self.last_frame = frame_time
        self.conflict |= self.received.setdefault(index, shard) != shard

    def reconstruct(self) -> dict | None:
        missing = [index for index in range(self.count) if index not in self.received]
        known = [index for index in range(self.count) if index in self.received]
        repairs = [index for index in self.received if index >= self.count][:len(missing)]
        shards = np.zeros((self.count, SHARD_BYTES), dtype=np.uint8)
        if known:
            shards[known] = np.frombuffer(b''.join(self.received[index] for index in known), np.uint8).reshape(-1, SHARD_BYTES)
        if missing:
            matrix = _parity_matrix(self.count)[np.asarray(repairs) - self.count]
            values = np.frombuffer(b''.join(self.received[index] for index in repairs), np.uint8).reshape(-1, SHARD_BYTES).copy()
            if known:
                multiply, _ = _field_tables()
                values ^= np.bitwise_xor.reduce(multiply[matrix[:, known, None], shards[None, known]], axis=1)
            shards[missing] = _solve(matrix[:, missing], values)
        record = shards.tobytes()
        size, name_size, digest = RECORD.unpack_from(record)
        end = RECORD.size + name_size + size
        if not (1 <= size <= MAX_FILE_BYTES and 1 <= name_size <= MAX_NAME_BYTES and end <= len(record)
                and (end + SHARD_BYTES - 1) // SHARD_BYTES == self.count and not any(record[end:])):
            return None
        try:
            filename = record[RECORD.size:RECORD.size + name_size].decode('utf-8')
            _name_bytes(filename)
        except ValueError:
            return None
        data = record[RECORD.size + name_size:end]
        if hashlib.sha256(data).digest() != digest:
            return None
        return {'filename': filename, 'byte_size': size, 'sha256': digest.hex(),
                'file_b64': base64.b64encode(data).decode('ascii'), 'repaired_shards': len(missing)}


class ProReceiver:
    """Accumulate visible shards for one recording, image batch, or camera session."""

    def __init__(self, rate_basis: str = 'recording') -> None:
        self.started = time.perf_counter()
        self.detector = cv2.QRCodeDetector()
        self.sessions: dict[bytes, _Session] = {}
        self.rate_basis = rate_basis

    def feed(self, rgb: np.ndarray, frame_time: float | None) -> dict | None:
        longest = max(rgb.shape[:2])
        if longest > 1600:
            factor = 1600 / longest
            rgb = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        packet = _rectify_packet(rgb)
        aligned = cv2.split(packet) if packet is not None else cv2.split(rgb)
        for index, channel in enumerate(aligned):
            try:
                shard = _read_shard(_scan_channel(self.detector, channel))
                if shard is None and packet is not None:
                    shard = _read_shard(_scan_channel(self.detector, rgb[..., index]))
            except cv2.error:
                continue
            if shard is None:
                continue
            session, count, index, data = shard
            receipt = self.sessions.setdefault(session, _Session(count))
            if receipt.count != count:
                receipt.conflict = True
                continue
            receipt.add(index, data, frame_time)
        for session, receipt in self.sessions.items():
            received = len(receipt.received)
            if receipt.conflict or received < receipt.count or received == receipt.attempted_shards:
                continue
            receipt.attempted_shards = received
            recovered = receipt.reconstruct()
            if recovered is None:
                continue
            if receipt.first_frame is not None and receipt.last_frame > receipt.first_frame:
                elapsed, basis = receipt.last_frame - receipt.first_frame, self.rate_basis
            else:
                elapsed, basis = time.perf_counter() - self.started, 'processing'
            rate = recovered['byte_size'] / max(elapsed, .001)
            return {'session_id': session.hex(), 'integrity_verified': True, 'data_shards': receipt.count,
                    'shards_received': received, 'repair_shards': _repair_count(receipt.count),
                    'rate_basis': basis, 'bytes_per_second': round(rate, 1),
                    'kbps': round(rate * .008, 3), **recovered}
        return None

    def progress(self) -> dict:
        best = max(self.sessions, key=lambda item: len(self.sessions[item].received), default=None)
        receipt = self.sessions.get(best)
        rate = 0.
        received = len(receipt.received) if receipt else 0
        if receipt and receipt.first_frame is not None and receipt.last_frame > receipt.first_frame:
            rate = received * SHARD_BYTES / (receipt.last_frame - receipt.first_frame)
        return {'session_id': best.hex() if best is not None else None, 'integrity_verified': False,
                'data_shards': receipt.count if receipt else 0, 'shards_received': received,
                'shard_bytes_per_second': round(rate, 1), 'shard_kbps': round(rate * .008, 3)}


def decode_pro_frames(images: Iterable[tuple[np.ndarray, float | None]]) -> dict:
    receiver = ProReceiver()
    for image, frame_time in images:
        result = receiver.feed(image, frame_time)
        if result is not None:
            return result
    return receiver.progress()
