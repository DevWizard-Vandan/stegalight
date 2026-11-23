"""Visible QR packet exchange for the OptiBridge demonstration."""

from __future__ import annotations

import base64
import binascii
import math
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from .service import png_bytes

PREFIX = "STEGALIGHT1:"
CHUNK_SIZE = 24
MAX_MESSAGE_BYTES = 512
MAX_CHUNKS = math.ceil((MAX_MESSAGE_BYTES + 2) / CHUNK_SIZE)


def encode_message_to_frames(message: bytes, stream_id: int = 1) -> dict:
    if not 1 <= len(message) <= MAX_MESSAGE_BYTES or not 0 <= stream_id <= 255:
        raise ValueError("Provide 1–512 message bytes and a stream ID from 0 through 255")
    record = message + binascii.crc_hqx(message, 0xFFFF).to_bytes(2, "big")
    total = math.ceil(len(record) / CHUNK_SIZE)
    encoder = cv2.QRCodeEncoder_create()
    frames = []
    for seq_idx, start in enumerate(range(0, len(record), CHUNK_SIZE)):
        packet = bytes([stream_id, seq_idx, total]) + record[start:start + CHUNK_SIZE]
        qr = encoder.encode(PREFIX + base64.b64encode(packet).decode("ascii"))
        qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        tile = cv2.resize(qr, (256, 256), interpolation=cv2.INTER_NEAREST)
        frames.append({"seq_idx": seq_idx, "png_b64": base64.b64encode(png_bytes(tile)).decode("ascii")})
    return {"stream_id": stream_id, "total_chunks": total, "frames": frames}


def _read_packet(text: str) -> tuple[int, int, int, bytes] | None:
    if not text.startswith(PREFIX):
        return None
    try:
        packet = base64.b64decode(text[len(PREFIX):], validate=True)
    except ValueError:
        return None
    if not 4 <= len(packet) <= CHUNK_SIZE + 3:
        return None
    stream, index, total = packet[:3]
    chunk = packet[3:]
    if not 0 <= index < total <= MAX_CHUNKS or (index < total - 1 and len(chunk) != CHUNK_SIZE):
        return None
    return stream, index, total, chunk


def decode_optical_burst(images: Iterable[np.ndarray]) -> dict:
    detector = cv2.QRCodeDetector()
    streams: dict[tuple[int, int], dict[int, bytes]] = {}
    conflicts = set()
    for image in images:
        longest = max(image.shape[:2])
        if longest > 1600:
            factor = 1600 / longest
            image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        try:
            text, _, _ = detector.detectAndDecode(gray)
        except cv2.error:
            continue
        packet = _read_packet(text)
        if packet is None:
            continue
        stream, index, total, chunk = packet
        key = (stream, total)
        received = streams.setdefault(key, {})
        if received.setdefault(index, chunk) != chunk:
            conflicts.add(key)

    candidates = []
    for (stream, total), received in streams.items():
        missing = [i for i in range(total) if i not in received]
        message = None
        if not missing and (stream, total) not in conflicts:
            record = b"".join(received[i] for i in range(total))
            data, checksum = record[:-2], record[-2:]
            if 1 <= len(data) <= MAX_MESSAGE_BYTES and binascii.crc_hqx(data, 0xFFFF) == int.from_bytes(checksum, "big"):
                message = data
        candidates.append((message, received, total, stream, missing))
    message, received, total, stream, missing = max(
        candidates, key=lambda item: (item[0] is not None, len(item[1]), -item[2]),
        default=(None, {}, 0, None, []),
    )
    return {
        "stream_id": stream, "chunks_received": len(received), "total_chunks": total,
        "missing_indices": missing, "integrity_verified": message is not None,
        "message_utf8": _utf8(message), "message_hex": message.hex() if message is not None else None,
    }


def _utf8(message: bytes | None) -> str | None:
    try:
        return message.decode("utf-8") if message is not None else None
    except UnicodeDecodeError:
        return None


def _video_samples(path: Path, *, pro: bool) -> Iterator[tuple[np.ndarray, float | None]]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Could not open the MP4 or WebM recording")
        fps = capture.get(cv2.CAP_PROP_FPS)
        has_time = math.isfinite(fps) and fps > 0
        target_stride = int(fps / 24) if pro and has_time else int(fps / 15) if has_time else 1
        stride = min(8, max(1, target_stride))
        for i in range(360 if pro else 240):
            for _ in range(stride - 1):
                if not capture.grab():
                    return
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ((i + 1) * stride - 1) / fps if has_time else None
    finally:
        capture.release()


def decode_optical_video(
    video_bytes: bytes,
    receiver: Callable[[Iterable[tuple[np.ndarray, float | None]]], dict] | None = None,
) -> dict:
    if video_bytes[4:8] == b"ftyp":
        extension = ".mp4"
    elif video_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        extension = ".webm"
    else:
        raise ValueError("Upload an MP4 or WebM recording")
    with tempfile.TemporaryDirectory(prefix="stegalight-video-") as directory:
        video = Path(directory) / f"capture{extension}"
        video.write_bytes(video_bytes)
        with closing(_video_samples(video, pro=receiver is not None)) as samples:
            return receiver(samples) if receiver else decode_optical_burst(image for image, _ in samples)
