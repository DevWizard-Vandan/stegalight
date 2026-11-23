"""Bounded local video reads and H.264 encoding for the cinema demo."""

from __future__ import annotations

import math
import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

MAX_VIDEO_BYTES = 96 * 1024 * 1024
MAX_PIXELS = 4096 * 2160


def _check_sdr(path: Path) -> None:
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise RuntimeError('Source color validation requires FFprobe on PATH')
    try:
        completed = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=color_transfer:stream_side_data=side_data_type', '-of', 'json', str(path)],
            capture_output=True, check=True, timeout=10)
        stream = json.loads(completed.stdout)['streams'][0]
    except (subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
        raise ValueError('Could not inspect the source video color profile') from exc
    side_data = ' '.join(item['side_data_type'].lower() for item in stream.get('side_data_list', [])
                         if 'side_data_type' in item)
    if stream.get('color_transfer') in ('smpte2084', 'arib-std-b67') or 'dovi' in side_data or 'dolby' in side_data:
        raise ValueError('Choose an SDR clip for MP4 export. Use the PQ frame API for HDR samples.')


@contextmanager
def video_capture(data: bytes, *, sdr_only: bool = False) -> Iterator[tuple[cv2.VideoCapture, float, tuple[int, int]]]:
    if not data or len(data) > MAX_VIDEO_BYTES:
        raise ValueError('Choose a nonempty video under 96 MiB')
    if data[:4] == b'\x1a\x45\xdf\xa3':
        suffix = '.webm'
    elif data[4:8] in (b'ftyp', b'moov', b'mdat', b'wide', b'free'):
        suffix = '.mov'
    else:
        raise ValueError('Choose an MP4, MOV, or WebM video')
    with tempfile.TemporaryDirectory(prefix='stegalight-cinema-') as directory:
        path = Path(directory) / f'capture{suffix}'
        path.write_bytes(data)
        if sdr_only:
            _check_sdr(path)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError('Could not open the video with the installed codecs')
            rounded = [capture.get(prop) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            if not all(math.isfinite(n) and n >= 1 for n in rounded) or math.prod(rounded) > MAX_PIXELS:
                raise ValueError('Video frame size exceeds the 4K working limit or is missing')
            fps = capture.get(cv2.CAP_PROP_FPS)
            yield capture, fps if math.isfinite(fps) and 1 <= fps <= 240 else 24., tuple(map(int, rounded))
        finally:
            capture.release()


def video_samples(data: bytes, count: int = 24) -> list[np.ndarray]:
    """Read evenly spaced frames over the first 12 seconds of a recording."""
    with video_capture(data) as (capture, fps, _):
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = min(round(12 * fps), int(reported)) if math.isfinite(reported) and reported > 0 else 0
        # When the container does not expose a duration, probe it without retaining frames.
        if total == 0:
            while total < round(12 * fps) and capture.grab():
                total += 1
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        indices = set(np.rint(np.linspace(0, max(total - 1, 0), min(total, count))).astype(int))
        samples = []
        for index in range(total):
            if not capture.grab():
                break
            if index not in indices:
                continue
            ok, frame = capture.retrieve()
            if ok:
                pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                factor = min(1., 1920 / max(pixels.shape[:2]))
                if factor < 1:
                    pixels = cv2.resize(pixels, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                samples.append(pixels)
        if not samples:
            raise ValueError('No video frames could be read')
        return samples


def h264_bytes(frames: Iterable[np.ndarray], width: int, height: int, fps: float,
               *, crf: int = 15) -> bytes:
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('H.264 export requires FFmpeg on PATH')
    if width % 2 or height % 2:
        raise ValueError('H.264 export requires even frame dimensions')
    with tempfile.TemporaryDirectory(prefix='stegalight-h264-') as directory:
        target = Path(directory) / 'clip.mp4'
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                   '-video_size', f'{width}x{height}', '-framerate', str(fps), '-i', 'pipe:0',
                   '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf), '-threads', '2',
                   '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                   '-movflags', '+faststart', str(target)]
        with tempfile.TemporaryFile() as errors, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
            try:
                wrote = False
                for frame in frames:
                    if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                        raise ValueError('H.264 frames must be same-size RGB bytes')
                    process.stdin.write(frame.tobytes())
                    wrote = True
                process.stdin.close()
                if not wrote:
                    raise ValueError('No video frames could be read')
                if process.wait(timeout=30):
                    raise RuntimeError('FFmpeg could not encode H.264 with libx264')
            except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
                process.kill()
                raise RuntimeError('FFmpeg did not complete H.264 encoding') from exc
            except BaseException:
                process.kill()
                raise
        return target.read_bytes()
