"""Render, watermark, and recover short cinema clips with the frozen model."""

from __future__ import annotations

import base64
import logging
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import torch

from core_crypto_ecc.payload import machine_name_to_id
from decoder_api.scale_probe import (BROADCAST_SCALES, EXTENDED_PRESENCE, EXTENDED_SCALES, FAST_SCALE_LIMIT,
                                     FAST_SCALES, MIN_VISIBLE_TILE_SIDE, _decision, radial_scale_hints,
                                     rectified_scale_anchors, scale_schedule)
from decoder_api.screen_detector import detect_screen_quad
from decoder_api.service import (ScaleAttempt, ServiceBusyError, StegaLightService, _accepted, png_bytes,
                                 rectify_screen, scaled_sample, screen_size_at_width)

LOG = logging.getLogger(__name__)
from steganet_ml.capture_geometry import unwarp_capture_tiles

from .jnd_mask import apply_cinema_watermark, compute_studio_quality_metrics
from .video_io import h264_bytes, video_capture, video_samples
from .registration import stabilize_bezel, stabilize_closeup, stabilize_perimeter
from .temporal import coherent_readout

PRESETS = {
    'theatre': (1024, 'PVR-MUM-IMAX4', 'PVR ICON Mumbai — IMAX Screen 4 (DCP #1024)'),
    'ott': (884920, 'OTT-MUM-EDGE', 'OTT Subscriber #884920 (Dolby Vision Stream)'),
    'studio': (4829, 'DNEG-VFX-19', 'VFX Mastering Suite DNEG-VFX-19 (Artist #4829)'),
}
PRESET_IDS = {(user, machine_name_to_id(machine)): (preset, machine, label)
              for preset, (user, machine, label) in PRESETS.items()}
DEMO_WIDTH, DEMO_HEIGHT, DEMO_FPS = 960, 540, 24


def label_cinema_payload(verdict: dict) -> dict:
    payload = verdict['payload']
    if payload is not None:
        preset = PRESET_IDS.get((payload['user_id'], payload['machine_id']))
        if preset:
            payload['preset'], payload['machine_name'], payload['user_name'] = preset
    return verdict


def render_cinematic_clip(frame_count: int = 72, width: int = DEMO_WIDTH, height: int = DEMO_HEIGHT,
                          *, seed: int = 17) -> Iterator[np.ndarray]:
    """Generate an original, letterboxed night flyover with independently moving layers."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    y /= height
    x /= width
    stars = np.zeros((height, width, 3), np.float32)
    for _ in range(145):
        cx, cy = int(rng.integers(width)), int(rng.uniform(.12, .59) * height)
        level = float(rng.uniform(.08, .55))
        cv2.circle(stars, (cx, cy), int(rng.choice([0, 0, 0, 1])), (level * .59, level * .83, level), -1)
    skyline = np.zeros((height, width, 3), np.float32)
    for left in range(0, width, max(12, width // 47)):
        right = min(width - 1, left + int(rng.integers(width // 52, width // 28)))
        top = int(rng.uniform(.49, .78) * height)
        shade = float(rng.uniform(.07, .28))
        cv2.rectangle(skyline, (left, top), (right, height - 1), (shade * .67, shade * .91, shade), -1)
        for window_y in range(top + 6, height, 7):
            for window_x in range(left + 3, right - 2, 6):
                glow = float(rng.uniform(.16, .83))
                color = (glow, glow * .73, glow * .38) if rng.random() > .6 else (glow * .5, glow * .84, glow)
                cv2.rectangle(skyline, (window_x, window_y), (window_x + 2, window_y + 2), color, -1)
    skyline_mask = np.any(skyline > 0, axis=-1)
    for index in range(frame_count):
        t = index / max(1, frame_count - 1)
        glow = np.exp(-((x - .50 - .14 * t) / .34)**2 - ((y - .51) / .17)**2).astype(np.float32)
        cloud = .5 + .5 * np.sin(22 * x - 11 * y + 3 * t) * np.sin(11 * x + 13 * y - 2 * t)
        frame = (.008 + .024 * y[..., None]) * np.float32([.6, .88, 1.55])
        frame += (glow * (.54 + .46 * cloud))[..., None] * np.float32([.39, .37, .48])
        frame += np.roll(stars, -round(16 * t), axis=1)
        dx = round(-.055 * width * t)
        moving_city = np.roll(skyline, dx, axis=1)
        visible = np.roll(skyline_mask, dx, axis=1)
        frame[visible] = moving_city[visible] + frame[visible] * .21
        for flight in range(4):
            cx = int(width * ((.12 + flight * .23 + t * (.34 + flight * .05)) % 1))
            cy = int(height * (.37 + .068 * flight + .035 * math.sin(t * 5 + flight)))
            cv2.line(frame, (cx - width // 23, cy + 3), (cx, cy), (.25, .50, .65), 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 3, (.85, .83, .63), -1)
        grain = rng.normal(0, .028, size=(height, width)).astype(np.float32)
        frame += grain[..., None] * np.clip((y[..., None] - .17) * 2.7, .13, 1)
        frame[:height // 14] = .006
        frame[-height // 14:] = .006
        yield np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)


@lru_cache(maxsize=1)
def demo_video() -> bytes:
    return h264_bytes(render_cinematic_clip(), DEMO_WIDTH, DEMO_HEIGHT, DEMO_FPS)


def simulate_camera(frame: np.ndarray, index: int, *, bezel: bool = False) -> np.ndarray:
    """Apply bounded handheld shake, keystone tilt, and smooth glare."""
    h, w = frame.shape[:2]
    source = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    quad = np.float32([[.055, .092], [.951, .069], [.936, .909], [.071, .927]]) * [w, h]
    shake = np.array([3.6 * math.sin(.63 * index), 2.8 * math.cos(.49 * index)])
    jitter = np.array([[-1, 1], [-1, -1], [1, -1], [1, 1]]) * (.70 * math.sin(.29 * index))
    glass = np.float32(quad + shake + jitter)
    transform = cv2.getPerspectiveTransform(source, glass)
    captured = cv2.warpPerspective(frame, transform, (w, h), borderValue=(128, 117, 108))
    if bezel:
        active = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), np.rint(glass).astype(np.int32), 255)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
        captured[(cv2.dilate(active, kernel) > 0) & (active == 0)] = (7, 9, 12)
    y, x = np.ogrid[:h, :w]
    glare = 8 * np.exp(-((x / w - .74)**2 + (y / h - .26)**2) / .08)
    return np.rint(np.clip(captured.astype(np.float32) * .97 + glare[..., None], 0, 255)).astype(np.uint8)


@dataclass(frozen=True)
class WatermarkedVideo:
    content: bytes
    quality: dict


def _encode_marked(frames: Iterator[np.ndarray], tile: np.ndarray, width: int, height: int,
                   fps: float, strength: float, camera: bool, *, bezel: bool = False,
                   target_psnr: float | None = None, tile_scale: float | None = None) -> WatermarkedVideo:
    quality = {}

    def embed_frames():
        for index, frame in enumerate(frames):
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            original = frame.astype(np.float32) / 255
            marked = apply_cinema_watermark(original, tile, strength, target_psnr=target_psnr, tile_scale=tile_scale)
            encoded = np.rint(marked * 255).astype(np.uint8)
            if index == 0:
                quality.update(compute_studio_quality_metrics(original, encoded.astype(np.float32) / 255))
            yield simulate_camera(encoded, index, bezel=bezel) if camera else encoded

    content = h264_bytes(embed_frames(), width, height, fps)
    return WatermarkedVideo(content, quality)


def watermark_video_bytes(source: bytes | None, tile: np.ndarray, cinema_strength: float = .38, *,
                          seconds: float = 3., max_side: int = 1920, camera: bool = False,
                          target_psnr: float | None = None, tile_scale: float | None = None) -> WatermarkedVideo:
    """Watermark a bounded SDR segment as H.264 MP4 with a first-frame quality sample."""
    if not 1 <= seconds <= 8 or not 512 <= max_side <= 4096:
        raise ValueError('Choose a 1–8 second segment and a working size of 512–4096 pixels')
    if tile_scale is not None and tile_scale not in (1., 2.):
        raise ValueError('Tile scale must be 1 or 2')
    if source is None:
        width, height = (1920, 1080) if tile_scale == 2. and max_side >= 1920 else (DEMO_WIDTH, DEMO_HEIGHT)
        frames = render_cinematic_clip(round(seconds * DEMO_FPS), width, height)
        return _encode_marked(frames, tile, width, height, DEMO_FPS, cinema_strength, camera,
                              target_psnr=target_psnr, tile_scale=tile_scale)
    with video_capture(source, sdr_only=True) as (capture, native_fps, dimensions):
        ratio = min(1., max_side / max(dimensions))
        width, height = (max(2, round(value * ratio / 2) * 2) for value in dimensions)
        step = max(1, math.ceil(native_fps / 30))
        fps = native_fps / step

        def source_frames():
            for index in range(round(seconds * native_fps)):
                if not capture.grab():
                    break
                if index % step == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                    yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return _encode_marked(source_frames(), tile, width, height, fps, cinema_strength, camera, bezel=True,
                              target_psnr=target_psnr, tile_scale=tile_scale)


@torch.no_grad()
def _accumulate_fields(service: StegaLightService, frames: list[np.ndarray], attempt: ScaleAttempt, radius: int):
    """Use one shared pose and Phase 3's weighted, orthogonal-color tile readout."""
    pipeline = service.pipeline
    scale = attempt.scale

    def tiles(sample):
        tensor = torch.from_numpy(np.ascontiguousarray(sample)).to(service.device, dtype=torch.float32)
        return unwarp_capture_tiles(tensor.permute(2, 0, 1)[None] / 255., matrix)

    def readout(inputs):
        all_tiles = [tiles(scaled_sample(frame, scale, preserve_tiles=True)) for frame in inputs]
        colors, masks = (torch.cat(parts) for parts in zip(*all_tiles))
        return coherent_readout(pipeline, colors, masks, len(inputs), radius)

    with service._model_lock:
        try:
            pipeline._sync_references()
            matrix = torch.as_tensor(attempt.result.homography_matrix, device=service.device)[None]
            grouped = (radius == 4 and len(frames) >= 16 and attempt.result.pilot_zscore >= 8.5
                       and attempt.result.in_band_ratio >= 1.45)
            if grouped:
                # Interleave across time so a shot or glare flash cannot dominate one group.
                groups = [frames[index::4] for index in range(4)]
                combined, shifts, weights, fields = readout([_average_frames(group) for group in groups])
                grouped = combined.pilot >= 8.5 and combined.energy >= 1.45
            if not grouped:
                combined, shifts, weights, fields = readout(frames)
            decision = _decision(pipeline, combined.logits, combined.confidences, matrix,
                attempt.result.presence_probability, combined.pilot, combined.energy, folded=True)
            diagnostic = _pilot_diagnostic(fields, weights, shifts, pipeline.decoder.pilot_spectrum)
            if grouped:
                pooled = sum(len(group) for group, weight in zip(groups, weights.tolist()) if weight > 0)
                diagnostic = TemporalDiagnostic(None, diagnostic.field, 0, diagnostic.frame_weight_min, pooled, len(groups))
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            LOG.warning("CUDA out of memory during video field accumulation; cleared GPU cache", exc_info=True)
            raise ServiceBusyError("GPU memory exhausted during video decode; retry shortly") from exc
    return ScaleAttempt(decision, scale, attempt.sample), diagnostic


@dataclass(frozen=True)
class TemporalDiagnostic:
    gain_db: float | None
    field: np.ndarray
    micro_aligned: int
    frame_weight_min: float
    frames_pooled: int
    readout_groups: int | None = None


def _pilot_diagnostic(fields: torch.Tensor, weights: torch.Tensor, shifts: torch.Tensor,
                      pilot_spectrum: torch.Tensor) -> TemporalDiagnostic:
    """Compare pooled and per-frame pilot SNR at the same recovered phase."""
    weights = weights / weights.sum().clamp_min(1e-6)
    pooled = (fields[:, 0] * weights[:, None, None]).sum(0)
    correlation = torch.fft.ifft2(torch.fft.fft2(fields) * pilot_spectrum.conj()).real[:, 0]
    trace = (correlation * weights[:, None, None]).sum(0)
    index = int(trace.argmax())
    y, x = divmod(index, 256)
    outside = torch.ones((256, 256), dtype=torch.bool, device=fields.device)
    offsets = torch.arange(-4, 5, device=fields.device)
    outside[(y + offsets[:, None]) % 256, (x + offsets) % 256] = False
    noise = correlation[:, outside]
    single = ((correlation[:, y, x] - noise.mean(1)) / noise.std(1).clamp_min(1e-6)).square().median()
    noise_mean = trace[outside]
    pooled_snr = ((trace[y, x] - noise_mean.mean()) / noise_mean.std().clamp_min(1e-6)).square()
    gain = round(10 * math.log10(float(pooled_snr / single)), 2) if single > 1e-6 and pooled_snr > 1e-6 else None
    count = int((shifts.abs().amax(1) > .25).sum())
    return TemporalDiagnostic(gain, torch.roll(pooled, (-y, -x), (0, 1)).cpu().numpy(), count,
                              float(weights.min()), int((weights > 0).sum()))


VIDEO_SCALES = (*FAST_SCALES, 1.02, .98, 1 / .72, *BROADCAST_SCALES)


def _resolved(candidate: ScaleAttempt) -> bool:
    result = candidate.result
    # Strong phase can carry through folding when scene energy depresses the band ratio.
    return ((result.pilot_zscore >= 7. and result.in_band_ratio >= 1.25)
            or (result.pilot_zscore >= 8. and result.in_band_ratio >= 1.16))


def _average_frames(frames: list[np.ndarray]) -> np.ndarray:
    summed = np.zeros(frames[0].shape, np.float32)
    for frame in frames:
        summed += frame
    return summed / len(frames)


def _search_clip(service: StegaLightService, average: np.ndarray, hints: tuple[float, ...], *,
                 extended: bool = False, rectified: bool = False) -> tuple[ScaleAttempt, float]:
    """Rank one tier of the shared scale schedule and register its leading optical candidates."""
    anchors = EXTENDED_SCALES if extended else VIDEO_SCALES
    if rectified and not extended:
        anchors = (*rectified_scale_anchors(average.shape[1]), *anchors)
    scales = scale_schedule(hints, anchors, extended=extended)
    quick = []
    presence = 0.
    for scale in scales:
        if round(min(average.shape[:2]) * scale) < MIN_VISIBLE_TILE_SIDE:
            continue
        candidate = service._attempt(scaled_sample(average, scale, preserve_tiles=True), scale, decide=False)
        quick.append(candidate)
        presence = max(presence, candidate.result.presence_probability)
        if _resolved(candidate):
            return candidate, presence
    quick.sort(key=lambda candidate: candidate.evidence, reverse=True)
    best = quick[0]
    for candidate in quick[:2]:
        if candidate.result.pilot_zscore < 4. or candidate.result.in_band_ratio < 1.12:
            continue
        for factor in (.9875, 1.0125):
            scale = candidate.scale * factor
            if (round(min(average.shape[:2]) * scale) < MIN_VISIBLE_TILE_SIDE or scale in scales
                    or (scale > FAST_SCALE_LIMIT) != extended):
                continue
            refined = service._attempt(scaled_sample(average, scale, preserve_tiles=True), scale, decide=False)
            if refined.evidence > best.evidence:
                best = refined
            if _resolved(best):
                return best, presence
    if best is not quick[0]:
        quick.insert(0, best)
    for candidate in quick[:2]:
        if (min(candidate.sample.shape[:2]) < 256 or candidate.sample.shape[:2] == (256, 256)
                or candidate.result.pilot_zscore < 4.2
                or candidate.result.in_band_ratio < 1.12):
            continue
        registered = service._attempt(candidate.sample, candidate.scale, register=True, decide=False)
        if registered.evidence > best.evidence:
            best = registered
        if _resolved(best):
            break
    return best, presence


def decode_leaked_video(data: bytes, service: StegaLightService, quad_points: list | None = None,
                        target_size: tuple[int, int] | None = None) -> dict:
    started = time.perf_counter()
    frames = video_samples(data)
    reference = frames[0]
    if min(reference.shape[:2]) < 256:
        raise ValueError('Video dimensions must be at least 256 pixels on each side')
    if target_size is not None and quad_points is None:
        raise ValueError('Target size requires screen corners')
    try:
        return _decode_leaked_video_frames(frames, service, started, quad_points, target_size)
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOG.warning("CUDA out of memory during video decode; cleared GPU cache", exc_info=True)
        raise ServiceBusyError("GPU memory exhausted during video decode; retry shortly") from exc


def _decode_leaked_video_frames(frames: list[np.ndarray], service: StegaLightService, started: float,
                                quad_points: list | None, target_size: tuple[int, int] | None) -> dict:
    reference = frames[0]
    middle = frames[len(frames) // 2]
    single = service._attempt(scaled_sample(middle, 1.), 1., decide=False)
    auto = None
    mode = 'full_frame'
    stabilized = cuts = 0
    hint = None
    diagnostic = None
    selected = frames
    best = single
    if quad_points is not None or len(frames) > 1:
        paths = []
        minimum_cohort = max(2, math.ceil(len(frames) / 2))

        def probe(average, source_frames, crop, size, crop_mode, registered, coherent, rejected=0):
            if crop is not None:
                average = rectify_screen(average, crop, size)
                size = average.shape[1], average.shape[0]
                if min(size) < 256:
                    raise ValueError('Rectified video must be at least 256 pixels on each side')
            hints = radial_scale_hints(average, service._color_direction)
            candidate, presence = _search_clip(service, average, hints, rectified=crop is not None)
            geometry = source_frames, crop, size, crop_mode, registered, coherent, rejected, hints
            paths.append((candidate, geometry, average, presence))
            return candidate

        screen = detect_screen_quad(reference, trim_bezel=False) if quad_points is None else None
        auto = screen.points if screen else None
        crop = quad_points if quad_points is not None else auto
        if crop is not None:
            size = target_size or (screen.target_size if screen else None)
            if size is None:
                native = rectify_screen(reference, crop, None)
                size = native.shape[1], native.shape[0]
            aligned, count = stabilize_bezel(frames, crop)
            average = _average_frames(aligned)
            crop_mode = 'manual' if quad_points is not None else 'auto_screen'
            refined = detect_screen_quad(reference) if screen else None
            sizes = [(crop, size)]
            if target_size is None and size[0] > 960:
                sizes.insert(0, (crop, screen_size_at_width(size, 960)))
            if refined and not np.allclose(refined.points, crop, atol=.008):
                refined_size = (screen_size_at_width(refined.target_size, 960) if refined.target_size[0] > 960
                                else refined.target_size)
                sizes.insert(0, (refined.points, refined_size))
            for candidate_crop, dimensions in sizes:
                candidate = probe(average, aligned, candidate_crop, dimensions, crop_mode, count,
                                  len(aligned) >= minimum_cohort)
                if _resolved(candidate):
                    break
        if crop is None or (quad_points is None and max(path[0].result.pilot_zscore for path in paths) < 5.6):
            aligned, count = stabilize_perimeter(frames)
            rejected = 0
            coherent = len(aligned) >= minimum_cohort
            if not coherent:
                closeup, corrections, rejected = stabilize_closeup(frames)
                if corrections > count or len(aligned) == 1:
                    aligned, count = closeup, corrections
            probe(_average_frames(aligned), aligned, None, None, 'full_frame', count, coherent, rejected)
        best, geometry, _, _ = max(paths, key=lambda path: (_resolved(path[0]), path[0].evidence))
        if not _resolved(best):
            for _, alternate_geometry, average, presence in sorted(paths, key=lambda path: path[0].evidence,
                                                                    reverse=True):
                if presence < EXTENDED_PRESENCE:
                    continue
                alternate, _ = _search_clip(service, average, alternate_geometry[-1], extended=True)
                if _resolved(alternate) or alternate.evidence > best.evidence:
                    best, geometry = alternate, alternate_geometry
                if _resolved(best):
                    break
        selected, crop, size, mode, stabilized, coherent, cuts, hints = geometry
        hint = next(iter(hints), None)
        auto = crop if mode == 'auto_screen' else None
        optical_candidate = best.result.pilot_zscore >= 4.1 and best.result.in_band_ratio >= 1.10
        if len(selected) > 1 and (coherent or stabilized > 0 or optical_candidate):
            if crop is not None:
                selected = [rectify_screen(frame, crop, size) for frame in selected]
            radius = 4 if coherent or stabilized * 2 >= len(frames) else 12
            best, diagnostic = _accumulate_fields(service, selected, best, radius)
    if diagnostic is None:
        single = service._attempt(single.sample, 1.)
        if _accepted(single.result) and quad_points is None:
            best, mode, auto, hint, stabilized = single, 'full_frame', None, None, 0
    pooled = diagnostic.frames_pooled if diagnostic else 0
    rectification = None if mode == 'full_frame' else size
    verdict = label_cinema_payload(service._verdict(best, started, mode, auto,
        diagnostic.field if diagnostic else None, scale_hint=hint, rectification=rectification))
    metrics = verdict['metrics']
    gain = diagnostic.gain_db if verdict['detected'] and diagnostic else None
    preview = reference
    if max(reference.shape[:2]) > 960:
        factor = 960 / max(reference.shape[:2])
        preview = cv2.resize(reference, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    verdict.update(frames_sampled=len(frames), frames_registered=stabilized, frames_pooled=pooled,
                   frames_analyzed=len(frames), frames_accumulated=pooled, stabilized_frames=stabilized,
                   temporal_snr_gain_db=gain, scene_cut_rejections=cuts,
                   temporal_readout_groups=diagnostic.readout_groups if diagnostic else None,
                   micro_aligned_frames=diagnostic.micro_aligned if diagnostic else 0,
                   single_frame_detected=_accepted(single.result),
                   single_frame_pilot_zscore=round(single.result.pilot_zscore, 3),
                   preview_b64=base64.b64encode(png_bytes(preview)).decode('ascii'))
    for metric in ('pilot_zscore', 'presence_probability', 'hamming_distance', 'matched_scale',
                   'estimated_tile_period_px', 'processing_ms'):
        verdict[metric] = metrics[metric]
    return verdict
