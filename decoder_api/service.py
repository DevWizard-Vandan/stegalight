"""Frozen-model inference, tile serialization, and forensic image preparation."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import math
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from core_crypto_ecc.payload import IST, StegaPayload, machine_name_to_id, timestamp_min_to_datetime
from steganet_ml.model import DecodeResult, StegaNetPipeline

from .display_fold import DisplayFold, MIN_GLASS_WIDTH, fold_display, fold_display_piecewise
from .scale_probe import (BROADCAST_SCALES, EXTENDED_PRESENCE, EXTENDED_SCALES, FAST_SCALES, MIN_VISIBLE_TILE_SIDE,
                          fast_scale_probe, radial_scale_hints, rectified_scale_anchors, scale_schedule)
from .screen_detector import detect_screen_quad, screen_target_size

LOG = logging.getLogger(__name__)


class ServiceBusyError(RuntimeError):
    """Raised when GPU memory is temporarily exhausted during inference."""

CHECKPOINT = Path(__file__).resolve().parents[1] / "artifacts" / "steganet_phase3.pt"
TILE_SIZE = 256
MAX_IMAGE_PIXELS = 24_000_000
MAX_DECODE_SIDE = 1024
SCALES = (*FAST_SCALES, 1 / .72, .52)
EMPLOYEES = {
    4829: "Rohan S. (VP Corporate Finance)",
    1024: "Ananya K. (M&A Legal)",
    7701: "Vikram D. (Treasury Desk)",
}
MACHINES = {
    machine_name_to_id(name): name
    for name in ("BLR-FIN-09", "HYD-RISK-02", "MUM-IB-04", "DEL-AUDIT-01")
}


def png_bytes(pixels: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format="PNG")
    return output.getvalue()


def diagnostic_png(field: np.ndarray) -> bytes:
    limit = max(float(np.percentile(np.abs(field), 98)), 1e-8)
    intensity = np.rint(127.5 + 127.5 * np.clip(field / limit, -1, 1)).astype(np.uint8)
    return png_bytes(cv2.cvtColor(cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB))


def read_rgb_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds 24 megapixels")
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Upload a valid PNG, JPEG, or WebP image") from exc


def rectify_screen(image: np.ndarray, quad_points: list, target_size: tuple[int, int] | None) -> np.ndarray:
    quad = np.asarray(quad_points, dtype=np.float32)
    if quad.shape != (4, 2) or not np.isfinite(quad).all() or np.any((quad < 0) | (quad > 1)):
        raise ValueError("Provide four normalized corners in TL, TR, BR, BL order")
    height, width = image.shape[:2]
    quad = quad * np.array([width - 1, height - 1], dtype=np.float32)
    signed_area = cv2.contourArea(quad, oriented=True)
    if signed_area < 256 or not cv2.isContourConvex(quad):
        raise ValueError("Screen corners must enclose a convex, clockwise quadrilateral")
    if target_size is None:
        target_size = screen_target_size(quad)
    w, h = target_size
    if not (2 <= w <= 6000 and 2 <= h <= 6000 and w * h <= MAX_IMAGE_PIXELS):
        raise ValueError("Invalid target size for screen rectification")
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR)


def center_window(image: np.ndarray, max_h: int, max_w: int) -> np.ndarray:
    height, width = image.shape[:2]
    h, w = min(height, max_h), min(width, max_w)
    y, x = (height - h) // 2, (width - w) // 2
    return image[y:y + h, x:x + w]


def screen_size_at_width(size: tuple[int, int], width: int) -> tuple[int, int]:
    return width, max(512, round(size[1] * width / size[0]))


def scaled_sample(image: np.ndarray, scale: float, *, preserve_tiles: bool = False) -> np.ndarray:
    limit = math.ceil(MAX_DECODE_SIDE / scale)
    sample = center_window(image, limit, limit)
    if scale != 1:
        h, w = sample.shape[:2]
        sample = cv2.resize(sample, (round(w * scale), round(h * scale)),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    sample = center_window(sample, MAX_DECODE_SIDE, MAX_DECODE_SIDE)
    if not preserve_tiles and min(sample.shape[:2]) < 512:
        return center_window(sample, TILE_SIZE, TILE_SIZE)
    return sample


@dataclass(frozen=True)
class EncodedTile:
    residual: bytes
    png: bytes
    psnr_db: float
    peak_delta: float

    def shifted(self, dx: int, dy: int) -> EncodedTile:
        residual = np.frombuffer(self.residual, dtype="<f4").reshape(TILE_SIZE, TILE_SIZE, 3)
        rolled = np.roll(residual, (dy, dx), axis=(0, 1))
        pixels = np.clip(128 + np.rint(rolled * 255), 0, 255).astype(np.uint8)
        return EncodedTile(rolled.tobytes(), png_bytes(pixels), self.psnr_db, self.peak_delta)


@dataclass(frozen=True)
class ScaleAttempt:
    result: DecodeResult
    scale: float
    sample: np.ndarray
    display_fold: DisplayFold | None = None

    @property
    def evidence(self) -> float:
        result = self.result
        return result.pilot_zscore + math.log(max(result.in_band_ratio, .01)) + result.presence_probability


class StegaLightService:
    def __init__(self, checkpoint: Path = CHECKPOINT, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.device_label = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        with checkpoint.open("rb") as source:
            self.checkpoint_sha256 = _sha256(source)
        self.pipeline = StegaNetPipeline.load_checkpoint(checkpoint, self.device).eval()
        self._color_direction = self.pipeline.encoder.color_direction().detach().cpu().numpy().reshape(3)
        # The frozen pipeline updates diagnostic and reference buffers during inference.
        self._model_lock = threading.Lock()
        self.generate_tile = lru_cache(maxsize=256)(self._generate_tile)

    @torch.no_grad()
    def _generate_tile(self, user_id: int, machine_id: int, timestamp_min: int) -> EncodedTile:
        with self._model_lock:
            encoded = self.pipeline.encode_payload(StegaPayload(user_id, machine_id, timestamp_min))
            residual = encoded[0].permute(1, 2, 0).cpu().numpy()
        psnr = -10 * math.log10(float(np.mean(np.square(residual, dtype=np.float64))))
        centered = np.clip(128 + np.rint(residual * 255), 0, 255).astype(np.uint8)
        return EncodedTile(residual.astype("<f4", copy=False).tobytes(), png_bytes(centered), psnr,
                           float(np.abs(residual).max()))

    def decode_uploaded_image(
        self, data: bytes, quad_points: list | None = None, target_size: tuple[int, int] | None = None,
    ) -> dict:
        started = time.perf_counter()
        image = read_rgb_image(data)
        try:
            if quad_points is not None:
                rectified = rectify_screen(image, quad_points, target_size)
                corners = np.asarray(quad_points) * [image.shape[1] - 1, image.shape[0] - 1]
                glass_width = float(np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1).max())
                working = None
                if target_size is None and rectified.shape[1] > 1024:
                    size = screen_size_at_width((rectified.shape[1], rectified.shape[0]), 1024)
                    working = rectify_screen(image, quad_points, size)
                return self.decode_image(rectified, started=started, manual=True, working=working, glass_width=glass_width)
            if target_size is not None:
                raise ValueError("Target size requires screen corners")
            verdict = self.decode_image(image, started=started)
            if not verdict["detected"]:
                rotated = self._decode_rotated_orientations(image, started=started)
                if rotated is not None:
                    return rotated
            return verdict
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            LOG.warning("CUDA out of memory during image decode; cleared GPU cache", exc_info=True)
            raise ServiceBusyError("GPU memory exhausted during decode; retry shortly") from exc

    @torch.no_grad()
    def _camera_probe(self, raster, hints, *, rectified=False):
        # A one-percent scale error accumulates across four tiles.
        probes = []
        for scale in dict.fromkeys((*hints[:1], .53, .54, .52, .62, .624)):
            if round(min(raster.shape[:2]) * scale) < 512:
                continue
            candidate = self._attempt(scaled_sample(raster, scale, preserve_tiles=rectified), scale)
            if _accepted(candidate.result):
                return candidate
            if candidate.result.pilot_zscore >= 4.7 and candidate.result.in_band_ratio >= 1.14:
                probes.append(candidate)
        if probes:
            best = max(probes, key=lambda c: c.result.pilot_zscore)
            # A three-tile window limits perspective drift on split screens.
            for side in (768, 896, 1024):
                registered = self._attempt(center_window(best.sample, side, side), best.scale, register=True)
                if _accepted(registered.result):
                    return registered
        return None

    def _decode_rotated_orientations(self, image: np.ndarray, *, started: float) -> dict | None:
        height, width = image.shape[:2]
        rotations = (
            ((90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE), (180, cv2.ROTATE_180))
            if height > width
            else ((180, cv2.ROTATE_180), (90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE))
        )
        for angle, code in rotations:
            oriented = cv2.rotate(image, code)
            hints = radial_scale_hints(oriented, self._color_direction)
            if max(height, width) >= 2400:
                fast = self._camera_probe(oriented, hints)
                if fast:
                    return self._verdict(fast, started, "full_frame", None,
                                         scale_hint=next(iter(hints), None), rotation_deg=angle)
            screen = detect_screen_quad(oriented)
            if screen is not None:
                corners = np.asarray(screen.points) * [oriented.shape[1] - 1, oriented.shape[0] - 1]
                observed_width = float(np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1).max())
                native = rectify_screen(oriented, screen.points, screen.target_size)
                if max(oriented.shape[:2]) >= 2400:
                    native_hints = radial_scale_hints(native, self._color_direction)
                    fast = self._camera_probe(native, native_hints, rectified=True)
                    if fast:
                        return self._verdict(fast, started, "auto_screen", screen.points,
                                             scale_hint=next(iter(native_hints), None),
                                             rectification=screen.target_size, rotation_deg=angle)
                full_display = self._try_display_fold(native, observed_width, allow_piecewise=False)
                if full_display is not None and _accepted(full_display.result):
                    verdict = self._verdict(
                        full_display, started, "auto_screen", screen.points,
                        rectification=screen.target_size, rotation_deg=angle,
                    )
                    return verdict
                size = screen_size_at_width(screen.target_size, 1024) if screen.target_size[0] > 1024 else screen.target_size
                raster = native if size == screen.target_size else rectify_screen(oriented, screen.points, size)
                cropped_hints = radial_scale_hints(raster, self._color_direction)
                cropped = self._screen_scales(raster, cropped_hints, preserve_tiles=True)
                if cropped and _accepted(cropped[0].result):
                    return self._verdict(
                        cropped[0], started, "auto_screen", screen.points,
                        scale_hint=next(iter(cropped_hints), None), rectification=size, rotation_deg=angle,
                    )
            attempts = self._screen_scales(oriented, hints)
            if attempts and _accepted(attempts[0].result):
                return self._verdict(
                    attempts[0], started, "full_frame", None,
                    scale_hint=next(iter(hints), None), rotation_deg=angle,
                )
        return None

    @torch.no_grad()
    def decode_image(self, image: np.ndarray, *, started: float | None = None, manual: bool = False,
                     working: np.ndarray | None = None, glass_width: float | None = None) -> dict:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected an 8-bit RGB image")
        if min(image.shape[:2]) < TILE_SIZE:
            raise ValueError("The captured screen must be at least 256 pixels across both dimensions")
        started = time.perf_counter() if started is None else started
        primary_raster = working if working is not None else image
        hints = radial_scale_hints(primary_raster, self._color_direction)
        camera = max(image.shape[:2]) >= 2400
        if camera:
            fast = self._camera_probe(primary_raster, hints, rectified=manual)
            if fast:
                return self._verdict(fast, started, "manual" if manual else "full_frame", None,
                                     scale_hint=next(iter(hints), None),
                                     rectification=primary_raster.shape[1::-1] if manual else None)
        primary = [self._attempt(scaled_sample(primary_raster, 1., preserve_tiles=manual), 1.)]
        hint = next(iter(hints), None)
        best = primary[0]
        best_hint = hint
        mode = "manual" if manual else "full_frame"
        rectification = (primary_raster.shape[1], primary_raster.shape[0]) if manual else None
        auto_quad = None
        crops = []
        full_display = None
        if manual and not _accepted(best.result):
            size = (image.shape[1], image.shape[0])
            glass = size[0] if glass_width is None else glass_width
            full_display = self._try_display_fold(image, glass)
            if full_display is not None and _accepted(full_display.result):
                return self._verdict(full_display, started, mode, auto_quad, rectification=size)
            if working is not None:
                working_display = self._try_display_fold(working, glass)
                if working_display is not None and _accepted(working_display.result):
                    return self._verdict(working_display, started, mode, auto_quad,
                                         rectification=(working.shape[1], working.shape[0]))
            primary = self._screen_scales(primary_raster, hints, preserve_tiles=True, initial=best)
            best = primary[0]
        if not _accepted(best.result) and not manual:
            screen = detect_screen_quad(image)
            if screen is not None:
                auto_quad = screen.points
                corners = np.asarray(auto_quad) * [image.shape[1] - 1, image.shape[0] - 1]
                observed_width = float(np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1).max())
                native = rectify_screen(image, auto_quad, screen.target_size)
                if max(image.shape[:2]) >= 2400:
                    native_hints = radial_scale_hints(native, self._color_direction)
                    fast = self._camera_probe(native, native_hints, rectified=True)
                    if fast:
                        return self._verdict(fast, started, "auto_screen", screen.points,
                                             scale_hint=next(iter(native_hints), None),
                                             rectification=screen.target_size, rotation_deg=0)
                full_display = self._try_display_fold(native, observed_width)
                if full_display is not None and _accepted(full_display.result):
                    return self._verdict(full_display, started, "auto_screen", auto_quad,
                                         rectification=screen.target_size)
                sizes = [screen.target_size]
                if screen.target_size[0] > 1024:
                    sizes.insert(0, screen_size_at_width(screen.target_size, 1024))
                for size in sizes:
                    raster = native if size == screen.target_size else rectify_screen(image, auto_quad, size)
                    if size != screen.target_size:
                        working_display = self._try_display_fold(raster, observed_width)
                        if working_display is not None and _accepted(working_display.result):
                            return self._verdict(working_display, started, "auto_screen", auto_quad,
                                                 rectification=size)
                    cropped_hints = radial_scale_hints(raster, self._color_direction)
                    cropped = self._screen_scales(raster, cropped_hints, preserve_tiles=True)
                    cropped_hint = next(iter(cropped_hints), None)
                    crops.append((raster, cropped_hints, cropped, size))
                    candidate = cropped[0]
                    if not _accepted(candidate.result) and cropped_hint is not None:
                        candidate = self._retry_screen_aspect(cropped, cropped_hint)
                    if _accepted(candidate.result) or candidate.evidence > best.evidence:
                        best, mode = candidate, "auto_screen"
                        best_hint = cropped_hint
                        rectification = size
                    if _accepted(candidate.result):
                        break
        if not manual and not _accepted(best.result):
            primary = self._screen_scales(image, hints, initial=primary[0])
            if _accepted(primary[0].result) or primary[0].evidence > best.evidence:
                best, best_hint, mode, rectification = primary[0], hint, "full_frame", None
        paths = [*crops, (primary_raster, hints, primary, (primary_raster.shape[1], primary_raster.shape[0]) if manual else None)]
        if working is not None and not _accepted(best.result):
            native_hints = radial_scale_hints(image, self._color_direction)
            native = self._screen_scales(image, native_hints, preserve_tiles=True)
            paths.append((image, native_hints, native, (image.shape[1], image.shape[0])))
        recovery = []
        for index, (raster, path_hints, attempts, size) in enumerate(paths):
            if _accepted(best.result):
                break
            path_mode = "auto_screen" if index < len(crops) else "manual" if manual else "full_frame"
            path_hint = next(iter(path_hints), None)
            if max(attempt.result.presence_probability for attempt in attempts) >= EXTENDED_PRESENCE:
                extended = self._screen_scales(raster, path_hints, preserve_tiles=path_mode != "full_frame",
                                               extended=True)
                if extended and _accepted(extended[0].result):
                    best, best_hint, mode, rectification = extended[0], path_hint, path_mode, size
                    break
                attempts = sorted([*attempts, *extended], key=lambda attempt: attempt.evidence, reverse=True)
            recovery.append((attempts, path_hint, path_mode, size))
        # Give the actual optical period a chance to lock before a pose search
        # compensates for a wrong scale and obscures the period in telemetry.
        for attempts, path_hint, path_mode, size in recovery:
            if _accepted(best.result):
                break
            candidate = self._recover(attempts, path_hint)
            if _accepted(candidate.result) or candidate.evidence > best.evidence:
                best, best_hint, mode, rectification = candidate, path_hint, path_mode, size
        return self._verdict(best, started, mode, auto_quad, scale_hint=best_hint, rectification=rectification,
                             display_attempt=full_display)

    def _try_display_fold(self, raster: np.ndarray, observed_width: float,
                          *, allow_piecewise: bool = True) -> ScaleAttempt | None:
        height, width = raster.shape[:2]
        if min(observed_width, width) < MIN_GLASS_WIDTH or height < 384:
            return None
        if width > 2048 or height > 1280:
            scale = min(2048 / width, 1280 / height)
            raster = cv2.resize(raster, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        if raster.shape[1] < MIN_GLASS_WIDTH or raster.shape[0] < 384:
            return None
        hints = radial_scale_hints(raster, self._color_direction)
        with self._model_lock:
            fold = fold_display(self.pipeline, raster, self.device, hints)
            if allow_piecewise and not _accepted(fold.result) and raster.shape[1] >= 1024 and raster.shape[0] >= 512:
                piecewise = fold_display_piecewise(
                    self.pipeline, raster, self.device, hints, rigid_scale=fold.scale,
                )
                if piecewise is not None and (
                    _accepted(piecewise.result)
                    or piecewise.result.pilot_zscore > fold.result.pilot_zscore
                ):
                    fold = piecewise
        return ScaleAttempt(fold.result, fold.scale * raster.shape[1] / width, raster, fold)

    def _screen_scales(self, image: np.ndarray, hints: tuple[float, ...], *, preserve_tiles: bool = False,
                       extended: bool = False, initial: ScaleAttempt | None = None) -> list[ScaleAttempt]:
        anchors = EXTENDED_SCALES if extended else SCALES
        if preserve_tiles and not extended:
            anchors = (*rectified_scale_anchors(image.shape[1]), *anchors, *BROADCAST_SCALES)
        scales = scale_schedule(hints, anchors, extended=extended)
        attempts = [initial] if initial is not None else []
        for scale in scales:
            if initial is not None and scale == initial.scale:
                continue
            minimum = MIN_VISIBLE_TILE_SIDE if preserve_tiles else TILE_SIZE
            if round(min(image.shape[:2]) * scale) < minimum:
                continue
            sample = scaled_sample(image, scale, preserve_tiles=preserve_tiles)
            if preserve_tiles and sample.shape[:2] == (256, 256) and image.shape[:2] != (256, 256):
                continue
            candidate = self._attempt(sample, scale)
            if _accepted(candidate.result):
                return [candidate]
            attempts.append(candidate)

        return sorted(attempts, key=lambda attempt: attempt.evidence, reverse=True)

    def _retry_screen_aspect(self, attempts: list[ScaleAttempt], hint: float) -> ScaleAttempt:
        # A screen crop can be slightly too tall or short even when its average
        # period is right. Try a bounded correction before a projective search.
        best = attempts[0]
        for attempt in attempts:
            if abs(math.log(attempt.scale / hint)) > .016 or attempt.result.presence_probability < .65:
                continue
            height, width = attempt.sample.shape[:2]
            for factor in (.98, 1.02):
                transform = np.float32([[1, 0, 0], [0, factor, (1 - factor) * (height - 1) / 2]])
                sample = cv2.warpAffine(attempt.sample, transform, (width, height), borderMode=cv2.BORDER_REFLECT_101)
                candidate = self._attempt(sample, attempt.scale)
                if _accepted(candidate.result):
                    return candidate
                if candidate.evidence > best.evidence:
                    best = candidate
        return best

    def _attempt(self, sample: np.ndarray, scale: float, *, register: bool = False, deep: bool = False,
                 decide: bool = True) -> ScaleAttempt:
        capture = torch.from_numpy(np.array(sample, copy=True)).permute(2, 0, 1).to(self.device, dtype=torch.float32) / 255
        with self._model_lock:
            if deep:
                result = (self.pipeline.decode_capture(capture) if min(sample.shape[:2]) == TILE_SIZE
                          else self.pipeline.decode_multitile_capture(capture))
            else:
                result = fast_scale_probe(self.pipeline, capture, register=register, decide=decide)
        return ScaleAttempt(result, scale, sample)

    def _recover(self, attempts: list[ScaleAttempt], hint: float | None) -> ScaleAttempt:
        best = attempts[0]
        if _accepted(best.result):
            return best
        registered = []
        shortlist = attempts[:2]
        if hint is not None and best.result.presence_probability >= .65:
            near = min(attempts, key=lambda attempt: abs(math.log(attempt.scale / hint)))
            nearest_fixed = min(attempts, key=lambda attempt: (attempt.scale not in (*SCALES, *EXTENDED_SCALES),
                                                                abs(math.log(attempt.scale / hint))))
            for candidate in (nearest_fixed, near):
                if all(candidate.scale != existing.scale for existing in shortlist):
                    shortlist.append(candidate)
        for attempt in shortlist:
            if min(attempt.sample.shape[:2]) <= TILE_SIZE or attempt.result.presence_probability < .42:
                continue
            if hint is None and attempt.result.in_band_ratio < 1.18:
                continue
            candidate = self._attempt(attempt.sample, attempt.scale, register=True)
            if _accepted(candidate.result):
                return candidate
            registered.append(candidate)
        plausible = {attempt.scale: attempt for attempt in attempts}
        for attempt in registered:
            if attempt.evidence > plausible[attempt.scale].evidence:
                plausible[attempt.scale] = attempt
        ranked = sorted(plausible.values(), key=lambda attempt: attempt.evidence, reverse=True)
        for attempt in ranked[:2]:
            if min(attempt.sample.shape[:2]) < TILE_SIZE:
                continue
            result = attempt.result
            optical_support = result.pilot_zscore >= 4.7 and result.in_band_ratio >= 1.14
            native_fallback = (attempt.scale == 1.0 and hint is not None and result.presence_probability >= .75
                               and result.pilot_zscore >= 4.2)
            if not (optical_support or native_fallback):
                continue
            candidate = self._attempt(attempt.sample, attempt.scale, deep=True)
            if _accepted(candidate.result):
                return candidate
            if candidate.evidence > best.evidence:
                best = candidate
        return best

    def _verdict(self, attempt: ScaleAttempt, started: float, crop_mode: str, auto_quad: list[list[float]] | None,
                 diagnostic_field: np.ndarray | None = None, *, scale_hint: float | None = None,
                 rectification: tuple[int, int] | None = None, display_attempt: ScaleAttempt | None = None,
                 rotation_deg: int = 0) -> dict:
        result, scale, sample = attempt.result, attempt.scale, attempt.sample
        detected = _accepted(result)
        payload = result.decoded_payload if detected else None
        if attempt.display_fold is not None:
            diagnostic_field = attempt.display_fold.field
            display_attempt = attempt
        heatmap = (diagnostic_png(diagnostic_field) if diagnostic_field is not None
                   else self._diagnostic_heatmap(sample, result))
        period_scale = scale if detected else scale_hint
        period = round(TILE_SIZE / period_scale, 2) if period_scale else None
        display_metrics = None
        if display_attempt is not None:
            fold = display_attempt.display_fold
            display_metrics = {
                "tiles_folded": fold.tiles,
                "tile_equivalents": round(fold.tile_equivalents, 3),
                "denoise_ms": round(fold.denoise_ms, 1),
                "pilot_zscore": fold.result.pilot_zscore,
                "in_band_ratio": fold.result.in_band_ratio,
                "presence_probability": fold.result.presence_probability,
                "hamming_distance": fold.result.ecc_hamming_distance,
                "candidate_scale": display_attempt.scale,
                "raster_size_px": display_attempt.sample.shape[:2][::-1],
            }
        return {
            "detected": detected,
            "crop_mode": crop_mode,
            "auto_quad": auto_quad,
            "payload": None if payload is None else {
                "user_id": payload.user_id,
                "user_name": EMPLOYEES.get(payload.user_id, f"Employee #{payload.user_id}"),
                "machine_id": payload.machine_id,
                "machine_name": MACHINES.get(payload.machine_id, f"DEV-{payload.machine_id:04X}"),
                "timestamp_min": payload.timestamp_min,
                "formatted_time_ist": timestamp_min_to_datetime(payload.timestamp_min, tz=IST).strftime("%H:%M IST · %d %b %Y"),
            },
            "metrics": {
                "pilot_zscore": result.pilot_zscore,
                "presence_probability": result.presence_probability,
                "in_band_ratio": result.in_band_ratio,
                "hamming_distance": result.ecc_hamming_distance if detected else None,
                "confidence_pct": 100 * result.confidence_score if detected else 0.0,
                "matched_scale": scale if detected else None,
                "candidate_scale": scale,
                "candidate_tile_period_px": round(TILE_SIZE / scale, 2),
                "estimated_tile_period_px": period,
                "rectification_size_px": rectification,
                "processing_ms": round((time.perf_counter() - started) * 1000, 1),
                "device": self.device_label,
                "decoder_mode": "single-tile" if min(sample.shape[:2]) == TILE_SIZE else "multi-tile",
                "applied_rotation_deg": rotation_deg,
                "display_fold": display_metrics,
            },
            "residual_heatmap_b64": base64.b64encode(heatmap).decode("ascii"),
        }

    @torch.no_grad()
    def _diagnostic_heatmap(self, sample: np.ndarray, result: DecodeResult) -> bytes:
        # Use the selected pose and the model's aligned, denoised field as a diagnostic.
        h, w = sample.shape[:2]
        x, y = (w - TILE_SIZE) // 2, (h - TILE_SIZE) // 2
        translation = np.float32([[1, 0, x], [0, 1, y], [0, 0, 1]])
        warp = result.homography_matrix @ translation
        tile = cv2.warpPerspective(sample, warp, (TILE_SIZE, TILE_SIZE),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT_101)
        tensor = torch.from_numpy(tile).permute(2, 0, 1)[None].to(self.device, dtype=torch.float32) / 255
        with self._model_lock:
            field = self.pipeline.decoder(tensor).aligned_field[0, 0].cpu().numpy()
        return diagnostic_png(field)


def _accepted(result: DecodeResult) -> bool:
    return result.decoded_payload is not None and result.ecc_hamming_distance is not None and 0 <= result.ecc_hamming_distance <= 20


def _sha256(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()
