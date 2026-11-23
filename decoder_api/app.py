"""FastAPI routes for the forensic portal, overlay SDK, and visible OptiBridge."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from core_crypto_ecc.payload import machine_name_to_id, timestamp_min_from_datetime

from . import optibridge, optibridge_pro
from .registry import DesktopRegistry, IdentityCollision
from .service import StegaLightService, read_rgb_image
from cinema_engine.video_io import MAX_VIDEO_BYTES
from cinema_engine import video_pipeline
from cinema_engine.jnd_mask import TARGET_PSNR

STATIC = Path(__file__).resolve().parent / "static"
SDK = STATIC.parents[1] / "web_sdk" / "stegalight-sdk.js"
IMAGE_LIMIT = 20 * 1024 * 1024
BURST_LIMIT = 48 * 1024 * 1024
MAX_FRAME_UPLOADS = 80


class CropOptions(BaseModel):
    quad_points: list[tuple[float, float]] | None = None
    target_size: tuple[int, int] | None = None


class DesktopIdentity(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: int = Field(ge=0, le=0xFFFFFF)
    display_name: str = Field(min_length=1, max_length=128)
    machine_name: str = Field(min_length=1, max_length=128)

    @field_validator("display_name", "machine_name")
    @classmethod
    def printable_name(cls, value: str) -> str:
        if not value.isprintable():
            raise ValueError("Names must contain printable characters")
        return value


class Message(BaseModel):
    mode: Literal['qr'] = 'qr'
    message: str = Field(min_length=1, max_length=512)
    stream_id: int = Field(1, ge=0, le=255)


class ProMessage(BaseModel):
    mode: Literal['pro']
    filename: str = Field(min_length=1, max_length=96)
    message: str | None = Field(None, min_length=1, max_length=optibridge_pro.MAX_FILE_BYTES)
    file_b64: str | None = Field(None, min_length=4, max_length=5464)


@asynccontextmanager
async def lifespan(app: FastAPI):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))
    try:
        app.state.service = StegaLightService()
        yield
    finally:
        torch.set_num_threads(previous_threads)


def _read_upload(upload: UploadFile, limit: int) -> bytes:
    content = upload.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, "Upload exceeds the size limit")
    return content


def _crop_options(quad_points: str | None, target_size: str | None) -> CropOptions:
    try:
        return CropOptions(quad_points=json.loads(quad_points) if quad_points is not None else None,
                           target_size=json.loads(target_size) if target_size is not None else None)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, 'Invalid screen corners or target size') from exc


def create_app(registry_path: Path | None = None) -> FastAPI:
    app = FastAPI(title="StegaLight", lifespan=lifespan)
    registry = DesktopRegistry(registry_path or Path(os.getenv(
        "STEGALIGHT_REGISTRY_PATH", str(STATIC.parents[1] / "artifacts" / "desktop_registry.sqlite3"))))
    registry_token = os.getenv("STEGALIGHT_REGISTRY_TOKEN")
    origins = [origin.strip() for origin in os.getenv("STEGALIGHT_ALLOWED_ORIGINS", "").split(",") if origin.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"])

    @app.get("/", include_in_schema=False)
    @app.get("/demo-screen", include_in_schema=False)
    @app.get("/verify-leak", include_in_schema=False)
    @app.get("/optibridge", include_in_schema=False)
    def page(request: Request) -> FileResponse:
        return FileResponse(STATIC / f"{request.url.path.strip('/') or 'index'}.html")

    @app.get("/web_sdk/stegalight-sdk.js", include_in_schema=False)
    def sdk() -> FileResponse:
        return FileResponse(SDK, media_type="application/javascript")

    @app.get('/cinema-demo', include_in_schema=False)
    def cinema_demo() -> FileResponse:
        return FileResponse(STATIC / 'cinema.html')

    @app.get('/api/cinema/reference')
    def cinema_reference() -> Response:
        try:
            return Response(video_pipeline.demo_video(), media_type='video/mp4')
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get('/api/cinema/presets')
    def cinema_presets() -> dict:
        return {preset: {'user_id': user, 'machine_name': machine, 'label': label}
                for preset, (user, machine, label) in video_pipeline.PRESETS.items()}

    @app.get("/api/health")
    def health(request: Request) -> dict:
        service = request.app.state.service
        return {"status": "ok", "device": service.device.type, "device_name": service.device_label,
                "checkpoint_sha256": service.checkpoint_sha256, "checkpoint_format": 5,
                "phase3": {"min_psnr_db": 40.057, "severity_1_holdout_predicted_pct": 90.0,
                           "severity_1_main_oracle_pct": 95.0, "multitile_holdout_unmarked_false_positives": 0,
                           "multitile_holdout_unmarked_count": 50, "multitile_holdout_wrong_accepts": 0,
                           "multitile_holdout_marked_count": 200}}

    @app.post("/api/registry/register")
    def register_desktop(identity: DesktopIdentity, request: Request) -> dict:
        if registry_token and not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(), f"Bearer {registry_token}".encode()
        ):
            raise HTTPException(401, "Invalid registry token", headers={"WWW-Authenticate": "Bearer"})
        try:
            machine_id = registry.register(identity.user_id, identity.display_name, identity.machine_name)
        except IdentityCollision as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"user_id": identity.user_id, "display_name": identity.display_name,
                "machine_name": identity.machine_name, "machine_id": machine_id}

    @app.get("/api/tile", response_model=None)
    def tile(
        request: Request,
        user_id: Annotated[int, Query(ge=0, le=0xFFFFFF)],
        machine_name: Annotated[str, Query(min_length=1, max_length=128)],
        timestamp_min: Annotated[int | None, Query(ge=0, le=0xFFFF)] = None,
        format: Literal["png", "json", "f32"] = "png",
    ) -> Response:
        minute = timestamp_min_from_datetime() if timestamp_min is None else timestamp_min
        machine_id = machine_name_to_id(machine_name)
        encoded = request.app.state.service.generate_tile(user_id, machine_id, minute)
        headers = {"X-Tile-PSNR-DB": f"{encoded.psnr_db:.6f}", "X-Timestamp-Min": str(minute),
                   "Cache-Control": "no-store"}
        if format == "png":
            return Response(encoded.png, media_type="image/png", headers=headers)
        if format == "f32":
            return Response(encoded.residual, media_type="application/octet-stream", headers=headers)
        return JSONResponse({"width": 256, "height": 256, "channels": 3, "encoding": "f32le-rgb-base64",
                             "residual_b64": base64.b64encode(encoded.residual).decode("ascii"),
                             "psnr_db": encoded.psnr_db, "peak_delta": encoded.peak_delta,
                             "user_id": user_id, "machine_id": machine_id, "timestamp_min": minute}, headers=headers)

    @app.post("/api/decode")
    def decode(
        request: Request, file: UploadFile, quad_points: Annotated[str | None, Form()] = None,
        target_size: Annotated[str | None, Form()] = None,
    ) -> dict:
        crop = _crop_options(quad_points, target_size)
        try:
            result = request.app.state.service.decode_uploaded_image(_read_upload(file, IMAGE_LIMIT),
                                                                     crop.quad_points, crop.target_size)
            return registry.label(video_pipeline.label_cinema_payload(result))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post('/api/decode-video')
    def decode_video(
        request: Request, file: UploadFile, quad_points: Annotated[str | None, Form()] = None,
        target_size: Annotated[str | None, Form()] = None,
    ) -> dict:
        crop = _crop_options(quad_points, target_size)
        try:
            result = video_pipeline.decode_leaked_video(_read_upload(file, MAX_VIDEO_BYTES), request.app.state.service,
                                                       crop.quad_points, crop.target_size)
            return registry.label(result)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post('/api/cinema/simulate-leak')
    def cinema_leak(
        request: Request, preset: Annotated[Literal['theatre', 'ott', 'studio'], Form()] = 'theatre',
        strength: Annotated[float, Form(ge=0., le=2.)] = .38,
        profile: Annotated[Literal['studio', 'hybrid', 'calibration'] | None, Form()] = None,
        tile_scale: Annotated[float | None, Form()] = None,
        timestamp_min: Annotated[int | None, Form(ge=0, le=0xffff)] = None,
        file: UploadFile | None = None,
    ) -> Response:
        service = request.app.state.service
        user, machine, _ = video_pipeline.PRESETS[preset]
        minute = timestamp_min_from_datetime() if timestamp_min is None else timestamp_min
        residual = service.generate_tile(user, machine_name_to_id(machine), minute).residual
        tile = np.frombuffer(residual, dtype='<f4').reshape(256, 256, 3)
        try:
            source = _read_upload(file, MAX_VIDEO_BYTES) if file is not None else None
            video = video_pipeline.watermark_video_bytes(
                source, tile, strength, seconds=3., max_side=1920 if tile_scale == 2. else 960, camera=True,
                target_psnr=TARGET_PSNR.get(profile), tile_scale=tile_scale,
            )
            result = video_pipeline.decode_leaked_video(video.content, service)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        return JSONResponse({'quality': video.quality, 'clip_b64': base64.b64encode(video.content).decode('ascii'),
                             'verdict': result}, headers={'Cache-Control': 'no-store'})

    @app.post("/api/optibridge/encode")
    def encode_bridge(body: Message | ProMessage) -> dict:
        try:
            if isinstance(body, ProMessage):
                if (body.message is None) == (body.file_b64 is None):
                    raise ValueError('Choose one text message or one file')
                data = (body.message.encode('utf-8') if body.message is not None
                        else base64.b64decode(body.file_b64, validate=True))
                return optibridge_pro.encode_pro_frames(data, body.filename)
            return optibridge.encode_message_to_frames(body.message.encode("utf-8"), body.stream_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/optibridge/decode")
    def decode_bridge(
        files: Annotated[list[UploadFile] | None, File()] = None,
        video: UploadFile | None = None,
        mode: Annotated[Literal['qr', 'pro'], Form()] = 'qr',
    ) -> dict:
        if bool(files) == bool(video) or (files and len(files) > MAX_FRAME_UPLOADS):
            raise HTTPException(422, "Upload up to 80 images or one video")
        try:
            if video is not None:
                receiver = optibridge_pro.decode_pro_frames if mode == 'pro' else None
                return optibridge.decode_optical_video(_read_upload(video, BURST_LIMIT), receiver)

            def images():
                remaining = BURST_LIMIT
                for upload in files:
                    content = _read_upload(upload, min(IMAGE_LIMIT, remaining))
                    remaining -= len(content)
                    yield read_rgb_image(content)

            if mode == 'pro':
                return optibridge_pro.decode_pro_frames((image, None) for image in images())
            return optibridge.decode_optical_burst(images())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.websocket('/api/optibridge/live')
    async def live_bridge(socket: WebSocket) -> None:
        origin = socket.headers.get('origin')
        if origin and origin != f'{"https" if socket.url.scheme == "wss" else "http"}://{socket.url.netloc}':
            await socket.close(code=1008)
            return
        await socket.accept()
        receiver = optibridge_pro.ProReceiver('live_camera')
        try:
            for _ in range(180):
                remaining = 30 - (time.perf_counter() - receiver.started)
                if remaining <= 0:
                    break
                data = await asyncio.wait_for(socket.receive_bytes(), timeout=remaining)
                if len(data) > 2 * 1024 * 1024:
                    await socket.close(code=1009)
                    return
                captured_at = time.perf_counter()
                image = await run_in_threadpool(read_rgb_image, data)
                result = await run_in_threadpool(receiver.feed, image, captured_at)
                await socket.send_json(result if result is not None else receiver.progress())
                if result is not None:
                    await socket.close()
                    return
        except WebSocketDisconnect:
            return
        except TimeoutError:
            pass
        except (KeyError, ValueError):
            await socket.close(code=1003)
            return
        await socket.close()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
