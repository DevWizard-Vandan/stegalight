"""FastAPI routes for the forensic portal, overlay SDK, and visible OptiBridge."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from core_crypto_ecc.payload import IST, StegaPayload, machine_name_to_id, timestamp_min_from_datetime

from . import optibridge, optibridge_pro
from .admin_api import DesktopIdentity, EndpointHeartbeat, TamperEvent, install_admin, register_identity, valid_bearer
from .admin_store import AdminStore, UTC
from .crypto_tenant import pack_authenticated_payload, resolve_tenant_minute, seat_token, tile_shift, unpack_authenticated_payload
from .registry import DesktopRegistry, IdentityCollision
from .service import ServiceBusyError, StegaLightService, read_rgb_image
from .siem_webhook import WebhookDispatcher
from cinema_engine.video_io import MAX_VIDEO_BYTES
from cinema_engine import video_pipeline
from cinema_engine.jnd_mask import TARGET_PSNR

STATIC = Path(__file__).resolve().parent / "static"
SDK = STATIC.parents[1] / "web_sdk" / "stegalight-sdk.js"
IMAGE_LIMIT = 20 * 1024 * 1024
BURST_LIMIT = 48 * 1024 * 1024
MAX_FRAME_UPLOADS = 80
MULTIPART_OVERHEAD = 1024 * 1024
UPLOAD_BODY_LIMITS = {
    "/api/decode": IMAGE_LIMIT + MULTIPART_OVERHEAD,
    "/api/decode-video": MAX_VIDEO_BYTES + MULTIPART_OVERHEAD,
    "/api/cinema/simulate-leak": MAX_VIDEO_BYTES + MULTIPART_OVERHEAD,
    "/api/optibridge/decode": BURST_LIMIT + 2 * MULTIPART_OVERHEAD,
}


class _BodyTooLarge(Exception):
    pass


class _UploadSizeLimitMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        limit = UPLOAD_BODY_LIMITS.get(scope.get("path", ""))
        if limit is None:
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", ()):
            if name == b"content-length":
                try:
                    length = int(value)
                except ValueError:
                    response = JSONResponse({"detail": "Invalid Content-Length header"}, status_code=400)
                    await response(scope, receive, send)
                    return
                if length > limit:
                    response = JSONResponse({"detail": "Upload exceeds the size limit"}, status_code=413)
                    await response(scope, receive, send)
                    return
                break
        received = 0
        too_large = False
        response_started = False

        async def tracked_send(message) -> None:
            nonlocal response_started
            if too_large:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def limited_receive():
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    too_large = True
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _BodyTooLarge:
            pass
        if too_large and not response_started:
            response = JSONResponse({"detail": "Upload exceeds the size limit"}, status_code=413)
            await response(scope, receive, send)


class CropOptions(BaseModel):
    quad_points: list[tuple[float, float]] | None = None
    target_size: tuple[int, int] | None = None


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
    tenant_key = os.getenv("STEGALIGHT_TENANT_KEY", "").encode()
    admin_key = os.getenv("STEGALIGHT_ADMIN_KEY", "")
    evidence_signing_key = os.getenv("STEGALIGHT_EVIDENCE_SIGNING_KEY", "").encode()
    production_mode = os.getenv("STEGALIGHT_PRODUCTION_MODE", "").strip() == "1"
    enable_optibridge = os.getenv("STEGALIGHT_ENABLE_OPTIBRIDGE", "").strip() == "1"
    if production_mode:
        if any(len(secret) < 24 for secret in (admin_key, registry_token or "", tenant_key.decode("utf-8", errors="ignore"))):
            raise RuntimeError(
                "STEGALIGHT_PRODUCTION_MODE=1 requires STEGALIGHT_ADMIN_KEY, "
                "STEGALIGHT_REGISTRY_TOKEN, and STEGALIGHT_TENANT_KEY to each be at least 24 characters"
            )
    store = AdminStore(registry.path)
    webhooks = WebhookDispatcher(store)
    app.state.admin_store = store
    origins = [origin.strip() for origin in os.getenv("STEGALIGHT_ALLOWED_ORIGINS", "").split(",") if origin.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"])
    app.add_middleware(_UploadSizeLimitMiddleware)
    install_admin(app, store, registry, admin_key, tenant_key, webhooks, evidence_signing_key)

    def _require_demo_enabled() -> None:
        if production_mode:
            raise HTTPException(403, "Demo routes are disabled in production mode")

    def _require_optibridge_enabled() -> None:
        if production_mode and not enable_optibridge:
            raise HTTPException(403, "OptiBridge is disabled in production mode")

    @app.get("/", include_in_schema=False)
    @app.get("/admin", include_in_schema=False)
    @app.get("/demo-screen", include_in_schema=False)
    @app.get("/verify-leak", include_in_schema=False)
    @app.get("/optibridge", include_in_schema=False)
    def page(request: Request) -> FileResponse:
        route_path = request.url.path.strip('/') or 'index'
        if route_path == 'demo-screen':
            _require_demo_enabled()
        elif route_path == 'optibridge':
            _require_optibridge_enabled()
        return FileResponse(STATIC / f"{route_path}.html")

    @app.get("/web_sdk/stegalight-sdk.js", include_in_schema=False)
    def sdk() -> FileResponse:
        _require_demo_enabled()
        return FileResponse(SDK, media_type="application/javascript")

    @app.get('/cinema-demo', include_in_schema=False)
    def cinema_demo() -> FileResponse:
        _require_demo_enabled()
        return FileResponse(STATIC / 'cinema.html')

    @app.get('/api/cinema/reference')
    def cinema_reference() -> Response:
        _require_demo_enabled()
        try:
            return Response(video_pipeline.demo_video(), media_type='video/mp4')
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get('/api/cinema/presets')
    def cinema_presets() -> dict:
        _require_demo_enabled()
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

    def require_registry_token(request: Request) -> None:
        if (production_mode and not registry_token) or (registry_token and not valid_bearer(request, registry_token)):
            raise HTTPException(401, "Invalid registry token", headers={"WWW-Authenticate": "Bearer"})

    def tenant_seat(request: Request, user_id: int, machine_name: str) -> tuple[int, str, str]:
        supplied = request.headers.get("X-StegaLight-Seat-Token", "")
        if user_id > 0xFFFF or not hmac.compare_digest(supplied.encode(), seat_token(tenant_key, user_id, machine_name).encode()):
            raise HTTPException(401, "Invalid tenant seat token")
        row = registry.tenant_identity(user_id, machine_name_to_id(machine_name) & 0xFFF)
        if row is None or row[2] != machine_name:
            raise HTTPException(409, "Tenant seat is unregistered or ambiguous")
        return row

    @app.post("/api/registry/register")
    def register_desktop(identity: DesktopIdentity, request: Request, preserve_display_name: bool = False) -> dict:
        require_registry_token(request)
        if tenant_key:
            machine_id, name, machine = tenant_seat(request, identity.user_id, identity.machine_name)
            return {"user_id": identity.user_id, "display_name": name, "machine_name": machine, "machine_id": machine_id}
        return register_identity(registry, identity, preserve_name=preserve_display_name)

    @app.post("/api/registry/heartbeat")
    def heartbeat(body: EndpointHeartbeat, request: Request) -> dict:
        require_registry_token(request)
        if tenant_key:
            tenant_seat(request, body.user_id, body.machine_name)
        try:
            return store.heartbeat(body.model_dump(), request.client.host if request.client else None)
        except IdentityCollision as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/registry/tamper-event", status_code=201)
    def report_tamper(body: TamperEvent, request: Request) -> dict:
        if not registry_token:
            raise HTTPException(401, "Configure a registry token to accept tamper events")
        require_registry_token(request)
        if tenant_key:
            tenant_seat(request, body.user_id, body.machine_name)
        record = store.record_tamper(**body.model_dump())
        webhooks.publish("endpoint.tamper", record)
        return record

    @app.get("/api/tile", response_model=None)
    def tile(
        request: Request,
        user_id: Annotated[int, Query(ge=0, le=0xFFFFFF)],
        machine_name: Annotated[str, Query(min_length=1, max_length=128)],
        timestamp_min: Annotated[int | None, Query(ge=0, le=0xFFFF)] = None,
        format: Literal["png", "json", "f32"] = "png",
    ) -> Response:
        current_minute = timestamp_min_from_datetime()
        minute = current_minute if timestamp_min is None else timestamp_min
        machine_id = machine_name_to_id(machine_name)
        service = request.app.state.service
        if tenant_key:
            tenant_seat(request, user_id, machine_name)
            if minute != current_minute and not (admin_key and valid_bearer(request, admin_key)):
                raise HTTPException(403, "Tenant seats can emit only the current server minute")
            sealed = pack_authenticated_payload(tenant_key, user_id, machine_id, minute)
            encoded = service.generate_tile(sealed.user_id, sealed.machine_id, sealed.timestamp_min).shifted(
                *tile_shift(tenant_key, minute))
        else:
            encoded = service.generate_tile(user_id, machine_id, minute)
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

    def tenant_verdict(result: dict, received: datetime) -> dict:
        if not tenant_key:
            return registry.label(result)
        raw = result.get("payload")
        result["crypto_verified"] = False
        if not result["detected"] or raw is None:
            result["crypto_status"] = "not_detected"
            return result
        encrypted = StegaPayload(raw["user_id"], raw["machine_id"], raw["timestamp_min"])
        decoded = unpack_authenticated_payload(tenant_key, encrypted)
        identity = registry.tenant_identity(decoded.user_id, decoded.machine_id) if decoded is not None else None
        if identity is None or decoded is None:
            result.update(detected=False, payload=None, crypto_status="invalid_signature")
            return result
        machine_id, display_name, machine_name = identity
        resolved = resolve_tenant_minute(decoded.timestamp_min, received)
        result.update(crypto_verified=True, crypto_status="verified", payload={
            "user_id": decoded.user_id, "user_name": display_name, "machine_id": machine_id, "machine_name": machine_name,
            "timestamp_min": timestamp_min_from_datetime(resolved),
            "formatted_time_ist": resolved.astimezone(IST).strftime("%H:%M IST · %d %b %Y"),
        })
        return result

    def record_confirmed(result: dict, content: bytes, file: UploadFile, media_type: str, received: datetime,
                         investigator_note: str | None, source_channel: str | None) -> dict:
        result = tenant_verdict(result, received)
        if result["detected"]:
            case_id = store.record_incident(result, content, media_type=media_type, filename=file.filename,
                                            investigator_note=investigator_note, source_channel=source_channel,
                                            received=received)
            result["case_id"] = case_id
            identity = result["payload"]
            metrics = result["metrics"]
            webhooks.publish("leak.confirmed", {
                "case_id": case_id, "media_type": media_type, "user_id": identity["user_id"],
                "machine_id": identity["machine_id"], "machine_name": identity["machine_name"],
                "crypto_verified": bool(result.get("crypto_verified")), "pilot_zscore": metrics["pilot_zscore"],
                "hamming_distance": metrics["hamming_distance"],
            })
        return result

    @app.post("/api/decode")
    def decode(
        request: Request, file: UploadFile, quad_points: Annotated[str | None, Form()] = None,
        target_size: Annotated[str | None, Form()] = None,
        investigator_note: Annotated[str | None, Form(max_length=1000)] = None,
        source_channel: Annotated[str | None, Form(max_length=80)] = None,
    ) -> dict:
        request.app.state.require_admin(request)
        received = datetime.now(UTC)
        crop = _crop_options(quad_points, target_size)
        try:
            content = _read_upload(file, IMAGE_LIMIT)
            try:
                result = request.app.state.service.decode_uploaded_image(content, crop.quad_points, crop.target_size)
            except ServiceBusyError as exc:
                raise HTTPException(503, str(exc), headers={"Retry-After": "5"}) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return record_confirmed(video_pipeline.label_cinema_payload(result), content, file, "image", received,
                                    investigator_note, source_channel)
        finally:
            file.file.close()

    @app.post('/api/decode-video')
    def decode_video(
        request: Request, file: UploadFile, quad_points: Annotated[str | None, Form()] = None,
        target_size: Annotated[str | None, Form()] = None,
        investigator_note: Annotated[str | None, Form(max_length=1000)] = None,
        source_channel: Annotated[str | None, Form(max_length=80)] = None,
    ) -> dict:
        request.app.state.require_admin(request)
        received = datetime.now(UTC)
        crop = _crop_options(quad_points, target_size)
        try:
            content = _read_upload(file, MAX_VIDEO_BYTES)
            try:
                result = video_pipeline.decode_leaked_video(content, request.app.state.service,
                                                           crop.quad_points, crop.target_size)
            except ServiceBusyError as exc:
                raise HTTPException(503, str(exc), headers={"Retry-After": "5"}) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return record_confirmed(result, content, file, "video", received, investigator_note, source_channel)
        finally:
            file.file.close()

    @app.post('/api/cinema/simulate-leak')
    def cinema_leak(
        request: Request, preset: Annotated[Literal['theatre', 'ott', 'studio'], Form()] = 'theatre',
        strength: Annotated[float, Form(ge=0., le=2.)] = .38,
        profile: Annotated[Literal['studio', 'hybrid', 'calibration'] | None, Form()] = None,
        tile_scale: Annotated[float | None, Form()] = None,
        timestamp_min: Annotated[int | None, Form(ge=0, le=0xffff)] = None,
        file: UploadFile | None = None,
    ) -> Response:
        if production_mode or tenant_key:
            raise HTTPException(403, "The public cinema simulation is available in unsealed demo mode")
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
        finally:
            if file is not None:
                file.file.close()
        return JSONResponse({'quality': video.quality, 'clip_b64': base64.b64encode(video.content).decode('ascii'),
                             'verdict': result}, headers={'Cache-Control': 'no-store'})

    @app.post("/api/optibridge/encode")
    def encode_bridge(body: Message | ProMessage) -> dict:
        _require_optibridge_enabled()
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
        _require_optibridge_enabled()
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
        finally:
            if video is not None:
                video.file.close()
            for upload in files or ():
                upload.file.close()

    @app.websocket('/api/optibridge/live')
    async def live_bridge(socket: WebSocket) -> None:
        if production_mode and not enable_optibridge:
            await socket.close(code=1008)
            return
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
