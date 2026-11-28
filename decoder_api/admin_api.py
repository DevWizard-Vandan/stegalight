"""Pilot administration, protected evidence export, and registry request schemas."""

from __future__ import annotations

from datetime import datetime
from html import escape
import hmac
import re
import secrets
import time
from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from core_crypto_ecc.payload import IST
from .admin_store import AdminStore
from .crypto_tenant import SEAL, seat_token
from .registry import DesktopRegistry, IdentityCollision
from .siem_webhook import WebhookDispatcher

CHECKPOINT_SHA256 = "f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6"
ADMIN_PREFIX = "/api/admin"
COOKIE = "stegalight_admin"
SESSION_SECONDS = 8 * 3600
CASE_PATTERN = re.compile(r"SL-[0-9]{8}-[0-9]{4,}")
PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                   "X-Content-Type-Options": "nosniff"}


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


class EndpointHeartbeat(DesktopIdentity):
    os_user: str = Field(min_length=1, max_length=128)
    agent_version: str = Field(min_length=1, max_length=32)
    strength: float = Field(ge=0, le=10)
    tile_scale: Literal[1., 2.]
    profile: Literal["standard", "stealth", "dark_stealth", "dark-stealth"]
    monitor_count: int = Field(ge=0, le=128)
    status: Literal["active", "paused"]


class AdminLogin(BaseModel):
    key: str = Field(min_length=1, max_length=4096, repr=False)


class TamperEvent(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: int = Field(ge=0, le=0xFFFFFF)
    machine_name: str = Field(min_length=1, max_length=128)
    os_user: str = Field(min_length=1, max_length=128)
    event_type: Literal["worker_terminated_restarted"]
    exit_code: int = Field(ge=-(1 << 31), le=(1 << 32) - 1)
    utc_timestamp: AwareDatetime


class WebhookConfiguration(BaseModel):
    url: str = Field(max_length=2048)
    secret: str | None = Field(default=None, max_length=4096, repr=False)
    authorization: str | None = Field(default=None, max_length=4096, repr=False)


class SeatIdentity(BaseModel):
    user_id: int = Field(ge=0, le=0xFFFF)
    machine_name: str = Field(min_length=1, max_length=128)


def valid_bearer(request: Request, key: str) -> bool:
    return hmac.compare_digest(request.headers.get("Authorization", "").encode(), f"Bearer {key}".encode())


def register_identity(registry: DesktopRegistry, identity: DesktopIdentity, *, preserve_name: bool = False) -> dict:
    try:
        machine_id = registry.register(identity.user_id, identity.display_name, identity.machine_name,
                                       replace_display_name=not preserve_name)
    except IdentityCollision as exc:
        raise HTTPException(409, str(exc)) from exc
    result = dict(user_id=identity.user_id, machine_id=machine_id, user_name=identity.display_name,
                  machine_name=identity.machine_name)
    registry.label({"payload": result})
    result["display_name"] = result.pop("user_name")
    return result


def install_admin(app: FastAPI, store: AdminStore, registry: DesktopRegistry, key: str,
                  tenant_key: bytes, webhooks: WebhookDispatcher) -> None:
    router = APIRouter(prefix=ADMIN_PREFIX)
    secret = key.encode()

    def signature(value: str) -> str:
        return hmac.digest(secret, b"stegalight/admin/session/v1/" + value.encode(), "sha256").hex()

    def valid_session(request: Request) -> bool:
        value = request.cookies.get(COOKIE, "")
        if len(value) > 150:
            return False
        expiry, separator, rest = value.partition(".")
        nonce, dot, digest = rest.partition(".")
        return bool(separator and dot and re.fullmatch(r"[0-9]{1,12}", expiry)
                    and int(expiry) > time.time() and hmac.compare_digest(
                        digest.encode(), signature(f"{expiry}.{nonce}").encode()))

    @app.middleware("http")
    async def admin_access(request: Request, call_next):
        path = request.url.path
        if not path.startswith(f"{ADMIN_PREFIX}/"):
            return await call_next(request)
        if key and not valid_bearer(request, key):
            origin = request.headers.get("origin")
            local_origin = f"{request.url.scheme}://{request.url.netloc}"
            if request.method not in ("GET", "HEAD", "OPTIONS") and origin and origin != local_origin:
                return JSONResponse({"detail": "Cross-origin admin write denied"}, status_code=403, headers=PRIVATE_HEADERS)
            if path != f"{ADMIN_PREFIX}/login" and not valid_session(request):
                headers = {**PRIVATE_HEADERS, "WWW-Authenticate": "Bearer"}
                if path.endswith("/report") and "text/html" in request.headers.get("accept", ""):
                    login = escape("/admin?" + urlencode({"next": path}), quote=True)
                    return HTMLResponse(
                        '<!doctype html><html lang="en"><meta charset="utf-8">'
                        '<title>StegaLight admin sign-in</title><link rel="stylesheet" href="/static/styles.css">'
                        '<main class="shell"><h1>Admin sign-in required</h1>'
                        f'<p><a class="button" href="{login}">Sign in to view the certificate</a></p></main></html>',
                        status_code=401, headers=headers)
                return JSONResponse({"detail": "Admin authentication required"}, status_code=401, headers=headers)
        response = await call_next(request)
        response.headers.update(PRIVATE_HEADERS)
        return response

    @router.post("/login")
    def login(body: AdminLogin, request: Request, response: Response) -> dict:
        if key and not hmac.compare_digest(body.key.encode(), secret):
            raise HTTPException(401, "Invalid admin key", headers={"WWW-Authenticate": "Bearer"})
        if key:
            value = f"{int(time.time()) + SESSION_SECONDS}.{secrets.token_urlsafe(24)}"
            response.set_cookie(COOKIE, f"{value}.{signature(value)}", max_age=SESSION_SECONDS,
                                path=ADMIN_PREFIX, httponly=True, secure=request.url.scheme == "https",
                                samesite="strict")
        return {"authenticated": True}

    @router.get("/fleet")
    def fleet(request: Request) -> dict:
        result = store.fleet()
        digest = getattr(getattr(request.app.state, "service", None), "checkpoint_sha256", None)
        result["checkpoint"] = {"sha256": digest, "verified": digest == CHECKPOINT_SHA256}
        result["tenant_seal_enabled"] = bool(tenant_key)
        return result

    @router.post("/registry/register")
    def register(identity: DesktopIdentity) -> dict:
        if tenant_key and not key:
            raise HTTPException(403, "Set STEGALIGHT_ADMIN_KEY to manage tenant seats")
        if tenant_key and identity.user_id > 0xFFFF:
            raise HTTPException(422, "Tenant user IDs must fit in 16 bits")
        try:
            machine_id = registry.register(identity.user_id, identity.display_name, identity.machine_name,
                                           tenant=bool(tenant_key))
        except IdentityCollision as exc:
            raise HTTPException(409, str(exc)) from exc
        return {**identity.model_dump(), "machine_id": machine_id}

    @router.post("/registry/seat-token")
    def issue_token(identity: SeatIdentity) -> dict:
        if not tenant_key or not key:
            raise HTTPException(403, "Configure both a tenant key and an admin key")
        from core_crypto_ecc.payload import machine_name_to_id

        row = registry.tenant_identity(identity.user_id, machine_name_to_id(identity.machine_name) & 0xFFF)
        if row is None or row[2] != identity.machine_name:
            raise HTTPException(409, "Register an unambiguous seat before issuing its tile token")
        return {"tile_token": seat_token(tenant_key, identity.user_id, identity.machine_name)}

    @router.get("/tamper-events")
    def tamper_events(limit: Annotated[int, Query(ge=1, le=100)] = 50) -> dict:
        return {"events": store.tamper_events(limit)}

    @router.get("/webhooks")
    def webhook_status() -> dict:
        return webhooks.status()

    @router.put("/webhooks")
    def configure_webhook(body: WebhookConfiguration) -> dict:
        if not key:
            raise HTTPException(403, "Set STEGALIGHT_ADMIN_KEY to change webhook settings")
        try:
            webhooks.configure(body.url.strip(), body.secret, body.authorization)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return webhooks.status()

    @router.post("/webhooks/test", status_code=202)
    def test_webhook() -> dict:
        if not key:
            raise HTTPException(403, "Set STEGALIGHT_ADMIN_KEY to send a test alert")
        if not webhooks.publish("webhook.test", {}):
            raise HTTPException(409, "Configure a webhook and ensure its delivery queue has room")
        return {"queued": True}

    @router.get("/incidents")
    def incidents(user_id: Annotated[int | None, Query(ge=0, le=0xFFFFFF)] = None,
                  machine_name: Annotated[str | None, Query(max_length=128)] = None,
                  limit: Annotated[int, Query(ge=1, le=100)] = 50,
                  offset: Annotated[int, Query(ge=0)] = 0) -> dict:
        return store.incidents(user_id=user_id, machine_name=machine_name, limit=limit, offset=offset)

    @router.get("/incidents/{case_id}")
    def incident(case_id: str) -> dict:
        evidence = store.incident(case_id) if CASE_PATTERN.fullmatch(case_id) else None
        if evidence is None:
            raise HTTPException(404, "Case not found")
        return evidence

    @router.get("/incidents/{case_id}/report", response_class=HTMLResponse)
    def report(case_id: str) -> HTMLResponse:
        return HTMLResponse(render_certificate(incident(case_id)), headers={
            "Content-Security-Policy": (
                "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; frame-ancestors 'none'"
            ),
        })

    app.include_router(router)


def render_certificate(evidence: dict) -> str:
    case = {key: escape(str(value)) if value is not None else "—" for key, value in evidence.items()}
    captured_ist = datetime.fromisoformat(evidence["created_utc"].replace("Z", "+00:00")).astimezone(IST)
    recorded_ist = captured_ist.isoformat(timespec="milliseconds")
    rows = (
        ("Pilot Z", f'{evidence["pilot_zscore"]:.2f}'),
        ("HD", case["hamming_distance"]),
        ("In-band ratio", f'{evidence["in_band_ratio"]:.3f}'),
        ("Presence", f'{evidence["presence_probability"]:.1%}'),
        ("Matched scale", case["matched_scale"]),
        ("Crop mode", case["crop_mode"]),
        ("Processing time", f'{case["processing_ms"]} ms'),
    )
    signal = "".join(f'<tr><th scope="row">{label}</th><td>{value}</td></tr>' for label, value in rows)
    seal = f'<p class="case">{SEAL}</p>' if evidence.get("crypto_verified") else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{case['case_id']} · StegaLight Forensic Certificate</title>
<link rel="stylesheet" href="/static/certificate.css"><script src="/static/certificate.js" defer></script>
</head><body><main>
<div class="toolbar"><a href="/admin">Admin console</a><button id="print" type="button">Print / Save as PDF</button></div>
<header><h1>STEGALIGHT FORENSIC ATTRIBUTION CERTIFICATE</h1><p class="case">{case['case_id']}</p>{seal}</header>
<section><h2>Attribution and timestamps</h2><dl>
<dt>Attributed user</dt><dd>{case['display_name']} · ID {case['user_id']}</dd>
<dt>Machine</dt><dd>{case['machine_name']} · ID {case['machine_id']}</dd>
<dt>Encoded minute (IST)</dt><dd>{case['encoded_time_ist']}</dd>
<dt>Encoded minute (UTC)</dt><dd>{case['encoded_time_utc']}</dd>
<dt>Received (IST)</dt><dd>{recorded_ist}</dd><dt>Received (UTC)</dt><dd>{case['created_utc']}</dd>
</dl></section>
<section><h2>Evidence and custody</h2><dl>
<dt>Submitted file</dt><dd>{case['filename']} · {case['media_type']} · {case['file_size_bytes']} bytes</dd>
<dt>SHA-256 file digest</dt><dd><code>{case['file_sha256']}</code></dd>
<dt>Source channel</dt><dd>{case['source_channel']}</dd><dt>Investigator note</dt><dd>{case['investigator_note']}</dd>
</dl></section>
<section><h2>Signal verification</h2><table><tbody>{signal}</tbody></table></section>
<section><h2>Evidence images</h2><div class="evidence">
<figure><img src="data:image/jpeg;base64,{case['preview_b64']}" alt="Submitted evidence thumbnail"><figcaption>Evidence thumbnail</figcaption></figure>
<figure><img src="data:image/png;base64,{case['heatmap_b64']}" alt="Extracted optical residual heatmap"><figcaption>Extracted optical residual heatmap</figcaption></figure>
</div></section>
<footer>The digest covers the exact submitted bytes. The encoded minute is resolved relative to intake because the watermark timestamp wraps. Attribution identifies the encoded endpoint.</footer>
</main></body></html>"""
