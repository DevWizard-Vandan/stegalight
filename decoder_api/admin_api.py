"""Pilot administration, protected evidence export, and registry request schemas."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from html import escape
import hmac
import logging
import math
import os
import re
import secrets
import threading
import time
from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from core_crypto_ecc.payload import IST
from .admin_store import AdminStore
from .crypto_tenant import SEAL, seat_token
from .evidence_bundle import build_evidence_bundle
from .registry import DesktopRegistry, IdentityCollision
from .siem_webhook import WebhookDispatcher

LOG = logging.getLogger(__name__)
CHECKPOINT_SHA256 = "f90903093bb318e1bf84ed26a5f234ff9a2956620e2de98b14a70a1dc13637e6"
ADMIN_PREFIX = "/api/admin"
COOKIE = "stegalight_admin"
SESSION_SECONDS = 8 * 3600
MAX_AUTH_FAILURES = 5
AUTH_WINDOW_SECONDS = 60.0
AUTH_BASE_LOCKOUT_SECONDS = 30.0
AUTH_MAX_LOCKOUT_SECONDS = 480.0
CASE_PATTERN = re.compile(r"SL-[0-9]{8}-[0-9]{4,}")
PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                   "X-Content-Type-Options": "nosniff"}


class _AuthRateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, tuple[deque[float], int, float]] = {}

    def retry_after(self, client_ip: str) -> int | None:
        now = time.monotonic()
        with self._lock:
            entry = self._records.get(client_ip)
            if entry is None:
                return None
            failures, strikes, blocked_until = entry
            while failures and now - failures[0] > AUTH_WINDOW_SECONDS:
                failures.popleft()
            if now < blocked_until:
                return max(1, math.ceil(blocked_until - now))
            if not failures and strikes == 0:
                self._records.pop(client_ip, None)
            return None

    def record_failure(self, client_ip: str) -> int | None:
        now = time.monotonic()
        with self._lock:
            if len(self._records) > 4096 and client_ip not in self._records:
                stale = [ip for ip, (f, _, until) in self._records.items() if not f and now >= until]
                for ip in stale:
                    self._records.pop(ip, None)
            failures, strikes, blocked_until = self._records.get(client_ip, (deque(), 0, 0.0))
            while failures and now - failures[0] > AUTH_WINDOW_SECONDS:
                failures.popleft()
            failures.append(now)
            if len(failures) >= MAX_AUTH_FAILURES:
                strikes += 1
                duration = min(AUTH_MAX_LOCKOUT_SECONDS, AUTH_BASE_LOCKOUT_SECONDS * (2 ** (strikes - 1)))
                blocked_until = max(blocked_until, now + duration)
                failures.clear()
                self._records[client_ip] = (failures, strikes, blocked_until)
                return max(1, math.ceil(blocked_until - now))
            self._records[client_ip] = (failures, strikes, blocked_until)
            return None

    def reset(self, client_ip: str) -> None:
        with self._lock:
            self._records.pop(client_ip, None)


def _trusted_proxies() -> set[str]:
    raw = os.getenv("STEGALIGHT_FORWARDED_ALLOW_IPS", "127.0.0.1,::1")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _request_scheme(request: Request) -> str:
    if request.url.scheme == "https" or os.getenv("STEGALIGHT_FORCE_HTTPS") == "1":
        return "https"
    trusted = _trusted_proxies()
    client_host = request.client.host if request.client else ""
    if "*" in trusted or client_host in trusted:
        forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if forwarded in ("http", "https"):
            return forwarded
    return request.url.scheme


def _client_ip(request: Request) -> str:
    client_host = request.client.host if request.client else "unknown"
    trusted = _trusted_proxies()
    if "*" in trusted or client_host in trusted:
        forwarded_for = request.headers.get("x-forwarded-for", "")
        if forwarded_for:
            hops = [hop.strip() for hop in forwarded_for.split(",") if hop.strip()]
            if hops:
                return hops[-1]
    return client_host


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
    profile: Literal["adaptive", "standard", "stealth", "dark_stealth", "dark-stealth"]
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
                  tenant_key: bytes, webhooks: WebhookDispatcher,
                  evidence_signing_key: bytes = b"") -> None:
    router = APIRouter(prefix=ADMIN_PREFIX)
    secret = key.encode()
    limiter = _AuthRateLimiter()
    session_lock = threading.Lock()
    session_epoch = 1
    revoked_tokens: dict[str, int] = {}

    def signature(value: str) -> str:
        return hmac.digest(secret, b"stegalight/admin/session/v1/" + value.encode(), "sha256").hex()

    def _parse_cookie(raw_value: str) -> tuple[int, int, str, str] | None:
        if len(raw_value) > 180:
            return None
        parts = raw_value.split(".")
        if len(parts) != 4:
            return None
        epoch_s, expiry_s, nonce, digest = parts
        if not (re.fullmatch(r"[0-9]{1,9}", epoch_s) and re.fullmatch(r"[0-9]{1,12}", expiry_s) and nonce):
            return None
        return int(epoch_s), int(expiry_s), nonce, digest

    def valid_session(request: Request) -> bool:
        parsed = _parse_cookie(request.cookies.get(COOKIE, ""))
        if parsed is None:
            return False
        epoch, expiry, nonce, digest = parsed
        now = time.time()
        if expiry <= now:
            return False
        with session_lock:
            if epoch != session_epoch:
                return False
            if nonce in revoked_tokens:
                return False
        return hmac.compare_digest(digest.encode(), signature(f"{epoch}.{expiry}.{nonce}").encode())

    def _revoke_request_cookie(request: Request) -> None:
        parsed = _parse_cookie(request.cookies.get(COOKIE, ""))
        if parsed is None:
            return
        _, expiry, nonce, _ = parsed
        now = int(time.time())
        with session_lock:
            stale = [token for token, exp in revoked_tokens.items() if exp <= now]
            for token in stale:
                revoked_tokens.pop(token, None)
            revoked_tokens[nonce] = expiry

    def require_admin(request: Request) -> None:
        if not key and not tenant_key:
            return
        if tenant_key and not key:
            raise HTTPException(403, "Set STEGALIGHT_ADMIN_KEY to decode tenant-sealed media")
        client_ip = _client_ip(request)
        if request.headers.get("authorization"):
            retry_after = limiter.retry_after(client_ip)
            if retry_after is not None:
                raise HTTPException(429, "Too many failed authentication attempts",
                                    headers={"Retry-After": str(retry_after)})
            if valid_bearer(request, key):
                limiter.reset(client_ip)
                return
            retry_after = limiter.record_failure(client_ip)
            LOG.warning("Rejected admin bearer auth from %s on %s", client_ip, request.url.path)
            if retry_after is not None:
                raise HTTPException(429, "Too many failed authentication attempts",
                                    headers={"Retry-After": str(retry_after)})
            raise HTTPException(401, "Admin authentication required", headers={"WWW-Authenticate": "Bearer"})
        if valid_session(request):
            return
        raise HTTPException(401, "Admin authentication required", headers={"WWW-Authenticate": "Bearer"})

    app.state.require_admin = require_admin

    @app.middleware("http")
    async def admin_access(request: Request, call_next):
        path = request.url.path
        if not path.startswith(f"{ADMIN_PREFIX}/"):
            return await call_next(request)
        if tenant_key and not key:
            return JSONResponse(
                {"detail": "Set STEGALIGHT_ADMIN_KEY to access admin endpoints when tenant sealing is enabled"},
                status_code=403, headers=PRIVATE_HEADERS)
        client_ip = _client_ip(request)
        if key:
            origin = request.headers.get("origin")
            local_origin = f"{_request_scheme(request)}://{request.url.netloc}"
            if request.method not in ("GET", "HEAD", "OPTIONS") and origin and origin != local_origin:
                return JSONResponse({"detail": "Cross-origin admin write denied"}, status_code=403, headers=PRIVATE_HEADERS)
            if request.headers.get("authorization"):
                retry_after = limiter.retry_after(client_ip)
                if retry_after is not None:
                    return JSONResponse({"detail": "Too many failed authentication attempts"}, status_code=429,
                                        headers={**PRIVATE_HEADERS, "Retry-After": str(retry_after)})
                if valid_bearer(request, key):
                    limiter.reset(client_ip)
                    response = await call_next(request)
                    response.headers.update(PRIVATE_HEADERS)
                    return response
                retry_after = limiter.record_failure(client_ip)
                LOG.warning("Rejected admin bearer auth from %s on %s", client_ip, path)
                if retry_after is not None:
                    return JSONResponse({"detail": "Too many failed authentication attempts"}, status_code=429,
                                        headers={**PRIVATE_HEADERS, "Retry-After": str(retry_after)})
                return JSONResponse({"detail": "Admin authentication required"}, status_code=401,
                                    headers={**PRIVATE_HEADERS, "WWW-Authenticate": "Bearer"})
            if path == f"{ADMIN_PREFIX}/login":
                retry_after = limiter.retry_after(client_ip)
                if retry_after is not None:
                    return JSONResponse({"detail": "Too many failed admin login attempts"}, status_code=429,
                                        headers={**PRIVATE_HEADERS, "Retry-After": str(retry_after)})
            elif path != f"{ADMIN_PREFIX}/logout" and not valid_session(request):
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
        if key:
            client_ip = _client_ip(request)
            retry_after = limiter.retry_after(client_ip)
            if retry_after is not None:
                raise HTTPException(429, "Too many failed admin login attempts",
                                    headers={"Retry-After": str(retry_after)})
            if not hmac.compare_digest(body.key.encode(), secret):
                retry_after = limiter.record_failure(client_ip)
                LOG.warning("Failed admin login attempt from %s", client_ip)
                if retry_after is not None:
                    raise HTTPException(429, "Too many failed admin login attempts",
                                        headers={"Retry-After": str(retry_after)})
                raise HTTPException(401, "Invalid admin key", headers={"WWW-Authenticate": "Bearer"})
            limiter.reset(client_ip)
            with session_lock:
                epoch = session_epoch
            value = f"{epoch}.{int(time.time()) + SESSION_SECONDS}.{secrets.token_urlsafe(24)}"
            response.set_cookie(COOKIE, f"{value}.{signature(value)}", max_age=SESSION_SECONDS,
                                path="/", httponly=True, secure=_request_scheme(request) == "https",
                                samesite="strict")
        return {"authenticated": True}

    @router.post("/logout")
    def logout(request: Request, response: Response) -> dict:
        _revoke_request_cookie(request)
        response.delete_cookie(COOKIE, path="/", httponly=True, secure=_request_scheme(request) == "https",
                               samesite="strict")
        return {"authenticated": False}

    @router.post("/logout-all")
    def logout_all(request: Request, response: Response) -> dict:
        nonlocal session_epoch
        with session_lock:
            session_epoch += 1
            revoked_tokens.clear()
        response.delete_cookie(COOKIE, path="/", httponly=True, secure=_request_scheme(request) == "https",
                               samesite="strict")
        return {"authenticated": False, "sessions_revoked": True}

    @router.get("/fleet")
    def fleet(request: Request) -> dict:
        result = store.fleet()
        digest = getattr(getattr(request.app.state, "service", None), "checkpoint_sha256", None)
        result["checkpoint"] = {"sha256": digest, "verified": digest == CHECKPOINT_SHA256}
        result["tenant_seal_enabled"] = bool(tenant_key)
        result["auth_enabled"] = bool(key)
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

    @router.get("/incidents/{case_id}/bundle")
    def evidence_bundle(case_id: str, request: Request) -> JSONResponse:
        evidence = incident(case_id)
        digest = getattr(getattr(request.app.state, "service", None), "checkpoint_sha256", None)
        signing_key = evidence_signing_key or tenant_key
        bundle = build_evidence_bundle(evidence, checkpoint_sha256=digest, signing_key=signing_key)
        return JSONResponse(
            bundle,
            headers={"Content-Disposition": f'attachment; filename="{case_id}-evidence-bundle.json"'},
        )

    app.include_router(router)


def render_certificate(evidence: dict) -> str:
    case = {key: escape(str(value)) if value is not None else "—" for key, value in evidence.items()}
    captured_ist = datetime.fromisoformat(evidence["created_utc"].replace("Z", "+00:00")).astimezone(IST)
    recorded_ist = captured_ist.isoformat(timespec="milliseconds")
    rows = (
        ("Pilot Z", f'{evidence["pilot_zscore"]:.2f}' if evidence.get("pilot_zscore") is not None else "—"),
        ("HD", case["hamming_distance"]),
        ("In-band ratio", f'{evidence["in_band_ratio"]:.3f}' if evidence.get("in_band_ratio") is not None else "—"),
        ("Presence", f'{evidence["presence_probability"]:.1%}' if evidence.get("presence_probability") is not None else "—"),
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
<div class="toolbar"><a href="/admin">Admin console</a><div class="toolbar-actions"><a class="button secondary" href="/api/admin/incidents/{case['case_id']}/bundle" download>Export Signed JSON Bundle</a><button id="print" type="button">Print / Save as PDF</button></div></div>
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
