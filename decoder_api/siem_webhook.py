"""Bounded background delivery of signed StegaLight security events."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hmac
import http.client
import ipaddress
import json
import logging
import os
from queue import Empty, Full, Queue
import socket
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .admin_store import AdminStore

LOG = logging.getLogger(__name__)


DELIVERY_WALL_TIMEOUT_S = 6.0


@dataclass(frozen=True, repr=False)
class WebhookSettings:
    url: str
    secret: str
    authorization: str = ""
    trusted: bool = False


def _allow_private_webhooks() -> bool:
    return os.getenv("STEGALIGHT_WEBHOOK_ALLOW_PRIVATE", "").strip() == "1"


def _validate_authorization(value: str) -> None:
    if any(ord(char) < 32 or ord(char) >= 127 for char in value):
        raise ValueError("Authorization must contain printable ASCII")


def _validate_ip(raw_ip: str, *, allow_private: bool, trusted: bool) -> None:
    address = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    ip = getattr(address, "ipv4_mapped", None) or address
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        raise ValueError("Webhook destination IP is blocked (link-local/multicast/reserved)")
    if ip.is_loopback and not trusted:
        raise ValueError("Loopback webhook destinations must be set by the server operator")
    if not ip.is_global and not trusted and not (allow_private and ip.is_private):
        raise ValueError("The webhook destination is not public")


def _destination(settings: WebhookSettings):
    url = urlsplit(settings.url)
    if (not url.hostname or url.username is not None or url.fragment
            or any(ch.isspace() or ord(ch) < 32 for ch in settings.url)):
        raise ValueError("Use a complete webhook URL without credentials in its authority")
    if url.scheme != "https" and not (settings.trusted and url.scheme == "http"
                                      and url.hostname in {"localhost", "127.0.0.1", "::1"}):
        raise ValueError("Webhook URLs require HTTPS (except an environment-configured loopback receiver)")
    _ = url.port
    return url


def post_webhook(settings: WebhookSettings, body: bytes, headers: dict[str, str]) -> int:
    """Pin resolved addresses, enforce wall-clock deadline, and authenticate TLS against url.hostname."""
    url = _destination(settings)
    port = url.port or (443 if url.scheme == "https" else 80)
    allow_private = _allow_private_webhooks()
    hosts = socket.getaddrinfo(url.hostname, port, type=socket.SOCK_STREAM)
    if not hosts:
        raise ValueError("The webhook destination did not resolve")
    for entry in hosts:
        _validate_ip(entry[4][0], allow_private=allow_private, trusted=settings.trusted)

    deadline = time.monotonic() + DELIVERY_WALL_TIMEOUT_S
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    target = (url.path or "/") + ("?" + url.query if url.query else "")
    last_error: Exception | None = None
    for entry in hosts:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Webhook delivery exceeded total wall-clock timeout")
        address = entry[4][0]
        timeout = max(0.5, min(4.0, remaining))
        connection = connection_type(url.hostname, port, timeout=timeout)
        # HTTPConnection.connect uses this factory. TLS still authenticates url.hostname.
        connection._create_connection = (
            lambda _, conn_timeout, source, addr=address: socket.create_connection((addr, port), conn_timeout, source)
        )
        try:
            connection.request("POST", target, body=body, headers=headers)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Webhook delivery exceeded total wall-clock timeout")
            if connection.sock is not None:
                connection.sock.settimeout(max(0.25, remaining))
            return connection.getresponse().status
        except (OSError, http.client.HTTPException) as exc:
            last_error = exc
        finally:
            connection.close()
    assert last_error is not None
    raise last_error


class WebhookDispatcher:
    def __init__(self, store: AdminStore) -> None:
        self.store = store
        self._settings = WebhookSettings(os.getenv("STEGALIGHT_WEBHOOK_URL", ""),
                                        os.getenv("STEGALIGHT_WEBHOOK_SECRET", ""),
                                        os.getenv("STEGALIGHT_WEBHOOK_AUTHORIZATION", ""), True)
        if self._settings.url:
            _destination(self._settings)
        if self._settings.authorization:
            _validate_authorization(self._settings.authorization)
        self._lock = threading.Lock()
        self._queue = Queue(maxsize=64)
        self._thread = None

    def configure(self, url: str, secret: str | None, authorization: str | None) -> None:
        with self._lock:
            existing = self._settings
            same_url = url == existing.url
            # Retained secrets never follow a change of destination.
            updated = WebhookSettings(url, (existing.secret if same_url else "") if secret is None else secret,
                                      (existing.authorization if same_url else "") if authorization is None else authorization,
                                      existing.trusted and same_url)
            allow_private = _allow_private_webhooks()
            if url:
                parsed = _destination(updated)
                if not updated.trusted:
                    host = parsed.hostname
                    if host == "localhost" or (host.endswith(".local") and not allow_private):
                        raise ValueError("Private destinations must be set by the server operator")
                    try:
                        ipaddress.ip_address(host)
                    except ValueError:
                        pass  # DNS results are checked and pinned at delivery time.
                    else:
                        _validate_ip(host, allow_private=allow_private, trusted=False)
            _validate_authorization(updated.authorization)
            self._settings = updated if url else replace(updated, secret="", authorization="")

    def status(self) -> dict:
        config = self._settings
        return {"configured": bool(config.url), "destination_host": urlsplit(config.url).hostname,
                "signed": bool(config.secret), "deliveries": self.store.webhook_deliveries()}

    def publish(self, event: str, data: dict) -> bool:
        with self._lock:
            settings = self._settings
            if not settings.url:
                return False
            try:
                self._queue.put_nowait((settings, event, data))
            except Full:
                LOG.warning("Webhook queue is full for event %s", event)
                return False
            if self._thread is None:
                self._thread = threading.Thread(target=self._drain, name="StegaLight SIEM", daemon=True)
                self._thread.start()
        return True

    def _drain(self) -> None:
        while True:
            try:
                settings, event, data = self._queue.get(timeout=1)
            except Empty:
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            try:
                self._deliver(settings, event, data)
            except Exception:
                LOG.exception("Could not record webhook delivery for %s", event)
            finally:
                self._queue.task_done()

    def _deliver(self, settings: WebhookSettings, event: str, data: dict) -> None:
        url = _destination(settings)
        envelope = {"event": event, "event_id": str(uuid4()), "source": "stegalight",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(), "data": data}
        host = url.hostname
        workflow = host.endswith((".logic.azure.com", ".powerplatform.com"))
        if workflow or host in {"hooks.slack.com", "hooks.slack-gov.com", "outlook.office.com"} or host.endswith(".webhook.office.com"):
            reference = data.get("case_id") or (f"Endpoint #{data['user_id']}" if "user_id" in data else "delivery test")
            summary = f"StegaLight {event} · {reference}"
            envelope["text"] = summary
            if workflow:
                envelope.update(type="message", attachments=[{
                    "contentType": "application/vnd.microsoft.card.adaptive", "contentUrl": None,
                    "content": {"type": "AdaptiveCard", "version": "1.2",
                                "body": [{"type": "TextBlock", "text": summary, "wrap": True}]},
                }])
        payload = envelope
        if url.path.rstrip("/").endswith(("/services/collector/event", "/services/collector")):
            payload = {"event": envelope, "source": "stegalight", "sourcetype": "stegalight:security"}
        elif "/dataCollectionRules/" in url.path and "/streams/" in url.path:
            payload = [envelope]
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-StegaLight-Event": event}
        if settings.secret:
            headers["X-StegaLight-Signature"] = "sha256=" + hmac.digest(settings.secret.encode(), body, "sha256").hex()
        if settings.authorization:
            headers["Authorization"] = settings.authorization
        started = time.monotonic()
        try:
            status = post_webhook(settings, body, headers)
        except (OSError, http.client.HTTPException, ValueError):
            status = None
        self.store.record_webhook(event, status, round((time.monotonic() - started) * 1000, 2))
