"""Endpoint tile fetch, offline cache, and local generation opt-in."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
import getpass
import hashlib
from http.client import HTTPException
import json
import logging
import os
from pathlib import Path
import socket
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np

from .compositor import TILE_SHAPE

LOG = logging.getLogger(__name__)
TILE_BYTES = int(np.prod(TILE_SHAPE)) * 4
HEADER_LIMIT = 4096
CACHE_VERSION = 1
AGENT_VERSION = "9.5.0"
CHECKPOINT = Path(__file__).resolve().parents[1] / "artifacts" / "steganet_phase3.pt"
CONFIG_FIELDS = {
    "server_url": ("server", (str,)),
    "registry_token": ("registry_token", (str,)),
    "tile_token": ("tile_token", (str,)),
    "user_id": ("user_id", (int,)),
    "machine_name": ("machine", (str,)),
    "display_name": ("display_name", (str,)),
    "strength": ("strength", (int, float)),
    "tile_scale": ("tile_scale", (int, float)),
    "profile": ("profile", (str,)),
    "primary_only": ("primary_only", (bool,)),
    "managed": ("managed", (bool,)),
    "watchdog": ("watchdog", (bool,)),
}


def load_agent_config(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError("Agent config must be a JSON object")
    defaults = {}
    for field, value in document.items():
        if field not in CONFIG_FIELDS:
            raise ValueError(f"Unknown agent config field {field!r}")
        key, accepted = CONFIG_FIELDS[field]
        if type(value) not in accepted:
            raise ValueError(f"Invalid type for agent config field {field!r}")
        defaults[key] = value
    return defaults


@dataclass(frozen=True)
class Tile:
    residual: np.ndarray
    minute: int
    source: str


def default_cache_path() -> Path:
    local = os.getenv("LOCALAPPDATA")
    return ((Path(local) / "StegaLight") if local else Path.home() / ".stegalight") / "tile_cache.bin"


class TileClient:
    def __init__(
        self, server: str, user_id: int, *, machine_name: str | None = None, display_name: str | None = None,
        cache_path: Path | None = None, timeout: float = 5.0, offline_local: bool = False,
        checkpoint: Path = CHECKPOINT, registry_token: str | None = None, tile_token: str | None = None,
    ) -> None:
        self.server = server.rstrip("/")
        url = urlsplit(self.server)
        if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment or url.username:
            raise ValueError("Server must be an HTTP(S) base URL")
        self.machine_name = (machine_name if machine_name is not None else socket.gethostname().upper()).strip()
        self.display_name = (display_name if display_name is not None else getpass.getuser()).strip()
        if not 0 <= user_id <= 0xFFFFFF:
            raise ValueError("User ID must be between 0 and 16777215")
        if not all(1 <= len(name) <= 128 and name.isprintable() for name in (self.machine_name, self.display_name)):
            raise ValueError("Display and machine names must contain 1 to 128 printable characters")
        self.user_id = user_id
        self.cache_path = cache_path if cache_path is not None else default_cache_path()
        self.timeout = timeout
        self.offline_local = offline_local
        self.checkpoint = checkpoint
        self.registry_token = registry_token
        self.tile_token = tile_token
        self.registered = False
        self.tile_error: str | None = None
        self.os_user = getpass.getuser()
        self._last_tile: Tile | None = None
        self._identity = {"user_id": self.user_id, "display_name": self.display_name,
                          "machine_name": self.machine_name}
        self._cache_key = {"server": self.server, "user_id": self.user_id, "machine_name": self.machine_name}
        if tile_token:
            self._cache_key["seat_fingerprint"] = hashlib.sha256(tile_token.encode()).hexdigest()

    @property
    def portal_url(self) -> str:
        return f"{self.server}/verify-leak"

    @staticmethod
    def _parse_tile(raw: bytes, minute: int, source: str) -> Tile:
        if len(raw) != TILE_BYTES or not 0 <= minute <= 0xFFFF:
            raise ValueError("Invalid tile size or timestamp")
        residual = np.frombuffer(raw, dtype="<f4").reshape(TILE_SHAPE)
        if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 1:
            raise ValueError("Invalid residual values")
        return Tile(residual, minute, source)

    def cached_tile(self) -> Tile | None:
        try:
            with self.cache_path.open("rb") as cache:
                metadata = json.loads(cache.readline(HEADER_LIMIT))
                if metadata["version"] == CACHE_VERSION and metadata["identity"] == self._cache_key:
                    return self._parse_tile(cache.read(TILE_BYTES + 1), int(metadata["minute"]), "cached")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError) as exc:
            LOG.warning("Could not read tile cache: %s", exc)
        return None

    def _update_cache(self, tile: Tile) -> None:
        metadata = {"version": CACHE_VERSION, "identity": self._cache_key, "minute": tile.minute}
        path = self.cache_path
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as cache:
                temporary = Path(cache.name)
                cache.write(json.dumps(metadata, ensure_ascii=True).encode("ascii") + b"\n")
                cache.write(tile.residual.astype("<f4", copy=False).tobytes())
            temporary.replace(path)
        except OSError as exc:
            LOG.warning("Could not update tile cache: %s", exc)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as exc:
                    LOG.warning("Could not remove temporary tile cache: %s", exc)

    def _post_registry(self, route: str, fields: dict) -> None:
        request = Request(f"{self.server}/api/registry/{route}", json.dumps(fields).encode(),
                          {"Content-Type": "application/json"}, method="POST")
        if self.registry_token:
            request.add_unredirected_header("Authorization", f"Bearer {self.registry_token}")
        if self.tile_token:
            request.add_unredirected_header("X-StegaLight-Seat-Token", self.tile_token)
        with urlopen(request, timeout=self.timeout):
            pass

    def _register(self) -> None:
        self._post_registry("register?preserve_display_name=true", self._identity)
        self.registered = True

    def send_heartbeat(self, *, strength: float, tile_scale: float, profile: str,
                       monitor_count: int, status: str) -> None:
        try:
            self._post_registry("heartbeat", {**self._identity, "os_user": self.os_user, "agent_version": AGENT_VERSION,
                                 "strength": strength, "tile_scale": tile_scale, "profile": profile,
                                 "monitor_count": monitor_count, "status": status})
        except (OSError, HTTPException, ValueError):
            pass  # Telemetry is best-effort and never gates rendering or tile recovery.

    def send_tamper(self, exit_code: int, utc_timestamp: datetime) -> None:
        try:
            self._post_registry("tamper-event", {
                "user_id": self.user_id, "machine_name": self.machine_name, "os_user": self.os_user,
                "event_type": "worker_terminated_restarted", "exit_code": exit_code,
                "utc_timestamp": utc_timestamp.astimezone(timezone.utc).isoformat(),
            })
        except (OSError, HTTPException, ValueError):
            LOG.debug("Tamper alert could not be sent")

    def _fetch(self) -> Tile:
        params = urlencode({"user_id": self.user_id, "machine_name": self.machine_name, "format": "f32"})
        request = f"{self.server}/api/tile?{params}"
        if self.tile_token:
            request = Request(request)
            request.add_unredirected_header("X-StegaLight-Seat-Token", self.tile_token)
        with urlopen(request, timeout=self.timeout) as response:
            minute = int(response.headers.get("X-Timestamp-Min", "-1"))
            return self._parse_tile(response.read(TILE_BYTES + 1), minute, "server")

    @cached_property
    def _local_pipeline(self):
        # This branch is only entered for the explicit --offline-local option.
        from steganet_ml.model import StegaNetPipeline

        return StegaNetPipeline.load_checkpoint(self.checkpoint, "cpu").eval()

    def _generate_local(self) -> Tile:
        import torch

        from core_crypto_ecc.payload import StegaPayload, machine_name_to_id, timestamp_min_from_datetime

        minute = timestamp_min_from_datetime()
        machine_id = machine_name_to_id(self.machine_name)
        with torch.inference_mode():
            residual = self._local_pipeline.encode_payload(StegaPayload(self.user_id, machine_id, minute))
            raw = residual[0].permute(1, 2, 0).numpy().astype("<f4", copy=False).tobytes()
        return self._parse_tile(raw, minute, "local")

    def get_tile(self) -> Tile | None:
        """Try the current server minute, preserving the last valid tile through outages."""
        try:
            tile = self._fetch()
        except (OSError, HTTPException, ValueError) as exc:
            self.registered = False
            if isinstance(exc, HTTPError):
                self.tile_error = f"Tile request rejected (HTTP {exc.code})"
            elif isinstance(exc, ValueError):
                self.tile_error = "Invalid tile from server"
            else:
                self.tile_error = "Tile server unreachable"
            LOG.debug("Tile server unavailable: %s", exc)
            if self.offline_local:
                try:
                    minute = int(time.time() // 60) % 65536
                    if self._last_tile is not None and self._last_tile.source == "local" and self._last_tile.minute == minute:
                        return self._last_tile
                    tile = self._generate_local()
                except (ImportError, OSError, RuntimeError, ValueError) as local_error:
                    LOG.warning("Could not generate local tile: %s", local_error)
                else:
                    self._update_cache(tile)
                    self._last_tile = tile
                    return tile
            last = self._last_tile
            if last is not None:
                return Tile(last.residual, last.minute, "cached")
            self._last_tile = self.cached_tile()
            return self._last_tile

        self.tile_error = None
        if not self.registered:
            try:
                self._register()
            except (OSError, HTTPException) as exc:
                LOG.warning("Could not register desktop identity: %s", exc)
        self._update_cache(tile)
        self._last_tile = tile
        return tile
