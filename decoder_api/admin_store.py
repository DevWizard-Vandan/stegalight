"""SQLite fleet inventory and append-only forensic evidence records."""

from __future__ import annotations

import base64
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import io
from pathlib import Path
import sqlite3
import threading

from PIL import Image, ImageOps

from core_crypto_ecc.payload import IST, timestamp_min_to_datetime
from .registry import ensure_directory, open_sqlite, write_identity

UTC = timezone.utc
ONLINE_WINDOW = timedelta(seconds=150)
INCIDENT_SUMMARY = (
    "case_id, created_utc, media_type, filename, file_sha256, file_size_bytes, user_id, display_name, "
    "machine_id, machine_name, encoded_time_ist, pilot_zscore, hamming_distance, source_channel, crypto_verified"
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS endpoint_heartbeats (
    endpoint_key TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    display_name TEXT NOT NULL,
    machine_id INTEGER NOT NULL,
    machine_name TEXT NOT NULL,
    os_user TEXT NOT NULL,
    agent_version TEXT NOT NULL,
    strength REAL NOT NULL,
    tile_scale REAL NOT NULL,
    profile TEXT NOT NULL,
    monitor_count INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active', 'paused')),
    first_seen_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL,
    ip_address TEXT,
    UNIQUE(user_id, machine_id)
);
CREATE TABLE IF NOT EXISTS forensic_incidents (
    case_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    media_type TEXT NOT NULL CHECK(media_type IN ('image', 'video')),
    filename TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    display_name TEXT NOT NULL,
    machine_id INTEGER NOT NULL,
    machine_name TEXT NOT NULL,
    encoded_time_ist TEXT NOT NULL,
    encoded_time_utc TEXT NOT NULL,
    pilot_zscore REAL,
    presence_probability REAL,
    in_band_ratio REAL,
    hamming_distance INTEGER,
    matched_scale REAL,
    crop_mode TEXT,
    processing_ms REAL,
    preview_b64 TEXT NOT NULL,
    heatmap_b64 TEXT NOT NULL,
    investigator_note TEXT,
    source_channel TEXT
);
CREATE INDEX IF NOT EXISTS incidents_created ON forensic_incidents(created_utc DESC, case_id DESC);
CREATE TRIGGER IF NOT EXISTS incident_no_update BEFORE UPDATE ON forensic_incidents
BEGIN SELECT RAISE(ABORT, 'Forensic cases are append-only'); END;
CREATE TRIGGER IF NOT EXISTS incident_no_delete BEFORE DELETE ON forensic_incidents
BEGIN SELECT RAISE(ABORT, 'Forensic cases are append-only'); END;
CREATE TRIGGER IF NOT EXISTS incident_no_replace BEFORE INSERT ON forensic_incidents
WHEN EXISTS (SELECT 1 FROM forensic_incidents WHERE case_id = NEW.case_id)
BEGIN SELECT RAISE(ABORT, 'Forensic cases are append-only'); END;
CREATE TABLE IF NOT EXISTS tamper_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    machine_name TEXT NOT NULL,
    os_user TEXT NOT NULL,
    event_type TEXT NOT NULL,
    exit_code INTEGER NOT NULL,
    utc_timestamp TEXT NOT NULL,
    received_utc TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS tamper_no_update BEFORE UPDATE ON tamper_events
BEGIN SELECT RAISE(ABORT, 'Tamper events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS tamper_no_delete BEFORE DELETE ON tamper_events
BEGIN SELECT RAISE(ABORT, 'Tamper events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS tamper_no_replace BEFORE INSERT ON tamper_events
WHEN EXISTS (SELECT 1 FROM tamper_events WHERE id = NEW.id)
BEGIN SELECT RAISE(ABORT, 'Tamper events are append-only'); END;
CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status_code INTEGER,
    success INTEGER NOT NULL,
    latency_ms REAL NOT NULL
);
"""


def _utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _thumbnail(content: bytes) -> str:
    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((640, 480), Image.Resampling.LANCZOS)
        with io.BytesIO() as framed:
            image.save(framed, format="JPEG", quality=78, optimize=True)
            return base64.b64encode(framed.getvalue()).decode("ascii")


class AdminStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._initialization = threading.Lock()
        self._initialized = False

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(open_sqlite(self.path, timeout=15.0, write=not self._initialized)) as connection, connection:
            connection.row_factory = sqlite3.Row
            with self._initialization:
                if not self._initialized:
                    ensure_directory(connection)
                    connection.executescript(SCHEMA)
                    connection.execute("BEGIN IMMEDIATE")
                    if "crypto_verified" not in {row[1] for row in connection.execute("PRAGMA table_info(forensic_incidents)")}:
                        connection.execute("ALTER TABLE forensic_incidents ADD COLUMN crypto_verified INTEGER NOT NULL DEFAULT 0")
                    connection.commit()
                    self._initialized = True
            yield connection

    def heartbeat(self, fields: dict, ip_address: str | None, *, now: datetime | None = None) -> dict:
        seen = _utc(now or datetime.now(UTC))
        user_id = fields["user_id"]
        with self._connect() as connection:
            machine_id = write_identity(connection, user_id, fields["display_name"], fields["machine_name"],
                                        replace_display_name=False)
            display_name = connection.execute("""
                SELECT display_name FROM desktop_identity WHERE user_id = ? AND machine_id = ?
            """, (user_id, machine_id)).fetchone()[0]
            connection.execute("""
                INSERT INTO endpoint_heartbeats VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (user_id, machine_id) DO UPDATE SET
                    display_name = excluded.display_name, os_user = excluded.os_user,
                    agent_version = excluded.agent_version, strength = excluded.strength,
                    tile_scale = excluded.tile_scale, profile = excluded.profile, monitor_count = excluded.monitor_count,
                    status = excluded.status, last_seen_utc = excluded.last_seen_utc, ip_address = excluded.ip_address
                WHERE excluded.last_seen_utc >= endpoint_heartbeats.last_seen_utc
            """, (f"{user_id}:{machine_id}", user_id, display_name, machine_id, fields["machine_name"],
                  fields["os_user"], fields["agent_version"], fields["strength"], fields["tile_scale"],
                  fields["profile"], fields["monitor_count"], fields["status"], seen, seen, ip_address))
            row = connection.execute("""
                SELECT * FROM endpoint_heartbeats WHERE user_id = ? AND machine_id = ?
            """, (user_id, machine_id)).fetchone()
        return dict(row)

    def fleet(self, *, now: datetime | None = None) -> dict:
        now = now or datetime.now(UTC)
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT COALESCE(h.endpoint_key, d.user_id || ':' || d.machine_id) AS endpoint_key,
                    d.user_id, d.display_name, d.machine_id, d.machine_name, h.os_user, h.agent_version,
                    h.strength, h.tile_scale, h.profile, h.monitor_count, COALESCE(h.status, 'paused') AS status,
                    h.first_seen_utc, h.last_seen_utc, h.ip_address
                FROM desktop_identity AS d LEFT JOIN endpoint_heartbeats AS h USING (user_id, machine_id)
                ORDER BY h.last_seen_utc DESC, d.user_id, d.machine_name
            """).fetchall()
        oldest = _utc(now - ONLINE_WINDOW)
        endpoints = [dict(row, online=bool(row["last_seen_utc"] and row["last_seen_utc"] >= oldest)) for row in rows]
        return {"endpoints": endpoints, "summary": {"total_endpoints": len(endpoints),
                "online_now": sum(row["online"] for row in endpoints),
                "active_protected": sum(row["online"] and row["status"] == "active" for row in endpoints)}}

    def record_incident(self, verdict: dict, content: bytes, *, media_type: str, filename: str | None,
                        investigator_note: str | None, source_channel: str | None, received: datetime) -> str:
        payload, metrics = verdict["payload"], verdict["metrics"]
        encoded = timestamp_min_to_datetime(payload["timestamp_min"], reference=received, tz=IST)
        preview = content if media_type == "image" else base64.b64decode(verdict["preview_b64"])
        thumbnail = _thumbnail(preview)
        filename = (filename or "capture").replace("\\", "/").rsplit("/", 1)[-1][:255] or "capture"
        digest = hashlib.sha256(content).hexdigest()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            prefix = f"SL-{received.astimezone(IST):%Y%m%d}-"
            sequence = connection.execute("""
                SELECT COALESCE(MAX(CAST(substr(case_id, 13) AS INT)), 0) + 1
                FROM forensic_incidents WHERE case_id >= ? AND case_id < ?
            """, (prefix, prefix + ":")).fetchone()[0]
            case_id = f"{prefix}{sequence:04d}"
            connection.execute("""
                INSERT INTO forensic_incidents VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, (case_id, _utc(received), media_type, filename, digest, len(content),
                  payload["user_id"], payload["user_name"], payload["machine_id"], payload["machine_name"],
                  encoded.isoformat(), _utc(encoded), metrics["pilot_zscore"], metrics["presence_probability"],
                  metrics["in_band_ratio"], metrics["hamming_distance"], metrics["matched_scale"], verdict["crop_mode"],
                  metrics["processing_ms"], thumbnail, verdict["residual_heatmap_b64"], investigator_note, source_channel,
                  bool(verdict.get("crypto_verified"))))
        return case_id

    def incidents(self, *, user_id: int | None, machine_name: str | None, limit: int, offset: int) -> dict:
        with self._connect() as connection:
            clause = """
                FROM forensic_incidents WHERE (? IS NULL OR user_id = ?)
                AND (? IS NULL OR instr(lower(machine_name), lower(?)) > 0)
            """
            params = (user_id, user_id, machine_name, machine_name)
            total = connection.execute("SELECT count(*) " + clause, params).fetchone()[0]
            rows = connection.execute(f"SELECT {INCIDENT_SUMMARY} " + clause + """
                ORDER BY created_utc DESC, case_id DESC LIMIT ? OFFSET ?
            """, (*params, limit, offset)).fetchall()
        return {"incidents": [dict(row, crypto_verified=bool(row["crypto_verified"])) for row in rows], "total": total}

    def incident(self, case_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM forensic_incidents WHERE case_id = ?", (case_id,)).fetchone()
        return dict(row, crypto_verified=bool(row["crypto_verified"])) if row is not None else None

    def record_tamper(self, *, user_id: int, machine_name: str, os_user: str, event_type: str, exit_code: int,
                      utc_timestamp: datetime) -> dict:
        row = {"user_id": user_id, "machine_name": machine_name, "os_user": os_user, "event_type": event_type,
               "exit_code": exit_code, "utc_timestamp": _utc(utc_timestamp), "received_utc": _utc(datetime.now(UTC))}
        with self._connect() as connection:
            cursor = connection.execute("""
                INSERT INTO tamper_events (user_id, machine_name, os_user, event_type, exit_code, utc_timestamp, received_utc)
                VALUES (:user_id, :machine_name, :os_user, :event_type, :exit_code, :utc_timestamp, :received_utc)
            """, row)
            return dict(row, id=cursor.lastrowid)

    def tamper_events(self, limit: int) -> list[dict]:
        with self._connect() as connection:
            return [dict(row) for row in connection.execute("SELECT * FROM tamper_events ORDER BY id DESC LIMIT ?", (limit,))]

    def record_webhook(self, event: str, status: int | None, latency_ms: float) -> None:
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO webhook_deliveries (timestamp_utc, event_type, status_code, success, latency_ms)
                VALUES (?, ?, ?, ?, ?)
            """, (_utc(datetime.now(UTC)), event, status, status is not None and 200 <= status < 300, latency_ms))
            connection.execute("""
                DELETE FROM webhook_deliveries
                WHERE id NOT IN (SELECT id FROM webhook_deliveries ORDER BY id DESC LIMIT 50)
            """)

    def webhook_deliveries(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM webhook_deliveries ORDER BY id DESC")
            return [dict(row, success=bool(row["success"])) for row in rows]
