"""Persistent lookup for registered user and machine pairs."""

from contextlib import closing
from pathlib import Path
import sqlite3

from core_crypto_ecc.payload import machine_name_to_id


class IdentityCollision(ValueError):
    """Two hostnames encode to the same machine ID for one user."""


class DesktopRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path

    def register(self, user_id: int, display_name: str, machine_name: str) -> int:
        machine_id = machine_name_to_id(machine_name)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS desktop_identity (
                    user_id INTEGER NOT NULL,
                    machine_id INTEGER NOT NULL,
                    display_name TEXT NOT NULL,
                    machine_name TEXT NOT NULL,
                    PRIMARY KEY (user_id, machine_id)
                )
            """)
            cursor = connection.execute("""
                INSERT INTO desktop_identity VALUES (?, ?, ?, ?)
                ON CONFLICT (user_id, machine_id) DO UPDATE SET display_name = excluded.display_name
                WHERE desktop_identity.machine_name = excluded.machine_name
            """, (user_id, machine_id, display_name, machine_name))
            if cursor.rowcount == 0:
                raise IdentityCollision("Another hostname already encodes to this user's machine ID")
        return machine_id

    def label(self, verdict: dict) -> dict:
        payload = verdict.get("payload")
        if payload is None or not self.path.is_file():
            return verdict
        with closing(sqlite3.connect(self.path)) as connection:
            # Registration creates the schema on first use. A concurrent first write
            # may have opened the file without creating the table yet.
            if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'desktop_identity'").fetchone() is None:
                return verdict
            row = connection.execute("""
                SELECT display_name, machine_name FROM desktop_identity WHERE user_id = ? AND machine_id = ?
            """, (payload["user_id"], payload["machine_id"])).fetchone()
        if row is not None:
            payload.pop("preset", None)
            payload["user_name"], payload["machine_name"] = row
        return verdict
