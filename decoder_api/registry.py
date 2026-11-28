"""Persistent lookup for registered user and machine pairs."""

from contextlib import closing
from pathlib import Path
import sqlite3

from core_crypto_ecc.payload import machine_name_to_id


class IdentityCollision(ValueError):
    """Two hostnames encode to the same machine ID for one user."""


def open_sqlite(path: Path, *, timeout: float = 15.0, write: bool = False) -> sqlite3.Connection:
    """Open SQLite with a unified busy timeout and WAL concurrency mode."""
    connection = sqlite3.connect(path, timeout=timeout)
    connection.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
    if write:
        mode = connection.execute("PRAGMA journal_mode").fetchone()
        if not mode or str(mode[0]).lower() != "wal":
            connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
    return connection


def ensure_directory(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS desktop_identity (
            user_id INTEGER NOT NULL,
            machine_id INTEGER NOT NULL,
            display_name TEXT NOT NULL,
            machine_name TEXT NOT NULL,
            PRIMARY KEY (user_id, machine_id)
        )
    """)


def write_identity(connection: sqlite3.Connection, user_id: int, display_name: str,
                   machine_name: str, *, replace_display_name: bool) -> int:
    machine_id = machine_name_to_id(machine_name)
    cursor = connection.execute("""
        INSERT INTO desktop_identity VALUES (?, ?, ?, ?)
        ON CONFLICT (user_id, machine_id) DO UPDATE SET display_name =
            CASE WHEN ? THEN excluded.display_name ELSE desktop_identity.display_name END
        WHERE desktop_identity.machine_name = excluded.machine_name
    """, (user_id, machine_id, display_name, machine_name, replace_display_name))
    if cursor.rowcount == 0:
        raise IdentityCollision("Another hostname already encodes to this user's machine ID")
    return machine_id


class DesktopRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path

    def register(self, user_id: int, display_name: str, machine_name: str, *, replace_display_name: bool = True,
                 tenant: bool = False) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(open_sqlite(self.path, write=True)) as connection, connection:
            ensure_directory(connection)
            if tenant:
                connection.execute("BEGIN IMMEDIATE")
                fragment = machine_name_to_id(machine_name) & 0xFFF
                conflict = connection.execute("""
                    SELECT 1 FROM desktop_identity WHERE user_id = ? AND (machine_id & 4095) = ?
                    AND machine_name != ? LIMIT 1
                """, (user_id, fragment, machine_name)).fetchone()
                if conflict:
                    raise IdentityCollision("Two hostnames for this user share a 12-bit tenant machine ID")
            return write_identity(connection, user_id, display_name, machine_name,
                                  replace_display_name=replace_display_name)

    def label(self, verdict: dict) -> dict:
        payload = verdict.get("payload")
        if payload is None or not self.path.is_file():
            return verdict
        with closing(open_sqlite(self.path)) as connection:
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

    def tenant_identity(self, user_id: int, machine_fragment: int) -> tuple[int, str, str] | None:
        """Resolve a truncated machine ID only when the registered identity is unambiguous."""
        if not self.path.is_file():
            return None
        with closing(open_sqlite(self.path)) as connection:
            if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'desktop_identity'").fetchone() is None:
                return None
            rows = connection.execute("""
                SELECT machine_id, display_name, machine_name FROM desktop_identity
                WHERE user_id = ? AND (machine_id & 4095) = ? LIMIT 2
            """, (user_id, machine_fragment)).fetchall()
        return rows[0] if len(rows) == 1 else None
