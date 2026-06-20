"""Persistent profile, facts, and decision-log storage."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finagent.schemas import UserProfile


class FinancialMemory:
    """A minimal SQLite memory store with explicit, inspectable records."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    user_id TEXT PRIMARY KEY,
                    profile_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS decision_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_profile(self, profile: UserProfile) -> None:
        timestamp = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO profiles(user_id, profile_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    profile_json = excluded.profile_json,
                    updated_at = excluded.updated_at
                """,
                (profile.user_id, profile.model_dump_json(), timestamp),
            )
        self.log(profile.user_id, "profile_updated", profile.model_dump(mode="json"))

    def get_profile(self, user_id: str) -> UserProfile | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT profile_json FROM profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
        return UserProfile.model_validate_json(row["profile_json"]) if row else None

    def remember_fact(self, user_id: str, category: str, fact: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO facts(user_id, category, fact, created_at) VALUES (?, ?, ?, ?)",
                (user_id, category[:50], fact[:1000], datetime.now(UTC).isoformat()),
            )

    def get_context(self, user_id: str, fact_limit: int = 20) -> dict[str, Any]:
        profile = self.get_profile(user_id)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT category, fact, created_at FROM facts
                WHERE user_id = ? ORDER BY id DESC LIMIT ?
                """,
                (user_id, fact_limit),
            ).fetchall()
        return {
            "profile": profile.model_dump(mode="json") if profile else None,
            "remembered_facts": [dict(row) for row in rows],
        }

    def log(self, user_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO decision_log(user_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    user_id,
                    event_type,
                    json.dumps(payload, default=str),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def recent_log(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT event_type, payload_json, created_at FROM decision_log
                WHERE user_id = ? ORDER BY id DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "event_type": row["event_type"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

