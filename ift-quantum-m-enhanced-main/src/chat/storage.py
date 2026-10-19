from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatStore:
    def __init__(self, path: str | Path = "data/axiomzeta.sqlite3") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    memory_enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_user_updated
                    ON sessions(user_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_session_created
                    ON messages(session_id, created_at);
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    source_message_id TEXT NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS memory_user_created
                    ON memory_items(user_id, created_at DESC);
                """
            )

    def create_session(self, user_id: str, memory_enabled: bool = True) -> str:
        session_id = str(uuid.uuid4())
        now = _now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO sessions(id, user_id, title, memory_enabled, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, user_id, "New conversation", int(memory_enabled), now, now),
            )
        return session_id

    def session(self, user_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
            ).fetchone()
        return dict(row) if row else None

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM sessions WHERE user_id = ? ORDER BY updated_at DESC", (user_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_session(self, user_id: str, session_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
            )
        return cursor.rowcount > 0

    def set_memory_enabled(self, user_id: str, session_id: str, enabled: bool) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE sessions SET memory_enabled = ? WHERE id = ? AND user_id = ?",
                (int(enabled), session_id, user_id),
            )
        return cursor.rowcount > 0

    def append_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        save_memory: bool = False,
        confidence: float = 0.5,
    ) -> str:
        message_id = str(uuid.uuid4())
        now = _now()
        with self._connect() as connection:
            session = connection.execute(
                "SELECT title FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
            ).fetchone()
            if session is None:
                raise ValueError("Session not found")
            connection.execute(
                "INSERT INTO messages(id, session_id, user_id, role, content, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (message_id, session_id, user_id, role, content, now),
            )
            connection.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            if role == "user" and session["title"] == "New conversation":
                title = " ".join(content.split())[:80] or "New conversation"
                connection.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, session_id))
            if save_memory:
                connection.execute(
                    "INSERT INTO memory_items(id, source_message_id, session_id, user_id, content, source, confidence, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (str(uuid.uuid4()), message_id, session_id, user_id, content, role, confidence, now),
                )
        return message_id

    def messages(self, user_id: str, session_id: str, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE session_id = ? AND user_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, user_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def search_memory(self, user_id: str, query: str, limit: int = 100) -> list[dict[str, Any]]:
        terms = [term.lower() for term in query.split() if len(term) > 1]
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, session_id, content, source, confidence, created_at FROM memory_items "
                "WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        result = [dict(row) for row in rows]
        for item in result:
            text = item["content"].lower()
            item["match_score"] = sum(text.count(term) for term in terms) / max(len(terms), 1)
        return sorted(result, key=lambda item: (-item["match_score"], item["created_at"]))

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memory_items WHERE id = ? AND user_id = ?", (memory_id, user_id)
            )
        return cursor.rowcount > 0

    def update_memory(self, user_id: str, memory_id: str, content: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE memory_items SET content = ?, confidence = 0.5, created_at = ? "
                "WHERE id = ? AND user_id = ?",
                (content, _now(), memory_id, user_id),
            )
        return cursor.rowcount > 0