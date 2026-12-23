import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4


class ConversationStore:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    repo TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    citations TEXT NOT NULL DEFAULT '[]',
                    confident INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_id_id
                    ON messages(conversation_id, id);
                """
            )

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _conversation(row):
        return dict(row) if row else None

    @staticmethod
    def _message(row):
        message = dict(row)
        message["citations"] = json.loads(message.pop("citations"))
        message["confident"] = (
            None if message["confident"] is None else bool(message["confident"])
        )
        return message

    def create(self, repo):
        conversation_id = str(uuid4())
        now = self._now()
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO conversations (id, repo, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (conversation_id, repo, now, now),
            )
        return self.get(conversation_id)

    def get(self, conversation_id):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, repo, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return self._conversation(row)

    def list(self, repo, limit=50):
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT c.id, c.repo, c.created_at, c.updated_at,
                    (SELECT content FROM messages m
                     WHERE m.conversation_id = c.id AND m.role = 'user'
                     ORDER BY m.id ASC LIMIT 1) AS title
                FROM conversations c
                WHERE c.repo = ?
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (repo, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def messages(self, conversation_id, limit=100):
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT id, role, content, citations, confident, created_at
                FROM messages WHERE conversation_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [self._message(row) for row in reversed(rows)]

    def add_message(self, conversation_id, role, content, citations=None, confident=None):
        now = self._now()
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, citations, confident, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id, role, content, json.dumps(citations or []),
                    None if confident is None else int(confident), now,
                ),
            )
            db.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            message_id = cursor.lastrowid
            row = db.execute(
                """
                SELECT id, role, content, citations, confident, created_at
                FROM messages WHERE id = ?
                """,
                (message_id,),
            ).fetchone()
        return self._message(row)
