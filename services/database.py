"""SQLite storage layer for users, usage events, context, and assistant data."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from config import DATABASE_PATH


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def init_db() -> None:
    """Create the database folder, tables, and indexes."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(_connect()) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                first_name TEXT,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS usage_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                feature TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_usage_events_user_id
                ON usage_events(user_id);

            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_conversation_user_id
                ON conversation_messages(user_id, id);

            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                is_done INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_todos_user_done
                ON todos(user_id, is_done);

            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_notes_user_id
                ON notes(user_id, id);

            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                chat_id INTEGER NOT NULL,
                message TEXT NOT NULL,
                due_at TEXT NOT NULL,
                sent INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_reminders_due
                ON reminders(sent, due_at);
            """
        )
        connection.commit()


def save_user(user_id: int, username: str | None, first_name: str | None) -> None:
    """Insert a user or update their latest profile details."""
    now = _now()

    with closing(_connect()) as connection:
        connection.execute(
            """
            INSERT INTO users (user_id, username, first_name, created_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username = excluded.username,
                first_name = excluded.first_name,
                last_seen_at = excluded.last_seen_at
            """,
            (user_id, username, first_name, now, now),
        )
        connection.commit()


def log_usage(user_id: int, feature: str) -> None:
    """Record which feature a user used."""
    with closing(_connect()) as connection:
        connection.execute(
            """
            INSERT INTO usage_events (user_id, feature, created_at)
            VALUES (?, ?, ?)
            """,
            (user_id, feature, _now()),
        )
        connection.commit()


def add_conversation_turn(
    user_id: int,
    user_text: str,
    model_text: str,
    max_messages: int = 12,
) -> None:
    """Persist a user/model exchange and trim older context beyond max_messages."""
    now = _now()
    with closing(_connect()) as connection:
        connection.executemany(
            """
            INSERT INTO conversation_messages (user_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            [
                (user_id, "user", user_text, now),
                (user_id, "model", model_text, now),
            ],
        )
        connection.execute(
            """
            DELETE FROM conversation_messages
            WHERE user_id = ?
              AND id NOT IN (
                  SELECT id FROM conversation_messages
                  WHERE user_id = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            """,
            (user_id, user_id, max_messages),
        )
        connection.commit()


def get_conversation_history(
    user_id: int,
    limit: int = 12,
) -> list[tuple[str, str]]:
    """Return recent (role, content) pairs for a user in chronological order."""
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT role, content FROM (
                SELECT id, role, content
                FROM conversation_messages
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (user_id, limit),
        ).fetchall()
    return [(row["role"], row["content"]) for row in rows]


def clear_conversation_history(user_id: int) -> int:
    """Delete all stored conversation turns for a user."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            "DELETE FROM conversation_messages WHERE user_id = ?",
            (user_id,),
        )
        connection.commit()
        return cursor.rowcount


def add_todo(user_id: int, title: str) -> int:
    """Create a new to-do item for a user and return its ID."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            """
            INSERT INTO todos (user_id, title, is_done, created_at)
            VALUES (?, ?, 0, ?)
            """,
            (user_id, title, _now()),
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_todos(user_id: int) -> list[dict[str, Any]]:
    """List a user's to-do items with open tasks first."""
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, title, is_done, created_at
            FROM todos
            WHERE user_id = ?
            ORDER BY is_done ASC, id ASC
            """,
            (user_id,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "title": row["title"],
            "is_done": bool(row["is_done"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def toggle_todo(user_id: int, todo_id: int) -> bool | None:
    """Toggle completion status of a user's to-do item."""
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT is_done FROM todos WHERE id = ? AND user_id = ?",
            (todo_id, user_id),
        ).fetchone()
        if row is None:
            return None
        new_done = 0 if row["is_done"] else 1
        connection.execute(
            "UPDATE todos SET is_done = ? WHERE id = ? AND user_id = ?",
            (new_done, todo_id, user_id),
        )
        connection.commit()
        return bool(new_done)


def delete_todo(user_id: int, todo_id: int) -> bool:
    """Delete a user's to-do item by ID."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            "DELETE FROM todos WHERE id = ? AND user_id = ?",
            (todo_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def clear_completed_todos(user_id: int) -> int:
    """Remove all completed to-do items for a user."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            "DELETE FROM todos WHERE user_id = ? AND is_done = 1",
            (user_id,),
        )
        connection.commit()
        return cursor.rowcount


def add_note(user_id: int, content: str) -> int:
    """Save a quick note for a user and return its ID."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            """
            INSERT INTO notes (user_id, content, created_at)
            VALUES (?, ?, ?)
            """,
            (user_id, content, _now()),
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_notes(user_id: int, limit: int = 20) -> list[dict[str, Any]]:
    """Return the user's most recent notes."""
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, content, created_at
            FROM notes
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "content": row["content"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def delete_note(user_id: int, note_id: int) -> bool:
    """Delete a user's note by ID."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            "DELETE FROM notes WHERE id = ? AND user_id = ?",
            (note_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def add_reminder(
    user_id: int,
    chat_id: int,
    message: str,
    due_at: str,
) -> int:
    """Schedule a reminder for a user and return its ID."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            """
            INSERT INTO reminders (user_id, chat_id, message, due_at, sent, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (user_id, chat_id, message, due_at, _now()),
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_pending_reminders(user_id: int) -> list[dict[str, Any]]:
    """List unsent reminders for a user ordered by due time."""
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, chat_id, message, due_at, created_at
            FROM reminders
            WHERE user_id = ? AND sent = 0
            ORDER BY due_at ASC, id ASC
            """,
            (user_id,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "chat_id": row["chat_id"],
            "message": row["message"],
            "due_at": row["due_at"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_due_reminders(now_iso: str) -> list[dict[str, Any]]:
    """Fetch all unsent reminders whose due_at is at or before now_iso."""
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, user_id, chat_id, message, due_at
            FROM reminders
            WHERE sent = 0 AND due_at <= ?
            ORDER BY due_at ASC, id ASC
            """,
            (now_iso,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "user_id": row["user_id"],
            "chat_id": row["chat_id"],
            "message": row["message"],
            "due_at": row["due_at"],
        }
        for row in rows
    ]


def mark_reminder_sent(reminder_id: int) -> None:
    """Mark a reminder as delivered."""
    with closing(_connect()) as connection:
        connection.execute(
            "UPDATE reminders SET sent = 1 WHERE id = ?",
            (reminder_id,),
        )
        connection.commit()


def delete_reminder(user_id: int, reminder_id: int) -> bool:
    """Cancel a pending reminder belonging to a user."""
    with closing(_connect()) as connection:
        cursor = connection.execute(
            "DELETE FROM reminders WHERE id = ? AND user_id = ? AND sent = 0",
            (reminder_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def get_user_stats(user_id: int) -> dict[str, int]:
    """Return summary counts for a user's assistant workspace."""
    with closing(_connect()) as connection:
        open_todos = connection.execute(
            "SELECT COUNT(*) FROM todos WHERE user_id = ? AND is_done = 0",
            (user_id,),
        ).fetchone()[0]
        done_todos = connection.execute(
            "SELECT COUNT(*) FROM todos WHERE user_id = ? AND is_done = 1",
            (user_id,),
        ).fetchone()[0]
        pending_reminders = connection.execute(
            "SELECT COUNT(*) FROM reminders WHERE user_id = ? AND sent = 0",
            (user_id,),
        ).fetchone()[0]
        notes_count = connection.execute(
            "SELECT COUNT(*) FROM notes WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]
        context_messages = connection.execute(
            "SELECT COUNT(*) FROM conversation_messages WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]
        total_requests = connection.execute(
            "SELECT COUNT(*) FROM usage_events WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]

    return {
        "open_todos": open_todos,
        "done_todos": done_todos,
        "pending_reminders": pending_reminders,
        "notes": notes_count,
        "context_messages": context_messages,
        "total_requests": total_requests,
    }
