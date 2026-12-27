# memory/long_term_memory.py
# ============================================================
# LONG-TERM MEMORY — Persists past Q&A pairs in SQLite.
#
# HOW IT WORKS:
# - Every time you ask a question and get an answer,
#   it's saved to a SQLite database.
# - Future queries are matched against past Q&A pairs
#   using simple text similarity.
# - This gives the assistant "memory" across sessions.
#
# WHY SQLITE:
# - Built into Python (no extra install)
# - Persistent across restarts
# - Per-user tables for privacy isolation
#
# WHAT'S STORED:
# - timestamp, username, query, response, tags
# ============================================================

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sqlite3
import json
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from pathlib import Path
from config import MEMORY_DB_PATH


class MemoryStore:
    """SQLite-based long-term memory for the life assistant."""

    def __init__(self):
        self.db_path = str(MEMORY_DB_PATH)
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    tags TEXT DEFAULT '[]',
                    session_id TEXT DEFAULT '',
                    pinned INTEGER DEFAULT 0
                )
            """)
            # Index for fast user-specific queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_username
                ON memories(username)
            """)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
            if "pinned" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, username TEXT NOT NULL, title TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                    username TEXT NOT NULL, timestamp TEXT NOT NULL,
                    query TEXT NOT NULL, response TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
                    title TEXT NOT NULL, due_date TEXT DEFAULT '', priority TEXT DEFAULT 'medium',
                    completed INTEGER DEFAULT 0, created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schedule_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
                    source TEXT NOT NULL, title TEXT NOT NULL, event_date TEXT NOT NULL,
                    event_time TEXT DEFAULT '', details TEXT DEFAULT ''
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    username TEXT PRIMARY KEY, save_to_memory INTEGER NOT NULL DEFAULT 1,
                    minimum_relevance REAL NOT NULL DEFAULT 0.35,
                    memory_retention_days INTEGER NOT NULL DEFAULT 0,
                    event_reminder_minutes INTEGER NOT NULL DEFAULT 15,
                    daily_briefing_time TEXT NOT NULL DEFAULT ''
                )
            """)
            preference_columns = {row[1] for row in conn.execute("PRAGMA table_info(user_preferences)")}
            if "event_reminder_minutes" not in preference_columns:
                conn.execute("ALTER TABLE user_preferences ADD COLUMN event_reminder_minutes INTEGER NOT NULL DEFAULT 15")
            if "daily_briefing_time" not in preference_columns:
                conn.execute("ALTER TABLE user_preferences ADD COLUMN daily_briefing_time TEXT NOT NULL DEFAULT ''")
            conn.commit()

    def save_interaction(self, username: str, query: str,
                        response: str, tags: List[str] = None,
                        session_id: str = "") -> int:
        """
        Save a Q&A pair to memory.

        Returns:
            ID of the saved memory
        """
        tags = tags or []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                INSERT INTO memories (username, timestamp, query, response, tags, session_id)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                username,
                datetime.now().isoformat(),
                query,
                response,
                json.dumps(tags),
                session_id
            ))
            conn.commit()
            memory_id = cursor.lastrowid
        self.prune_expired_memories(username)
        return memory_id

    def get_user_preferences(self, username: str) -> Dict:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM user_preferences WHERE username=?", (username,)).fetchone()
            if row:
                result = dict(row)
                result["save_to_memory"] = bool(result["save_to_memory"])
                return result
        return {"username": username, "save_to_memory": True,
                "minimum_relevance": float(os.getenv("LIFEASSISTANT_MIN_RELEVANCE", "0.35")),
                "memory_retention_days": 0, "event_reminder_minutes": 15,
                "daily_briefing_time": ""}

    def update_user_preferences(self, username: str, save_to_memory: bool,
                                minimum_relevance: float, memory_retention_days: int,
                                event_reminder_minutes: int = 15, daily_briefing_time: str = ""):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""INSERT INTO user_preferences(username,save_to_memory,minimum_relevance,memory_retention_days,event_reminder_minutes,daily_briefing_time)
                VALUES(?,?,?,?,?,?) ON CONFLICT(username) DO UPDATE SET
                save_to_memory=excluded.save_to_memory, minimum_relevance=excluded.minimum_relevance,
                memory_retention_days=excluded.memory_retention_days,
                event_reminder_minutes=excluded.event_reminder_minutes,daily_briefing_time=excluded.daily_briefing_time""",
                (username, int(save_to_memory), minimum_relevance, memory_retention_days,
                 event_reminder_minutes, daily_briefing_time))
        return self.get_user_preferences(username)

    def prune_expired_memories(self, username: str):
        preferences = self.get_user_preferences(username)
        days = int(preferences["memory_retention_days"])
        if days <= 0:
            return 0
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM memories WHERE username=? AND pinned=0 AND timestamp<?", (username, cutoff))
            return cur.rowcount

    def get_recent_memories(self, username: str, limit: int = 10) -> List[Dict]:
        """Get the N most recent interactions for a user."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT * FROM memories
                WHERE username = ?
                ORDER BY pinned DESC, timestamp DESC
                LIMIT ?
            """, (username, limit)).fetchall()

        return [dict(row) for row in rows]

    def get_relevant_memories(self, query: str, username: str,
                               top_k: int = 3) -> List[Dict]:
        """
        Find past memories relevant to the current query.
        Uses simple keyword matching (can be upgraded to embedding search).

        For a production system, you'd embed queries and do vector search here.
        For simplicity, we do keyword overlap scoring.
        """
        all_memories = self.get_recent_memories(username, limit=50)
        if not all_memories:
            return []

        query_words = set(query.lower().split())

        # Score each memory by keyword overlap
        scored = []
        for mem in all_memories:
            mem_words = set(mem["query"].lower().split())
            overlap = len(query_words & mem_words)
            if overlap > 0:
                scored.append((overlap, mem))

        # Sort by overlap score descending
        scored.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored[:top_k]]

    def get_memory_summary(self, username: str) -> Dict:
        """Get statistics about stored memories for a user."""
        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE username = ?",
                (username,)
            ).fetchone()[0]

            first = conn.execute(
                "SELECT MIN(timestamp) FROM memories WHERE username = ?",
                (username,)
            ).fetchone()[0]

            last = conn.execute(
                "SELECT MAX(timestamp) FROM memories WHERE username = ?",
                (username,)
            ).fetchone()[0]

        return {
            "total_interactions": count,
            "first_interaction": first,
            "last_interaction": last,
            "username": username
        }

    def clear_user_memory(self, username: str):
        """Delete all memories for a user."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM memories WHERE username = ?", (username,))
            conn.commit()
        print(f"🗑️  Cleared memory for user: {username}")


    def update_memory(self, username: str, memory_id: int, query: str, response: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("UPDATE memories SET query=?, response=? WHERE id=? AND username=?", (query, response, memory_id, username))
            return cur.rowcount > 0

    def delete_memory(self, username: str, memory_id: int) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM memories WHERE id=? AND username=?", (memory_id, username))
            return cur.rowcount > 0

    def set_memory_pinned(self, username: str, memory_id: int, pinned: bool) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("UPDATE memories SET pinned=? WHERE id=? AND username=?", (int(pinned), memory_id, username))
            return cur.rowcount > 0

    def save_conversation(self, username: str, conversation_id: str, title: str, query: str, response: str):
        now = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at", (conversation_id, username, title[:120] or "New conversation", now, now))
            conn.execute("INSERT INTO conversation_messages(conversation_id,username,timestamp,query,response) VALUES(?,?,?,?,?)", (conversation_id, username, now, query, response))

    def list_conversations(self, username: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT c.*, (SELECT COUNT(*) FROM conversation_messages m WHERE m.username=c.username AND m.conversation_id=c.id) AS message_count FROM conversations c WHERE username=? ORDER BY updated_at DESC", (username,)).fetchall()
            return [dict(r) for r in rows]

    def get_conversation(self, username: str, conversation_id: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM memories WHERE username=? AND session_id=? ORDER BY timestamp", (username,)).fetchall()
            return [dict(r) for r in rows]

    def delete_conversation(self, username: str, conversation_id: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM conversations WHERE username=? AND id=?", (username, conversation_id))
            conn.execute("DELETE FROM memories WHERE username=? AND session_id=?", (username, conversation_id))
            conn.execute("DELETE FROM conversation_messages WHERE username=? AND conversation_id=?", (username, conversation_id))

    def list_tasks(self, username: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute("SELECT * FROM tasks WHERE username=? ORDER BY completed, due_date, id DESC", (username,)).fetchall()]

    def add_task(self, username: str, title: str, due_date: str = "", priority: str = "medium"):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("INSERT INTO tasks(username,title,due_date,priority,created_at) VALUES(?,?,?,?,?)", (username, title, due_date, priority, datetime.now().isoformat()))
            return cur.lastrowid

    def update_task(self, username: str, task_id: int, completed: bool = None,
                    title: str = None, due_date: str = None, priority: str = None):
        fields, values = [], []
        for name, value in (("completed", None if completed is None else int(completed)),
                            ("title", title), ("due_date", due_date), ("priority", priority)):
            if value is not None:
                fields.append(f"{name}=?")
                values.append(value)
        if not fields:
            return False
        values.extend((username, task_id))
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE username=? AND id=?", values)
            return cur.rowcount > 0

    def delete_task(self, username: str, task_id: int):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM tasks WHERE username=? AND id=?", (username, task_id))
            return cur.rowcount > 0

    def replace_schedule_events(self, username: str, source: str, events: list):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM schedule_events WHERE username=? AND source=?", (username, source))
            conn.executemany(
                "INSERT INTO schedule_events(username,source,title,event_date,event_time,details) VALUES(?,?,?,?,?,?)",
                [(username, source, e["title"], e["date"], e.get("time", ""), e.get("details", "")) for e in events]
            )

    def list_schedule_events(self, username: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(
                "SELECT * FROM schedule_events WHERE username=? ORDER BY event_date,event_time,title", (username,)
            ).fetchall()]

    def delete_schedule_source(self, username: str, source: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM schedule_events WHERE username=? AND source=?", (username, source))

    def clear_schedule_events(self, username: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM schedule_events WHERE username=?", (username,))

    def export_user_data(self, username: str) -> Dict:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            memories = [dict(r) for r in conn.execute(
                "SELECT * FROM memories WHERE username=? ORDER BY timestamp", (username,)).fetchall()]
            conversations = [dict(r) for r in conn.execute(
                "SELECT * FROM conversations WHERE username=? ORDER BY updated_at", (username,)).fetchall()]
            for conversation in conversations:
                conversation["messages"] = [dict(r) for r in conn.execute(
                    "SELECT timestamp,query,response FROM conversation_messages WHERE username=? AND conversation_id=? ORDER BY timestamp",
                    (username, conversation["id"])).fetchall()]
            tasks = [dict(r) for r in conn.execute(
                "SELECT * FROM tasks WHERE username=? ORDER BY id", (username,)).fetchall()]
            events = [dict(r) for r in conn.execute(
                "SELECT source,title,event_date,event_time,details FROM schedule_events WHERE username=? ORDER BY event_date,event_time",
                (username,)).fetchall()]
        return {"username": username, "memories": memories, "conversations": conversations,
                "tasks": tasks, "schedule_events": events,
                "settings": self.get_user_preferences(username)}

    def restore_user_data(self, username: str, payload: Dict):
        id_map = {}
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM memories WHERE username=?", (username,))
            conn.execute("DELETE FROM conversations WHERE username=?", (username,))
            conn.execute("DELETE FROM conversation_messages WHERE username=?", (username,))
            conn.execute("DELETE FROM tasks WHERE username=?", (username,))
            conn.execute("DELETE FROM schedule_events WHERE username=?", (username,))
            conn.execute("DELETE FROM user_preferences WHERE username=?", (username,))
            for item in payload.get("conversations", []):
                if not isinstance(item, dict): continue
                old_id = str(item.get("id", ""))
                new_id = str(uuid.uuid4())
                if old_id: id_map[old_id] = new_id
                now = datetime.now().isoformat()
                conn.execute("INSERT INTO conversations(id,username,title,created_at,updated_at) VALUES(?,?,?,?,?)",
                    (new_id, username, str(item.get("title", "Imported conversation"))[:120],
                     str(item.get("created_at", now)), str(item.get("updated_at", now))))
                for message in item.get("messages", []):
                    if isinstance(message, dict):
                        conn.execute("INSERT INTO conversation_messages(conversation_id,username,timestamp,query,response) VALUES(?,?,?,?,?)",
                            (new_id, username, str(message.get("timestamp", now)),
                             str(message.get("query", "")), str(message.get("response", ""))))
            for item in payload.get("memories", []):
                if not isinstance(item, dict): continue
                session_id = id_map.get(str(item.get("session_id", "")), "")
                tags = item.get("tags", "[]")
                if not isinstance(tags, str): tags = json.dumps(tags)
                conn.execute("INSERT INTO memories(username,timestamp,query,response,tags,session_id,pinned) VALUES(?,?,?,?,?,?,?)",
                    (username, str(item.get("timestamp", datetime.now().isoformat())),
                     str(item.get("query", "")), str(item.get("response", "")), tags,
                     session_id, int(bool(item.get("pinned", False)))))
            for item in payload.get("tasks", []):
                if isinstance(item, dict) and str(item.get("title", "")).strip():
                    conn.execute("INSERT INTO tasks(username,title,due_date,priority,completed,created_at) VALUES(?,?,?,?,?,?)",
                        (username, str(item["title"])[:500], str(item.get("due_date", "")),
                         str(item.get("priority", "medium")), int(bool(item.get("completed", False))),
                         str(item.get("created_at", datetime.now().isoformat()))))
            for item in payload.get("schedule_events", []):
                if isinstance(item, dict) and item.get("source") and item.get("event_date") and item.get("title"):
                    conn.execute("INSERT INTO schedule_events(username,source,title,event_date,event_time,details) VALUES(?,?,?,?,?,?)",
                        (username, str(item["source"]), str(item["title"]), str(item["event_date"]),
                         str(item.get("event_time", "")), str(item.get("details", ""))))
            settings = payload.get("settings", {})
            if isinstance(settings, dict):
                conn.execute("INSERT INTO user_preferences(username,save_to_memory,minimum_relevance,memory_retention_days,event_reminder_minutes,daily_briefing_time) VALUES(?,?,?,?,?,?)",
                    (username, int(bool(settings.get("save_to_memory", True))),
                     min(1.0, max(0.0, float(settings.get("minimum_relevance", 0.35)))),
                     min(36500, max(0, int(settings.get("memory_retention_days", 0)))),
                     min(1440, max(0, int(settings.get("event_reminder_minutes", 15)))),
                     str(settings.get("daily_briefing_time", ""))))
