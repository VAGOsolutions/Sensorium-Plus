import aiosqlite
import time
from services.database import DB_PATH


class SessionService:

    async def create_session(self, session_id: str, audience: str = "adults") -> str:
        """Create a new session. Safe to call multiple times (INSERT OR IGNORE)."""
        now = time.time()
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "INSERT OR IGNORE INTO sessions (session_id, audience, created_at, last_active) VALUES (?, ?, ?, ?)",
                (session_id, audience, now, now)
            )
            await db.commit()
        return session_id

    async def session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        async with aiosqlite.connect(DB_PATH) as db:
            async with db.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ) as cursor:
                return await cursor.fetchone() is not None

    async def get_history(self, session_id: str) -> list[dict]:
        """Return all messages for a session ordered by creation time."""
        async with aiosqlite.connect(DB_PATH) as db:
            async with db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,)
            ) as cursor:
                rows = await cursor.fetchall()
                return [{"role": row[0], "content": row[1]} for row in rows]

    async def append_messages(self, session_id: str, messages: list[dict]):
        """Append new messages to a session and update last_active."""
        now = time.time()
        async with aiosqlite.connect(DB_PATH) as db:
            await db.executemany(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, msg["role"], msg["content"], now) for msg in messages]
            )
            await db.execute(
                "UPDATE sessions SET last_active = ? WHERE session_id = ?",
                (now, session_id)
            )
            await db.commit()