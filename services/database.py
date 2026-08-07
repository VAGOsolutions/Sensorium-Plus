import os

import aiosqlite

# Overridable so the container can point it at a mounted volume; defaults to
# the repo root for host runs.
DB_PATH = os.getenv("SENSORIUM_DB_PATH", "sensorium.db")

async def init_db():
    """Initialize SQLite database and create tables if they don't exist."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id  TEXT PRIMARY KEY,
                audience    TEXT NOT NULL DEFAULT 'adults',
                created_at  REAL NOT NULL,
                last_active REAL NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                created_at  REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
        """)
        await db.commit()