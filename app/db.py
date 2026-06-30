
import sqlite3
import json
import time
from contextlib import contextmanager
from app.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS movie_cache (
    actor_name TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    cached_at REAL NOT NULL
);
"""

CACHE_TTL_SECONDS = 60 * 60 * 24  # 24 hours — movie ratings don't change fast


def init_db():
    with get_conn() as conn:
        conn.execute(SCHEMA)


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def get_cached_movies(actor_name: str):
    """Returns cached movie list, or None if missing/stale."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload, cached_at FROM movie_cache WHERE actor_name = ?",
            (actor_name,),
        ).fetchone()

    if not row:
        return None

    payload, cached_at = row
    if time.time() - cached_at > CACHE_TTL_SECONDS:
        return None  # stale -> caller should refetch from TMDb

    return json.loads(payload)


def set_cached_movies(actor_name: str, movies: list):
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO movie_cache (actor_name, payload, cached_at) VALUES (?, ?, ?)",
            (actor_name, json.dumps(movies), time.time()),
        )
