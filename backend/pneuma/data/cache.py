"""
A small, dependency-free disk + memory cache for upstream API responses.

Open-Meteo, Overpass and OSRM are all free and unauthenticated, which means the
polite thing to do - and the thing that keeps the demo responsive - is to avoid
hammering them. Air-quality analyses re-request the same grid cell constantly,
so a keyed cache with per-namespace TTLs removes almost all of the traffic.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

__all__ = ["Cache", "get_cache"]


class Cache:
    """Thread-safe SQLite-backed JSON cache with TTL."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._memory: dict[str, tuple[float, Any]] = {}
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key       TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    expires   REAL NOT NULL,
                    payload   TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ns ON cache(namespace)")

    @staticmethod
    def make_key(namespace: str, **parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        digest = hashlib.sha256(blob.encode()).hexdigest()[:32]
        return f"{namespace}:{digest}"

    def get(self, key: str) -> Any | None:
        now = time.time()
        hit = self._memory.get(key)
        if hit and hit[0] > now:
            return hit[1]

        with self._lock, sqlite3.connect(self.path) as conn:
            row = conn.execute(
                "SELECT expires, payload FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        expires, payload = row
        if expires <= now:
            return None
        value = json.loads(payload)
        self._memory[key] = (expires, value)
        return value

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        expires = time.time() + ttl_seconds
        namespace = key.split(":", 1)[0]
        self._memory[key] = (expires, value)
        with self._lock, sqlite3.connect(self.path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache(key, namespace, expires, payload)"
                " VALUES (?, ?, ?, ?)",
                (key, namespace, expires, json.dumps(value)),
            )

    def purge_expired(self) -> int:
        with self._lock, sqlite3.connect(self.path) as conn:
            cur = conn.execute("DELETE FROM cache WHERE expires <= ?", (time.time(),))
            return cur.rowcount


_CACHE: Cache | None = None


def get_cache() -> Cache:
    global _CACHE
    if _CACHE is None:
        from ..config import settings

        _CACHE = Cache(settings.cache_path)
    return _CACHE
