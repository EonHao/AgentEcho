from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from pathlib import Path


class Cache:
    """SQLite response cache, one connection per thread. WAL with synchronous=NORMAL: commits do not fsync, so many
    processes can share a cache on a slow disk; a crash can lose the last entries, never corrupt the file. The cache
    is an optimization: a write that stays locked is skipped with a warning instead of failing the session."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conn().execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, request TEXT, response TEXT)")

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)
            for attempt in range(120):  # switching a new file to WAL can fail at once while another process does it
                try:
                    self._local.conn.execute("PRAGMA journal_mode=WAL")
                    self._local.conn.execute("PRAGMA synchronous=NORMAL")
                    break
                except sqlite3.OperationalError:
                    if attempt == 119:
                        raise
                    time.sleep(0.5)
        return self._local.conn

    def get(self, key: str) -> dict | None:
        row = self._conn().execute("SELECT response FROM calls WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, request: dict, response: dict) -> None:
        row = (key, json.dumps(request, ensure_ascii=False), json.dumps(response, ensure_ascii=False))
        for _attempt in range(3):
            try:
                self._conn().execute("INSERT OR REPLACE INTO calls VALUES (?, ?, ?)", row)
                return
            except sqlite3.OperationalError as e:
                err = e
        print(f"[cache] {self.path.name}: not stored ({err})", file=sys.stderr, flush=True)
