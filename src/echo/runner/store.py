from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


class Store:
    """Append-only JSONL results. One writer per file. Finished keys are read from every file in the directory
    (`siblings=True`, the shards of one model), so a rerun with a different shard count still skips finished sessions,
    or from this file only. Each row is written whole at once; fsync runs at most every SYNC_EVERY seconds, since one
    fsync per session keeps the journal of a slow shared disk busy (a crash loses at most the last few sessions,
    which are rerun from the cache)."""
    SYNC_EVERY = 10.0

    def __init__(self, path: str | Path, siblings: bool = True):
        self.path, self.siblings = Path(path), siblings
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock, self._synced = threading.Lock(), 0.0

    def done(self) -> set[str]:
        keys = set()
        for f in (self.path.parent.glob("*.jsonl") if self.siblings else [self.path] if self.path.exists() else []):
            for line in f.open():
                try:
                    keys.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut by an interruption; the session is rerun
        return keys

    def append(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a") as f:
            f.write(line)
            f.flush()
            if time.monotonic() - self._synced >= self.SYNC_EVERY:
                os.fsync(f.fileno())
                self._synced = time.monotonic()
