"""Bounded LRU + persistent content-hash cache for local semantic embeddings."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np


def compute_embedding_cache_key(
    text: str,
    model_id: str,
    model_version: str,
    schema_version: str = "",
) -> str:
    """Compute a deterministic SHA-256 key scoped by embedding model, version, and schema."""
    payload = f"{model_id}\x00{model_version}\x00{schema_version}\x00{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class PersistentEmbeddingCache:
    """Thread-safe 2-tier bounded in-memory LRU + local SQLite float32 embedding cache."""

    def __init__(
        self,
        cache_path: Path,
        memory_max_entries: int = 512,
        schema_version: str = "routemind_features_v1.0.0",
    ) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory_max_entries = max(0, int(memory_max_entries))
        self.schema_version = schema_version

        self._mem_lock = threading.Lock()
        self._mem_lru: OrderedDict[str, tuple[str, str, np.ndarray]] = OrderedDict()
        self._stats = {
            "memory_hits": 0,
            "sqlite_hits": 0,
            "misses": 0,
            "evictions": 0,
            "last_lookup_ms": 0.0,
        }
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.cache_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _mem_put(self, key: str, model_id: str, model_version: str, vec: np.ndarray) -> None:
        if self.memory_max_entries <= 0:
            return
        with self._mem_lock:
            if key in self._mem_lru:
                self._mem_lru.move_to_end(key)
            self._mem_lru[key] = (model_id, model_version, vec.copy())
            while len(self._mem_lru) > self.memory_max_entries:
                self._mem_lru.popitem(last=False)
                self._stats["evictions"] += 1

    def get_many_with_stats(
        self,
        keys: Sequence[str],
        expected_dim: Optional[int] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Look up memory LRU then SQLite store and return (found_map, lookup_stats)."""
        t0 = time.perf_counter()
        if not keys:
            return {}, {"memory_hits": 0, "sqlite_hits": 0, "misses": 0, "lookup_ms": 0.0}

        unique_keys = list(dict.fromkeys(keys))
        found: dict[str, np.ndarray] = {}
        mem_hits = 0
        sqlite_hits = 0
        remaining: list[str] = []

        if self.memory_max_entries > 0:
            with self._mem_lock:
                for k in unique_keys:
                    entry = self._mem_lru.get(k)
                    if entry is not None:
                        _, _, arr = entry
                        if expected_dim is None or arr.shape[0] == int(expected_dim):
                            self._mem_lru.move_to_end(k)
                            found[k] = arr.copy()
                            mem_hits += 1
                            continue
                    remaining.append(k)
        else:
            remaining = unique_keys

        if remaining:
            chunk_size = 500
            sqlite_found: list[tuple[str, str, str, np.ndarray]] = []
            with self._connect() as conn:
                for idx in range(0, len(remaining), chunk_size):
                    chunk = remaining[idx : idx + chunk_size]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT cache_key, model_id, model_version, dim, vector FROM embeddings WHERE cache_key IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    for key, mid, mver, dim, blob in rows:
                        if expected_dim is not None and int(dim) != int(expected_dim):
                            continue
                        arr = np.frombuffer(blob, dtype=np.float32).copy()
                        if arr.shape[0] == int(dim):
                            found[key] = arr
                            sqlite_hits += 1
                            sqlite_found.append((key, str(mid), str(mver), arr))
            for key, mid, mver, arr in sqlite_found:
                self._mem_put(key, mid, mver, arr)

        misses = len(unique_keys) - len(found)
        lookup_ms = (time.perf_counter() - t0) * 1000.0
        with self._mem_lock:
            self._stats["memory_hits"] += mem_hits
            self._stats["sqlite_hits"] += sqlite_hits
            self._stats["misses"] += misses
            self._stats["last_lookup_ms"] = lookup_ms

        return found, {
            "memory_hits": mem_hits,
            "sqlite_hits": sqlite_hits,
            "misses": misses,
            "lookup_ms": lookup_ms,
        }

    def get_many(
        self,
        keys: Sequence[str],
        expected_dim: Optional[int] = None,
    ) -> dict[str, np.ndarray]:
        found, _ = self.get_many_with_stats(keys, expected_dim=expected_dim)
        return found

    def put_many(
        self,
        entries: Sequence[tuple[str, str, str, np.ndarray]],
    ) -> None:
        """Persist entries atomically into SQLite and promote into bounded memory LRU."""
        if not entries:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        rows = []
        for cache_key, model_id, model_version, vec in entries:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            self._mem_put(cache_key, model_id, model_version, arr)
            rows.append(
                (
                    cache_key,
                    model_id,
                    model_version,
                    int(arr.shape[0]),
                    arr.tobytes(),
                    now_iso,
                )
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                    (cache_key, model_id, model_version, dim, vector, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def invalidate(
        self,
        model_id: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> int:
        """Invalidate memory LRU and matching SQLite entries when embedding/preprocessing changes."""
        with self._mem_lock:
            if model_id is None and model_version is None:
                self._mem_lru.clear()
            else:
                to_del = [
                    k
                    for k, (mid, mver, _) in self._mem_lru.items()
                    if (model_id is None or mid == model_id)
                    and (model_version is None or mver == model_version)
                ]
                for k in to_del:
                    del self._mem_lru[k]

        with self._connect() as conn:
            if model_id is None and model_version is None:
                cur = conn.execute("DELETE FROM embeddings")
            elif model_id is not None and model_version is not None:
                cur = conn.execute(
                    "DELETE FROM embeddings WHERE model_id = ? AND model_version = ?",
                    (model_id, model_version),
                )
            elif model_id is not None:
                cur = conn.execute("DELETE FROM embeddings WHERE model_id = ?", (model_id,))
            else:
                cur = conn.execute("DELETE FROM embeddings WHERE model_version = ?", (model_version,))
            deleted = int(cur.rowcount or 0)
            conn.commit()
        return deleted

    def stats(self) -> dict[str, Any]:
        with self._mem_lock:
            mem_size = len(self._mem_lru)
            snap = dict(self._stats)
        tot = snap["memory_hits"] + snap["sqlite_hits"] + snap["misses"]
        snap["memory_entries"] = mem_size
        snap["memory_max_entries"] = self.memory_max_entries
        snap["sqlite_entries"] = self.count()
        snap["schema_version"] = self.schema_version
        snap["hit_rate"] = (
            (snap["memory_hits"] + snap["sqlite_hits"]) / tot if tot > 0 else None
        )
        return snap

    def count(self, model_id: Optional[str] = None) -> int:
        with self._connect() as conn:
            if model_id is None:
                row = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM embeddings WHERE model_id = ?",
                    (model_id,),
                ).fetchone()
        return int(row[0]) if row else 0
