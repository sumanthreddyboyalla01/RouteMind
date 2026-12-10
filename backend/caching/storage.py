"""Thread-safe SQLite + bounded memory LRU persistence layer for RouteMind Phase 5 response caches."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

CACHE_SCHEMA_VERSION = "routemind_resp_cache_v5"


class SQLiteCacheStore:
    """Thread-safe SQLite cache store with TTL expiry, LRU eviction, max bytes, and memory LRU."""

    def __init__(
        self,
        db_path: Path,
        table_name: str = "response_cache",
        max_entries: int = 1024,
        max_storage_bytes: int = 16 * 1024 * 1024,
        memory_max_entries: int = 256,
        schema_version: str = CACHE_SCHEMA_VERSION,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.table_name = table_name
        self.max_entries = max(1, int(max_entries))
        self.max_storage_bytes = max(4096, int(max_storage_bytes))
        self.memory_max_entries = max(0, int(memory_max_entries))
        self.schema_version = schema_version

        self._lock = threading.RLock()
        self._mem_lru: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=DELETE;")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    cache_key TEXT PRIMARY KEY,
                    schema_version TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    last_accessed REAL NOT NULL
                )
                """
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_lru ON {self.table_name}(last_accessed)"
            )
            conn.execute(
                f"DELETE FROM {self.table_name} WHERE schema_version != ?",
                (self.schema_version,),
            )
            conn.commit()

    def purge_expired(self, now_ts: Optional[float] = None) -> int:
        now = time.time() if now_ts is None else float(now_ts)
        removed = 0
        with self._lock:
            stale_mem = [k for k, v in self._mem_lru.items() if float(v.get("expires_at", 0.0)) <= now]
            for k in stale_mem:
                self._mem_lru.pop(k, None)
                removed += 1
            with closing(self._connect()) as conn:
                cur = conn.execute(
                    f"DELETE FROM {self.table_name} WHERE expires_at <= ? OR schema_version != ?",
                    (now, self.schema_version),
                )
                removed = max(removed, int(cur.rowcount or 0))
                conn.commit()
        return removed

    def put_memory_only(self, key: str, payload: dict[str, Any], expires_at: float) -> None:
        if self.memory_max_entries <= 0:
            return
        entry = {**payload, "expires_at": float(expires_at), "schema_version": self.schema_version}
        with self._lock:
            self._mem_lru[key] = entry
            self._mem_lru.move_to_end(key)
            while len(self._mem_lru) > self.memory_max_entries:
                self._mem_lru.popitem(last=False)

    def put_persistent(
        self,
        key: str,
        namespace: str,
        model_id: str,
        payload: dict[str, Any],
        ttl_seconds: float,
    ) -> None:
        now = time.time()
        expires_at = now + max(1.0, float(ttl_seconds))
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        b_size = len(encoded.encode("utf-8"))

        with self._lock:
            self.put_memory_only(key, payload, expires_at)
            with closing(self._connect()) as conn:
                conn.execute(
                    f"""
                    INSERT OR REPLACE INTO {self.table_name}
                    (cache_key, schema_version, namespace, model_id, payload_json, byte_size, created_at, expires_at, last_accessed)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        self.schema_version,
                        namespace,
                        model_id,
                        encoded,
                        b_size,
                        now,
                        expires_at,
                        now,
                    ),
                )
                conn.execute(f"DELETE FROM {self.table_name} WHERE expires_at <= ?", (now,))
                row_count = conn.execute(f"SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM {self.table_name}").fetchone()
                cnt, total_b = int(row_count[0]), int(row_count[1])
                if cnt > self.max_entries or total_b > self.max_storage_bytes:
                    rows = conn.execute(
                        f"SELECT cache_key, byte_size FROM {self.table_name} ORDER BY last_accessed ASC"
                    ).fetchall()
                    for k_old, old_b in rows:
                        if cnt <= self.max_entries and total_b <= self.max_storage_bytes:
                            break
                        conn.execute(f"DELETE FROM {self.table_name} WHERE cache_key = ?", (k_old,))
                        self._mem_lru.pop(k_old, None)
                        cnt -= 1
                        total_b -= int(old_b)
                conn.commit()

    def get(
        self,
        key: str,
        now_ts: Optional[float] = None,
        allow_persistent_reads: bool = True,
    ) -> Optional[tuple[dict[str, Any], str]]:
        """Return (payload, tier) where tier is 'memory' or 'sqlite', or None if miss/expired."""
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            mem = self._mem_lru.get(key)
            if mem is not None:
                if float(mem.get("expires_at", 0.0)) <= now:
                    self._mem_lru.pop(key, None)
                else:
                    self._mem_lru.move_to_end(key)
                    return mem, "memory"

            if not allow_persistent_reads:
                return None

            with closing(self._connect()) as conn:
                row = conn.execute(
                    f"SELECT payload_json, expires_at, schema_version FROM {self.table_name} WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    return None
                payload_json, exp_at, s_ver = row
                if s_ver != self.schema_version or float(exp_at) <= now:
                    conn.execute(f"DELETE FROM {self.table_name} WHERE cache_key = ?", (key,))
                    conn.commit()
                    return None
                conn.execute(
                    f"UPDATE {self.table_name} SET last_accessed = ? WHERE cache_key = ?",
                    (now, key),
                )
                conn.commit()
                payload = json.loads(payload_json)
                payload["expires_at"] = float(exp_at)
                self.put_memory_only(key, payload, float(exp_at))
                return payload, "sqlite"

    def list_valid_persistent(
        self,
        namespace: Optional[str] = None,
        now_ts: Optional[float] = None,
        allow_persistent_reads: bool = True,
    ) -> list[dict[str, Any]]:
        if not allow_persistent_reads:
            return []
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            self.purge_expired(now_ts=now)
            with closing(self._connect()) as conn:
                if namespace is not None:
                    rows = conn.execute(
                        f"SELECT cache_key, payload_json, expires_at FROM {self.table_name} WHERE namespace = ? AND schema_version = ?",
                        (namespace, self.schema_version),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT cache_key, payload_json, expires_at FROM {self.table_name} WHERE schema_version = ?",
                        (self.schema_version,),
                    ).fetchall()
                out = []
                for k, p_json, exp in rows:
                    obj = json.loads(p_json)
                    obj["cache_key"] = k
                    obj["expires_at"] = float(exp)
                    out.append(obj)
                return out

    def invalidate(
        self,
        model_id: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> int:
        with self._lock:
            to_drop = [
                k
                for k, v in self._mem_lru.items()
                if (model_id is None or v.get("model_id") == model_id)
                and (namespace is None or v.get("namespace") == namespace)
            ]
            for k in to_drop:
                self._mem_lru.pop(k, None)

            with closing(self._connect()) as conn:
                clauses = []
                params: list[Any] = []
                if model_id is not None:
                    clauses.append("model_id = ?")
                    params.append(model_id)
                if namespace is not None:
                    clauses.append("namespace = ?")
                    params.append(namespace)
                if not clauses:
                    cur = conn.execute(f"DELETE FROM {self.table_name}")
                else:
                    cur = conn.execute(
                        f"DELETE FROM {self.table_name} WHERE " + " AND ".join(clauses),
                        tuple(params),
                    )
                conn.commit()
                return max(len(to_drop), int(cur.rowcount or 0))

    def clear(self) -> int:
        return self.invalidate()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    f"SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM {self.table_name}"
                ).fetchone()
                cnt, bytes_used = int(row[0]), int(row[1])
            file_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
            return {
                "schema_version": self.schema_version,
                "memory_entries": len(self._mem_lru),
                "memory_max_entries": self.memory_max_entries,
                "sqlite_entries": cnt,
                "sqlite_max_entries": self.max_entries,
                "payload_bytes": bytes_used,
                "max_storage_bytes": self.max_storage_bytes,
                "sqlite_file_bytes": file_bytes,
            }
