"""TTL caching layer for 10x disruption-spike absorption (Redis + in-memory fallback).

During an airport closure or mass flight cancellation, hundreds of passengers ask about
the same disruption event and policy docs within minutes. Caching shared lookups cuts
upstream DB/API load and p95 latency dramatically.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, Optional, Protocol


class TTLCache(Protocol):
    def get(self, key: str) -> Optional[Any]: ...
    def set(self, key: str, value: Any, ttl_s: float = 120.0) -> None: ...
    def stats(self) -> Dict[str, Any]: ...


class InMemoryTTLCache:
    """Thread-safe in-memory TTL cache with hit/miss telemetry."""

    def __init__(self, clock_fn: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._store: Dict[str, tuple[float, Any]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, key: str, value: Any, ttl_s: float = 120.0) -> None:
        expires_at = self._clock() + max(0.0, ttl_s)
        with self._lock:
            self._store[key] = (expires_at, value)

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "backend": "in_memory",
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "entries": len(self._store),
        }


class RedisTTLCache:
    """Redis-backed JSON TTL cache (requires `redis` package + running Redis server)."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", prefix: str = "snapptrip:") -> None:
        import redis  # lazy production dependency

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._prefix = prefix
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        raw = self._client.get(f"{self._prefix}{key}")
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(raw)

    def set(self, key: str, value: Any, ttl_s: float = 120.0) -> None:
        self._client.setex(f"{self._prefix}{key}", max(1, int(ttl_s)), json.dumps(value, ensure_ascii=False))

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "backend": "redis",
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }
