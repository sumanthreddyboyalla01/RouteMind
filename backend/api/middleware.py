"""Local-first security middleware: body size caps, origin checks, rate limits, and safe headers."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

MAX_REQUEST_BODY_BYTES = 131_072  # 128 KB

ALLOWED_LOCAL_ORIGINS: frozenset[str] = frozenset(
    {
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "http://testserver",
    }
)

ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "127.0.0.1:8000",
        "localhost:8000",
        "127.0.0.1",
        "localhost",
        "testserver",
    }
)


class LocalSecurityMiddleware(BaseHTTPMiddleware):
    """Enforces localhost host/origin checks, payload limits, rate limiting, and security headers."""

    def __init__(self, app: object, max_heavy_per_minute: int = 90) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.max_heavy_per_minute = max(10, int(max_heavy_per_minute))
        self._rate_lock = threading.Lock()
        self._recent_hits: deque[float] = deque()

    def _check_rate_limit(self) -> bool:
        now = time.monotonic()
        with self._rate_lock:
            while self._recent_hits and (now - self._recent_hits[0]) > 60.0:
                self._recent_hits.popleft()
            if len(self._recent_hits) >= self.max_heavy_per_minute:
                return False
            self._recent_hits.append(now)
            return True

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # 1. Host header check (prevents DNS rebinding against 127.0.0.1 server)
        host = (request.headers.get("host") or "").lower().strip()
        if host and host not in ALLOWED_HOSTS and not host.startswith("127.0.0.1:") and not host.startswith("localhost:"):
            return JSONResponse({"detail": "Disallowed Host header for local-only service."}, status_code=403)

        # 2. Origin check on state-changing & compute-triggering HTTP methods
        origin = request.headers.get("origin")
        if request.method in ("POST", "PATCH", "PUT", "DELETE") and origin:
            if origin.rstrip("/") not in ALLOWED_LOCAL_ORIGINS:
                return JSONResponse(
                    {"detail": f"Disallowed Origin '{origin}' for local RouteMind API."},
                    status_code=403,
                )

        # 3. Payload size check via Content-Length + actual body size
        cl = request.headers.get("content-length")
        if cl:
            try:
                if int(cl) > MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        {"detail": f"Request payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit."},
                        status_code=413,
                    )
            except ValueError:
                return JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)

        if request.method in ("POST", "PATCH", "PUT"):
            body = await request.body()
            if len(body) > MAX_REQUEST_BODY_BYTES:
                return JSONResponse(
                    {"detail": f"Request payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit."},
                    status_code=413,
                )

        # 4. Local rate limit on heavy compute routes
        if request.url.path.startswith("/api/v1/inference/") or request.url.path.startswith("/api/v1/cache/clear"):
            if not self._check_rate_limit():
                return JSONResponse(
                    {"detail": "Local rate limit exceeded; retry shortly."},
                    status_code=429,
                )

        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else resp.headers.get("Cache-Control", "")
        return resp
