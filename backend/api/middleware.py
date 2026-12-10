"""Pure ASGI local-first security middleware: streaming size caps, Host/Origin validation, rate limiting, and security headers."""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any

from fastapi.responses import JSONResponse

MAX_REQUEST_BODY_BYTES = 131_072  # 128 KB

ALLOWED_LOCAL_ORIGINS: frozenset[str] = frozenset(
    {
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "http://[::1]:8000",
        "http://[::1]:5173",
    }
)

_LOOPBACK_HOST_RE = re.compile(r"^(?:127\.0\.0\.1|localhost|\[::1\])(?::(\d{1,5}))?$", re.I)


def _is_valid_local_host(host: str, is_testclient: bool) -> bool:
    if not host:
        return False
    if is_testclient and host == "testserver":
        return True
    m = _LOOPBACK_HOST_RE.match(host.strip())
    if not m:
        return False
    port_s = m.group(1)
    if port_s is not None:
        port = int(port_s)
        if port < 1 or port > 65535:
            return False
    return True


def is_allowed_local_origin(origin: str, host: str = "") -> bool:
    """Allow explicit dev/preview origins OR exact same-origin HTTP loopback Host:port."""
    norm = origin.rstrip("/").lower()
    if norm in ALLOWED_LOCAL_ORIGINS:
        return True
    if host and _is_valid_local_host(host, is_testclient=False):
        return norm == f"http://{host.strip().lower()}"
    return False


class _PayloadTooLargeError(BaseException):
    """Raised immediately while reading ASGI receive() chunks once byte cap is crossed."""


class LocalSecurityMiddleware:
    """Pure ASGI middleware blocking DNS rebinding, external Origins, streamed oversize payloads, and flooding."""

    def __init__(self, app: Any, max_heavy_per_minute: int = 90) -> None:
        self.app = app
        self.max_heavy_per_minute = max(10, int(max_heavy_per_minute))
        self._lock = threading.Lock()
        self._recent_hits: deque[float] = deque()

    def _check_rate_limit(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._recent_hits and (now - self._recent_hits[0]) > 60.0:
                self._recent_hits.popleft()
            if len(self._recent_hits) >= self.max_heavy_per_minute:
                return False
            self._recent_hits.append(now)
            return True

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers_list = scope.get("headers") or []
        headers: dict[str, str] = {}
        singular_sec_headers = ("host", "origin", "content-length", "x-routemind-token", "authorization")
        for k_b, v_b in headers_list:
            k = k_b.decode("latin-1").lower()
            v = v_b.decode("latin-1")
            if k in headers and k in singular_sec_headers:
                resp = JSONResponse({"detail": f"Duplicate ambiguous security header '{k}'."}, status_code=400)
                await resp(scope, receive, send)
                return
            if k not in headers:
                headers[k] = v

        client_info = scope.get("client")
        is_testclient = bool(client_info and len(client_info) >= 1 and client_info[0] == "testclient")

        # 1. Host header check prevents DNS-rebinding & TestClient hostname leakage into live server
        host = headers.get("host", "").strip().lower()
        if not _is_valid_local_host(host, is_testclient=is_testclient):
            resp = JSONResponse({"detail": "Disallowed Host header for local-only service."}, status_code=403)
            await resp(scope, receive, send)
            return

        # 2. Origin check on state-changing & compute-triggering HTTP methods
        method = str(scope.get("method", "GET")).upper()
        origin = headers.get("origin")
        if method in ("POST", "PATCH", "PUT", "DELETE") and origin is not None:
            if not is_allowed_local_origin(origin, host):
                resp = JSONResponse(
                    {"detail": f"Disallowed Origin '{origin}' for local RouteMind API."},
                    status_code=403,
                )
                await resp(scope, receive, send)
                return

        # 3. Declared Content-Length check
        cl = headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > MAX_REQUEST_BODY_BYTES:
                    resp = JSONResponse(
                        {"detail": f"Request payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit."},
                        status_code=413,
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                resp = JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
                await resp(scope, receive, send)
                return

        # 4. Local rate limit on heavy compute routes
        path = str(scope.get("path", ""))
        if path.startswith("/api/v1/inference/") or path.startswith("/api/v1/cache/clear"):
            if not self._check_rate_limit():
                resp = JSONResponse({"detail": "Local rate limit exceeded; retry shortly."}, status_code=429)
                await resp(scope, receive, send)
                return

        # 5. Streaming ASGI receive() wrapper enforces MAX_REQUEST_BODY_BYTES BEFORE buffering payload
        bytes_seen = 0
        exceeded = False

        async def capped_receive() -> dict[str, Any]:
            nonlocal bytes_seen, exceeded
            msg = await receive()
            if msg.get("type") == "http.request":
                body_chunk = msg.get("body") or b""
                bytes_seen += len(body_chunk)
                if bytes_seen > MAX_REQUEST_BODY_BYTES:
                    exceeded = True
                    raise _PayloadTooLargeError()
            return msg

        response_started = False

        async def header_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
                raw_hdrs = list(message.get("headers") or [])
                hdr_names = {k.decode("latin-1").lower() for k, _ in raw_hdrs}
                defaults = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                ]
                if path.startswith("/api/"):
                    defaults.append((b"cache-control", b"no-store"))
                for hk, hv in defaults:
                    if hk.decode("latin-1") not in hdr_names:
                        raw_hdrs.append((hk, hv))
                message = {**message, "headers": raw_hdrs}
            await send(message)

        try:
            await self.app(scope, capped_receive, header_send)
        except _PayloadTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    {"detail": f"Request payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit."},
                    status_code=413,
                )
                await resp(scope, receive, send)
        except Exception:
            if exceeded and not response_started:
                resp = JSONResponse(
                    {"detail": f"Request payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit."},
                    status_code=413,
                )
                await resp(scope, receive, send)
                return
            raise
