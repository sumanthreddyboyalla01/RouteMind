"""RouteMind Phase 6 FastAPI application entry point (local-first 127.0.0.1 binding)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api.lifespan import create_app_lifespan
from backend.api.middleware import ALLOWED_LOCAL_ORIGINS, LocalSecurityMiddleware
from backend.api.routes import api_v1_router
from backend.orchestration.orchestrator import InferenceOrchestrator

logger = logging.getLogger(__name__)


def create_app(
    orchestrator_override: Optional[InferenceOrchestrator] = None,
    frontend_dist_dir: Optional[Path] = Path("frontend/dist"),
) -> FastAPI:
    """Create configured RouteMind FastAPI application with single-process orchestrator lifespan."""
    app = FastAPI(
        title="RouteMind — Hardware-Aware Adaptive LLM Routing Engine",
        description="Local-first adaptive LLM routing, verification, caching, and resource optimization API.",
        version="1.0.1",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=create_app_lifespan(orchestrator_override=orchestrator_override),
    )

    app.add_middleware(LocalSecurityMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(ALLOWED_LOCAL_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-RouteMind-Token", "Authorization"],
    )

    @app.exception_handler(RequestValidationError)
    async def _sanitized_validation_handler(_req: Request, exc: RequestValidationError) -> JSONResponse:
        # Never reflect untrusted input values back verbatim on 422 validation errors
        safe_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid field value.")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse({"detail": safe_errors}, status_code=422)

    @app.exception_handler(ValueError)
    async def _value_error_handler(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": f"Invalid request parameter ({type(exc).__name__})."}, status_code=400)

    @app.exception_handler(Exception)
    async def _safe_internal_handler(_req: Request, exc: Exception) -> JSONResponse:
        # Sanitize exception messages so stack traces & host paths never leak to browser
        logger.exception("Unhandled internal API error: %s", type(exc).__name__)
        return JSONResponse(
            {"detail": f"Internal service error ({type(exc).__name__}). Check local server logs."},
            status_code=500,
        )

    app.include_router(api_v1_router)

    # Same-origin production frontend serving when `frontend/dist` is built
    if frontend_dist_dir is not None and (frontend_dist_dir / "index.html").exists():
        for sub_name, mount_name in (
            ("assets", "frontend_assets"),
            ("screenshots", "frontend_screenshots"),
            ("plots", "frontend_plots"),
        ):
            sub_dir = frontend_dist_dir / sub_name
            if sub_dir.exists():
                app.mount(f"/{sub_name}", StaticFiles(directory=str(sub_dir)), name=mount_name)

        index_html = frontend_dist_dir / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "API endpoint not found."}, status_code=404)
            return FileResponse(index_html)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    # Strictly 1 worker & 127.0.0.1 loopback binding by default
    uvicorn.run(
        "backend.api.main:app",
        host="127.0.0.1",
        port=8000,
        workers=1,
        reload=False,
    )
