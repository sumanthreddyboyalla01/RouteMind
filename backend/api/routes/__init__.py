"""Aggregate RouteMind v1 FastAPI router."""

from fastapi import APIRouter

from backend.api.routes.analytics import router as analytics_router
from backend.api.routes.cache import router as cache_router
from backend.api.routes.experiments import router as experiments_router
from backend.api.routes.health import router as health_router
from backend.api.routes.inference import router as inference_router
from backend.api.routes.models import router as models_router
from backend.api.routes.settings import router as settings_router
from backend.api.routes.verification import router as verification_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health_router)
api_v1_router.include_router(inference_router)
api_v1_router.include_router(models_router)
api_v1_router.include_router(verification_router)
api_v1_router.include_router(cache_router)
api_v1_router.include_router(analytics_router)
api_v1_router.include_router(experiments_router)
api_v1_router.include_router(settings_router)
