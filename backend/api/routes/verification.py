"""Standalone response verification check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.api.dependencies import get_orchestrator
from backend.api.schemas import VerifyCheckRequest
from backend.orchestration.orchestrator import InferenceOrchestrator

router = APIRouter(prefix="/verification", tags=["verification"])


@router.post("/check")
def check_verification(
    body: VerifyCheckRequest,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict:
    res = orch.verify_response(
        query=body.query,
        response_text=body.response_text,
        source_text=body.source_text,
        mode=body.mode,
        expected_json_schema=body.expected_json_schema,
        required_fields=body.required_fields,
        allowed_labels=body.allowed_labels,
        constraints=body.constraints,
    )
    return res.model_dump()
