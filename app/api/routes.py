"""Safe FastAPI routes for health and verified local explanations."""

from __future__ import annotations

import logging
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app.api.dependencies import WorkflowProvider
from app.core.errors import InvalidModelInputError, ModelArtifactMissingError
from app.schemas.explanation import ExplanationRequest, ExplanationResponse

logger = logging.getLogger(__name__)


def create_router(provider: WorkflowProvider) -> APIRouter:
    """Build a router whose endpoints share one lazy workflow provider."""

    router = APIRouter()

    @router.get("/health")
    def health() -> JSONResponse:
        """Report whether the local trained artifact can be loaded."""

        try:
            provider.get()
        except ModelArtifactMissingError:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return JSONResponse(content={"status": "ready"})

    @router.post("/api/v1/explanations", response_model=ExplanationResponse)
    def generate_explanation(request: ExplanationRequest) -> ExplanationResponse | JSONResponse:
        """Return a verified local explanation or safely withhold its text."""

        try:
            return provider.get().run(request)
        except ModelArtifactMissingError as error:
            raise HTTPException(status_code=503, detail="model artifact is not ready") from error
        except InvalidModelInputError as error:
            raise HTTPException(
                status_code=422, detail="input does not match model schema"
            ) from error
        except Exception:
            request_id = str(uuid4())
            logger.exception("unexpected explanation workflow failure request_id=%s", request_id)
            return JSONResponse(
                status_code=500,
                content={"detail": "internal server error", "request_id": request_id},
            )

    return router
