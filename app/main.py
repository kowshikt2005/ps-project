"""FastAPI application factory for the local educational XAI MVP."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.api.dependencies import WorkflowProvider
from app.api.routes import create_router
from app.core.config import Settings


def create_app(model_path: Path | None = None) -> FastAPI:
    """Create the API without loading model artifacts until a route needs them."""

    settings = Settings(model_path=model_path) if model_path is not None else Settings.default()
    app = FastAPI(
        title="Adaptive XAI MVP",
        version="0.1.0",
        description="Educational local credit-risk explanations with validated TreeSHAP evidence.",
    )
    app.include_router(create_router(WorkflowProvider(settings.model_path)))
    return app


app = create_app()
