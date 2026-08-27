"""Project-local paths used by the MVP application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Resolved local artifact configuration for one application instance."""

    model_path: Path

    @classmethod
    def default(cls) -> Settings:
        """Return the model artifact path relative to this project root."""

        project_root = Path(__file__).resolve().parents[2]
        return cls(model_path=project_root / "models" / "credit_risk_pipeline.joblib")
