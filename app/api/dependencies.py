"""Construct and cache the local explanation workflow for one application instance."""

from __future__ import annotations

from pathlib import Path

from app.prediction.service import CreditRiskPredictor
from app.workflow.service import ExplanationWorkflow
from app.xai.tree_shap import TreeShapExplainer


class WorkflowProvider:
    """Lazily load a successful trained artifact once per FastAPI application instance."""

    def __init__(self, model_path: Path) -> None:
        self._model_path = model_path
        self._workflow: ExplanationWorkflow | None = None

    def get(self) -> ExplanationWorkflow:
        """Return the cached workflow, loading its model artifact only on first use."""

        if self._workflow is None:
            predictor = CreditRiskPredictor.from_artifact(self._model_path)
            self._workflow = ExplanationWorkflow(
                predictor=predictor,
                explainer=TreeShapExplainer(predictor),
            )
        return self._workflow
