"""Load the serialized credit-risk model and make validated local predictions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.errors import InvalidModelInputError, ModelArtifactMissingError
from app.schemas.explanation import PredictionResult

MANIFEST_NAME = "feature_manifest.json"


class CreditRiskPredictor:
    """A trained scikit-learn pipeline plus its saved feature manifest."""

    def __init__(self, pipeline: Pipeline, manifest: dict[str, Any]) -> None:
        self._pipeline = pipeline
        self._manifest = manifest

    @classmethod
    def from_artifact(cls, artifact_path: Path) -> CreditRiskPredictor:
        """Load a model pipeline and its colocated manifest from disk."""

        manifest_path = artifact_path.parent / MANIFEST_NAME
        if not artifact_path.is_file() or not manifest_path.is_file():
            raise ModelArtifactMissingError(
                f"model artifact or feature manifest is missing beside {artifact_path}"
            )

        pipeline = joblib.load(artifact_path)
        if not isinstance(pipeline, Pipeline):
            raise ModelArtifactMissingError("serialized artifact is not a scikit-learn Pipeline")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest.get("feature_columns"), list):
            raise ModelArtifactMissingError("feature manifest does not list feature_columns")
        return cls(pipeline=pipeline, manifest=manifest)

    @property
    def pipeline(self) -> Pipeline:
        """Expose the loaded pipeline to the compatible TreeSHAP adapter."""

        return self._pipeline

    @property
    def higher_risk_class_index(self) -> int:
        """Return the serialized higher-risk classifier class index."""

        classifier = self._pipeline.named_steps.get("classifier")
        if classifier is None or not hasattr(classifier, "classes_"):
            raise ModelArtifactMissingError("loaded pipeline has no fitted classifier classes")
        classes = list(classifier.classes_)
        target_class = self._manifest.get("higher_risk_class", 1)
        if target_class not in classes:
            raise ModelArtifactMissingError(
                "manifest higher-risk class is absent from classifier classes"
            )
        return classes.index(target_class)

    def prepare_input(self, features: Mapping[str, str | int | float]) -> pd.DataFrame:
        """Validate and order one feature mapping exactly as the model was trained."""

        required_features = self._manifest["feature_columns"]
        if not all(isinstance(feature, str) for feature in required_features):
            raise ModelArtifactMissingError("feature manifest contains a non-string column name")

        missing_features = [feature for feature in required_features if feature not in features]
        unexpected_features = sorted(set(features).difference(required_features))
        if missing_features or unexpected_features:
            details: list[str] = []
            if missing_features:
                details.append(f"missing fields: {', '.join(missing_features)}")
            if unexpected_features:
                details.append(f"unexpected fields: {', '.join(unexpected_features)}")
            raise InvalidModelInputError("; ".join(details))

        return pd.DataFrame([{feature: features[feature] for feature in required_features}])

    def predict(self, features: Mapping[str, str | int | float]) -> PredictionResult:
        """Return the local model's higher-risk probability and thresholded label."""

        frame = self.prepare_input(features)
        probabilities = self._pipeline.predict_proba(frame)
        probability = float(probabilities[0][self.higher_risk_class_index])
        return PredictionResult(
            risk_label="higher_risk" if probability >= 0.5 else "lower_risk",
            risk_probability=probability,
            model_version=str(self._manifest.get("model_version", "unknown")),
        )
