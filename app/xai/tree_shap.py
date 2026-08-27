"""TreeSHAP adapter that returns attributions in original feature names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

from app.data.german_credit import format_feature_value
from app.prediction.service import CreditRiskPredictor
from app.schemas.explanation import FeatureAttribution


class TreeShapExplainer:
    """Explain the higher-risk output of a Random Forest with TreeSHAP."""

    def __init__(self, predictor: CreditRiskPredictor) -> None:
        self._predictor = predictor

    def explain(self, features: Mapping[str, str | int | float]) -> list[FeatureAttribution]:
        """Aggregate transformed-column SHAP values back to submitted features."""

        input_frame = self._predictor.prepare_input(features)
        pipeline = self._predictor.pipeline
        preprocessor = pipeline.named_steps.get("preprocessor")
        classifier = pipeline.named_steps.get("classifier")
        if not isinstance(preprocessor, ColumnTransformer):
            raise TypeError("credit-risk pipeline has no compatible ColumnTransformer")
        if not isinstance(classifier, RandomForestClassifier):
            raise TypeError("credit-risk pipeline has no compatible RandomForestClassifier")

        transformed = np.asarray(preprocessor.transform(input_frame))
        shap_values = shap.TreeExplainer(classifier).shap_values(transformed)
        contributions = self._select_higher_risk_contributions(
            shap_values,
            class_index=self._predictor.higher_risk_class_index,
        )
        transformed_names = [str(name) for name in preprocessor.get_feature_names_out()]
        if len(contributions) != len(transformed_names):
            raise ValueError("TreeSHAP values do not match transformed feature names")

        original_features = list(input_frame.columns)
        by_feature = dict.fromkeys(original_features, 0.0)
        for transformed_name, contribution in zip(transformed_names, contributions, strict=True):
            source_feature = self._source_feature_name(transformed_name, original_features)
            by_feature[source_feature] += float(contribution)

        return [
            FeatureAttribution(
                evidence_id=feature,
                feature=feature,
                display_value=format_feature_value(feature, features[feature]),
                contribution=contribution,
                absolute_importance=abs(contribution),
                direction="increases_risk" if contribution >= 0.0 else "decreases_risk",
            )
            for feature, contribution in by_feature.items()
        ]

    @staticmethod
    def _select_higher_risk_contributions(values: Any, class_index: int) -> np.ndarray:
        """Normalize SHAP's list and array binary-class return shapes to one row."""

        if isinstance(values, list):
            selected = np.asarray(values[class_index])
            return cast(np.ndarray, selected[0])

        array = np.asarray(values)
        if array.ndim == 3:
            return array[0, :, class_index]
        if array.ndim == 2:
            return cast(np.ndarray, array[0])
        raise ValueError(f"unsupported TreeSHAP output shape: {array.shape}")

    @staticmethod
    def _source_feature_name(transformed_name: str, original_features: list[str]) -> str:
        """Map a ColumnTransformer output name to its longest matching source column."""

        for feature in sorted(original_features, key=len, reverse=True):
            if transformed_name in {f"numeric__{feature}", f"categorical__{feature}"}:
                return feature
            if transformed_name.startswith(f"categorical__{feature}_"):
                return feature
        raise ValueError(f"cannot map transformed feature {transformed_name!r} to a source feature")
