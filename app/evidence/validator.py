"""Validate and canonicalize TreeSHAP evidence before explanation rendering."""

from __future__ import annotations

import math
from collections.abc import Mapping

from app.data.german_credit import format_feature_value
from app.schemas.explanation import FeatureAttribution, PredictionResult, ValidatedEvidence


class EvidenceValidationError(ValueError):
    """Raised when raw model evidence cannot be trusted as an explanation source."""


def validate_evidence(
    prediction: PredictionResult,
    attributions: list[FeatureAttribution],
    submitted_features: Mapping[str, str | int | float],
) -> ValidatedEvidence:
    """Reject inconsistent attributions and create a stable, ranked evidence package."""

    if not attributions:
        raise EvidenceValidationError("at least one attribution is required")

    expected_features = set(submitted_features)
    observed_features = [attribution.feature for attribution in attributions]
    if len(observed_features) != len(set(observed_features)):
        raise EvidenceValidationError("each submitted feature must have exactly one attribution")
    if set(observed_features) != expected_features:
        missing = sorted(expected_features.difference(observed_features))
        unexpected = sorted(set(observed_features).difference(expected_features))
        raise EvidenceValidationError(
            "attribution features differ from submitted features; "
            f"missing={missing}, unexpected={unexpected}"
        )

    for attribution in attributions:
        if attribution.evidence_id != attribution.feature:
            raise EvidenceValidationError("attribution evidence_id must equal its feature name")
        expected_value = format_feature_value(
            attribution.feature,
            submitted_features[attribution.feature],
        )
        if attribution.display_value != expected_value:
            raise EvidenceValidationError(
                f"attribution value for {attribution.feature} does not match submitted value"
            )
        if not math.isclose(
            attribution.absolute_importance,
            abs(attribution.contribution),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise EvidenceValidationError(
                f"attribution importance for {attribution.feature} "
                "does not equal contribution magnitude"
            )
        expected_direction = (
            "increases_risk" if attribution.contribution >= 0.0 else "decreases_risk"
        )
        if attribution.direction != expected_direction:
            raise EvidenceValidationError(
                f"attribution direction for {attribution.feature} "
                "does not match its contribution sign"
            )

    ordered = sorted(attributions, key=lambda item: item.absolute_importance, reverse=True)
    return ValidatedEvidence(
        prediction=prediction,
        attributions=ordered,
        top_increases_risk=[item for item in ordered if item.direction == "increases_risk"],
        top_decreases_risk=[item for item in ordered if item.direction == "decreases_risk"],
    )
