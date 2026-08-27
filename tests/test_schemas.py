import pytest
from pydantic import ValidationError

from app.schemas.explanation import ExplanationLevel, ExplanationRequest, FeatureAttribution


def test_explanation_request_accepts_known_level_and_feature_values() -> None:
    request = ExplanationRequest(
        features={"duration_months": 24, "credit_amount": 3500},
        level=ExplanationLevel.NOVICE,
    )

    assert request.level is ExplanationLevel.NOVICE
    assert request.features["duration_months"] == 24


def test_feature_attribution_rejects_non_finite_contribution() -> None:
    with pytest.raises(ValidationError):
        FeatureAttribution(
            evidence_id="duration_months",
            feature="duration_months",
            display_value="24 months",
            contribution=float("nan"),
            absolute_importance=0.1,
            direction="increases_risk",
        )
