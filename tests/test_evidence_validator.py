import pytest

from app.evidence.validator import EvidenceValidationError, validate_evidence
from app.schemas.explanation import FeatureAttribution, PredictionResult


def test_validator_orders_factors_and_separates_risk_direction() -> None:
    prediction = PredictionResult(
        risk_label="higher_risk",
        risk_probability=0.7,
        model_version="test",
    )
    items = [
        FeatureAttribution(
            evidence_id="duration_months",
            feature="duration_months",
            display_value="24 months",
            contribution=0.4,
            absolute_importance=0.4,
            direction="increases_risk",
        ),
        FeatureAttribution(
            evidence_id="credit_history",
            feature="credit_history",
            display_value="good",
            contribution=-0.2,
            absolute_importance=0.2,
            direction="decreases_risk",
        ),
    ]

    evidence = validate_evidence(
        prediction,
        items,
        {"duration_months": 24, "credit_history": "good"},
    )

    assert evidence.top_increases_risk[0].feature == "duration_months"
    assert evidence.top_decreases_risk[0].feature == "credit_history"


def test_validator_rejects_attribution_with_wrong_submitted_value() -> None:
    prediction = PredictionResult(
        risk_label="higher_risk",
        risk_probability=0.7,
        model_version="test",
    )
    item = FeatureAttribution(
        evidence_id="duration_months",
        feature="duration_months",
        display_value="48 months",
        contribution=0.4,
        absolute_importance=0.4,
        direction="increases_risk",
    )

    with pytest.raises(EvidenceValidationError, match="does not match"):
        validate_evidence(prediction, [item], {"duration_months": 24})
