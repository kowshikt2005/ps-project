from pathlib import Path

import pandas as pd
import pytest

from app.evidence.validator import validate_evidence
from app.schemas.explanation import FeatureAttribution, PredictionResult, ValidatedEvidence
from scripts.train_model import train_model


@pytest.fixture
def trained_artifact_path(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "duration_months": [6, 12, 18, 24, 30, 36, 42, 48],
            "credit_amount": [500, 800, 1200, 1500, 1800, 2200, 2600, 3000],
            "checking_status": [
                "low",
                "low",
                "medium",
                "medium",
                "high",
                "high",
                "low",
                "medium",
            ],
            "credit_history": ["good", "poor", "good", "good", "poor", "good", "poor", "good"],
            "risk_label": [0, 1, 0, 0, 1, 0, 1, 1],
        }
    )
    dataset_path = tmp_path / "credit.csv"
    output_dir = tmp_path / "models"
    frame.to_csv(dataset_path, index=False)
    return train_model(dataset_path, output_dir)


@pytest.fixture
def validated_evidence() -> ValidatedEvidence:
    prediction = PredictionResult(
        risk_label="higher_risk",
        risk_probability=0.7,
        model_version="test",
    )
    attributions = [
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
    return validate_evidence(
        prediction,
        attributions,
        {"duration_months": 24, "credit_history": "good"},
    )
