from pathlib import Path

import pandas as pd

from scripts.train_model import train_model


def test_train_model_writes_pipeline_and_manifest(tmp_path: Path) -> None:
    data = pd.DataFrame(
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
    source = tmp_path / "credit.csv"
    output = tmp_path / "models"
    data.to_csv(source, index=False)

    artifact_path = train_model(source, output)

    assert artifact_path.exists()
    assert (output / "feature_manifest.json").exists()
