"""Train and serialize the local educational credit-risk model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.data.german_credit import TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "german_credit.csv"
DEFAULT_MODELS_DIRECTORY = PROJECT_ROOT / "models"
ARTIFACT_NAME = "credit_risk_pipeline.joblib"
MANIFEST_NAME = "feature_manifest.json"
RANDOM_SEED = 42


def train_model(dataset_path: Path, output_dir: Path) -> Path:
    """Train and serialize a reproducible credit-risk pipeline."""

    frame = pd.read_csv(dataset_path)
    if TARGET_COLUMN not in frame:
        raise ValueError(f"dataset must include {TARGET_COLUMN!r}")

    labels = frame[TARGET_COLUMN]
    if labels.nunique() != 2:
        raise ValueError("dataset must contain exactly two risk classes")

    features = frame.drop(columns=[TARGET_COLUMN])
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in features.columns if column not in numeric_columns]
    if not numeric_columns and not categorical_columns:
        raise ValueError("dataset must include at least one model feature")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_SEED,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    train_features, validation_features, train_labels, validation_labels = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    pipeline.fit(train_features, train_labels)
    validation_accuracy = float(pipeline.score(validation_features, validation_labels))
    pipeline.fit(features, labels)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / ARTIFACT_NAME
    manifest_path = output_dir / MANIFEST_NAME
    joblib.dump(pipeline, artifact_path)
    manifest = {
        "model_version": "random_forest_v1",
        "target_column": TARGET_COLUMN,
        "higher_risk_class": 1,
        "feature_columns": features.columns.tolist(),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "random_seed": RANDOM_SEED,
        "validation_accuracy": validation_accuracy,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return artifact_path


def main() -> None:
    """Train the model from the fetched dataset and report reproducible metadata."""

    artifact_path = train_model(DEFAULT_DATASET_PATH, DEFAULT_MODELS_DIRECTORY)
    manifest = json.loads((artifact_path.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    print(f"Model artifact written to {artifact_path}")
    print(f"Feature count: {len(manifest['feature_columns'])}")
    print(f"Validation accuracy: {manifest['validation_accuracy']:.3f}")


if __name__ == "__main__":
    main()
