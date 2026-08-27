# Adaptive XAI MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Streamlit and FastAPI educational credit-risk prototype that gives a verified deterministic explanation of a Random Forest model prediction using TreeSHAP evidence.

**Architecture:** The project is a Python modular monolith. FastAPI owns the prediction-to-verification workflow; Streamlit is a thin HTTP client. A `ValidatedEvidence` contract separates raw TreeSHAP values from deterministic explanation rendering, and a fidelity verifier withholds explanation text if any structured claim contradicts its evidence.

**Tech Stack:** Python 3.12+, FastAPI, Uvicorn, Pydantic v2, scikit-learn, SHAP, pandas, joblib, Streamlit, Plotly, pytest, HTTPX, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-08-27-adaptive-xai-mvp-design.md`

## Global Constraints

- Treat all predictions and explanations as an educational model demonstration, never real lending advice or a lending decision.
- Do not use an LLM, an LLM API key, an external model provider, LangGraph, PostgreSQL, Docker, user profiles, or feedback persistence in this MVP.
- Store the source/version details and a local CSV for the German Credit dataset before training.
- Keep raw TreeSHAP output behind `ValidatedEvidence`; explanation rendering may consume only validated evidence.
- Never return explanation text when `FidelityResult.passed` is false.
- Use deterministic, real-code pytest tests; every behavior-bearing production function starts with a failing test.
- Do not commit, stage, reset, or remove user work unless the user explicitly requests it.

---

## File Structure

```text
app/
  __init__.py                    # Package marker
  main.py                        # FastAPI application and endpoint wiring
  api/
    __init__.py
    dependencies.py              # Cached workflow construction
    routes.py                    # Health and explanation endpoints
  core/
    __init__.py
    config.py                    # Paths and application settings
    errors.py                    # Domain errors translated by the API
  schemas/
    __init__.py
    explanation.py               # All Pydantic request/response contracts
  data/
    __init__.py
    german_credit.py             # Dataset columns and input display metadata
  prediction/
    __init__.py
    service.py                   # Model-artifact loading and prediction
  xai/
    __init__.py
    tree_shap.py                 # TreeSHAP attribution adapter
  evidence/
    __init__.py
    validator.py                 # Canonical evidence validation and ranking
  explanations/
    __init__.py
    generator.py                 # Protocol and deterministic three-level renderer
  fidelity/
    __init__.py
    verifier.py                  # Structured claim validation
  workflow/
    __init__.py
    service.py                   # Prediction -> XAI -> evidence -> explanation -> verifier
scripts/
  fetch_german_credit.py         # Download, normalize, and record dataset provenance
  train_model.py                 # Train and save reproducible pipeline artifacts
frontend/
  streamlit_app.py               # Local demonstration UI
data/
  raw/
    german_credit.csv            # Downloaded normalized source data
    german_credit.metadata.json  # UCI URL, retrieval time, and schema provenance
models/
  credit_risk_pipeline.joblib    # Generated model artifact, ignored by Git
  feature_manifest.json          # Generated feature schema/model metadata, ignored by Git
tests/
  conftest.py                    # Temporary artifact and FastAPI test helpers
  test_schemas.py
  test_evidence_validator.py
  test_generator.py
  test_fidelity_verifier.py
  test_workflow.py
  test_api.py
  test_end_to_end.py
pyproject.toml                   # Dependencies and Ruff/mypy/pytest configuration
.gitignore                       # Ignore virtual envs, caches, artifacts, and logs
README.md                        # Setup, safe-use disclaimer, commands, and MVP scope
```

## Task 1: Project setup and typed contracts

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `app/__init__.py`
- Create: `app/schemas/__init__.py`
- Create: `app/schemas/explanation.py`
- Create: `tests/test_schemas.py`

**Interfaces:**
- Produces: `ExplanationLevel`, `ExplanationRequest`, `PredictionResult`, `FeatureAttribution`, `ValidatedEvidence`, `ExplanationClaim`, `GeneratedExplanation`, `FidelityViolation`, `FidelityResult`, and `ExplanationResponse`.
- Consumed by: every later task.

- [ ] **Step 1: Add dependency/test configuration**

Create `pyproject.toml` with Python `>=3.12`, runtime dependencies `fastapi`, `uvicorn[standard]`, `pydantic`, `scikit-learn`, `shap`, `pandas`, `joblib`, `streamlit`, `plotly`, and `httpx`; development dependencies `pytest`, `pytest-asyncio`, `ruff`, and `mypy`. Configure pytest with `testpaths = ["tests"]`, Ruff with line length 100, and mypy to check `app`.

Create `.gitignore` containing:

```gitignore
.venv/
__pycache__/
.pytest_cache/
.mypy_cache/
.ruff_cache/
*.py[cod]
models/*.joblib
models/*.json
*.log
```

- [ ] **Step 2: Write the failing schema tests**

Create `tests/test_schemas.py`:

```python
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
```

- [ ] **Step 3: Run the schema tests to verify they fail**

Run: `pytest tests/test_schemas.py -v`

Expected: FAIL because `app.schemas.explanation` does not exist.

- [ ] **Step 4: Implement the minimal contracts**

Create `app/schemas/explanation.py` with a `str, Enum` explanation level and Pydantic models. Use `Field(...)` for constrained values and `math.isfinite` in a model validator for contribution fields. Set the positive outcome terminology to `risk` rather than approval. Keep `ExplanationResponse.explanation: GeneratedExplanation | None` so failed verification can return no text.

The public signatures must include:

```python
class ExplanationLevel(str, Enum):
    NOVICE = "novice"
    INTERMEDIATE = "intermediate"
    EXPERT = "expert"


class ExplanationRequest(BaseModel):
    features: dict[str, str | int | float]
    level: ExplanationLevel


class FeatureAttribution(BaseModel):
    evidence_id: str
    feature: str
    display_value: str
    contribution: float
    absolute_importance: float
    direction: Literal["increases_risk", "decreases_risk"]
```

- [ ] **Step 5: Run the schema tests to verify they pass**

Run: `pytest tests/test_schemas.py -v`

Expected: PASS with two tests.

- [ ] **Step 6: Run static checks for the new package**

Run: `ruff check app tests` and `mypy app`

Expected: both commands exit with code 0.

## Task 2: Dataset acquisition and model training

**Files:**
- Create: `app/data/__init__.py`
- Create: `app/data/german_credit.py`
- Create: `scripts/fetch_german_credit.py`
- Create: `scripts/train_model.py`
- Create: `tests/test_training.py`
- Create: `data/raw/.gitkeep`
- Create: `models/.gitkeep`

**Interfaces:**
- Consumes: `ExplanationRequest.features` conventions from Task 1.
- Produces: `fetch_dataset(destination: Path) -> Path` and `train_model(dataset_path: Path, output_dir: Path) -> Path`.
- Produces: `models/credit_risk_pipeline.joblib` and `models/feature_manifest.json` when run outside tests.
- Consumed by: prediction service, test fixtures, and Streamlit UI.

- [ ] **Step 1: Write the failing training test**

Create `tests/test_training.py`:

```python
from pathlib import Path

import pandas as pd

from scripts.train_model import train_model


def test_train_model_writes_pipeline_and_manifest(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "duration_months": [6, 12, 18, 24, 30, 36, 42, 48],
            "credit_amount": [500, 800, 1200, 1500, 1800, 2200, 2600, 3000],
            "checking_status": ["low", "low", "medium", "medium", "high", "high", "low", "medium"],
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
```

- [ ] **Step 2: Run the training test to verify it fails**

Run: `pytest tests/test_training.py -v`

Expected: FAIL because `scripts.train_model` does not exist.

- [ ] **Step 3: Implement deterministic acquisition and training**

In `app/data/german_credit.py`, define the raw UCI columns in this exact order:

```python
RAW_COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_commitment", "personal_status_sex",
    "other_parties", "residence_since", "property_magnitude", "age", "other_payment_plans",
    "housing", "existing_credits", "job", "num_dependents", "own_telephone",
    "foreign_worker", "raw_class",
]
TARGET_MAP = {"1": 0, "2": 1}
```

`risk_label` must replace `raw_class`; raw UCI class `2` means the bad-credit class and therefore the model's `higher_risk` class. Define display labels and allowed categorical values for the first form from these same columns—do not invent user profile fields.

In `scripts/fetch_german_credit.py`, download `https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip` to a temporary file, extract `german.data`, parse its space-separated rows using `RAW_COLUMNS`, replace `raw_class` with `risk_label` using `TARGET_MAP`, and write `data/raw/german_credit.csv`. Also write `german_credit.metadata.json` containing that source URL, retrieval timestamp, target mapping, and ordered column names. Validate exactly 1,000 normalized rows and the `risk_label` column before replacing an existing file.

In `scripts/train_model.py`, load a normalized CSV, split `risk_label` from the feature frame, use a `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categorical columns and `StandardScaler` for numeric columns, then train `RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")` in a scikit-learn `Pipeline` named `[("preprocessor", preprocessor), ("classifier", classifier)]`. Serialize the pipeline with joblib and write a manifest with feature names, class labels, and random seed.

The function signature must be:

```python
def train_model(dataset_path: Path, output_dir: Path) -> Path:
    """Train and serialize a reproducible credit-risk pipeline."""
```

- [ ] **Step 4: Run the training test to verify it passes**

Run: `pytest tests/test_training.py -v`

Expected: PASS and the temporary output directory contains both artifacts.

- [ ] **Step 5: Fetch and train the local MVP artifact**

Run: `python scripts/fetch_german_credit.py` followed by `python scripts/train_model.py`.

Expected: the fetch script reports 1,000 normalized rows and a metadata path; the training script reports an artifact path, feature count, and a reproducible held-out score. It creates data and model artifacts only within this project; it does not send applicant data anywhere.

- [ ] **Step 6: Run formatting and all completed tests**

Run: `ruff format --check app scripts tests`, `ruff check app scripts tests`, and `pytest tests/test_schemas.py tests/test_training.py -v`.

Expected: formatting and lint checks exit 0; four tests pass.

## Task 3: Prediction and TreeSHAP attribution adapters

**Files:**
- Create: `app/core/__init__.py`
- Create: `app/core/errors.py`
- Create: `app/prediction/__init__.py`
- Create: `app/prediction/service.py`
- Create: `app/xai/__init__.py`
- Create: `app/xai/tree_shap.py`
- Create: `tests/conftest.py`
- Create: `tests/test_prediction_and_xai.py`

**Interfaces:**
- Consumes: serialized pipeline and manifest from Task 2; `PredictionResult` and `FeatureAttribution` from Task 1.
- Produces: `CreditRiskPredictor.predict(features) -> PredictionResult` and `TreeShapExplainer.explain(features) -> list[FeatureAttribution]`.
- Consumed by: evidence validator and workflow.

- [ ] **Step 1: Write the failing prediction/XAI tests**

Create `tests/test_prediction_and_xai.py`:

```python
from app.prediction.service import CreditRiskPredictor
from app.xai.tree_shap import TreeShapExplainer


def test_predictor_returns_probability_for_one_row(trained_artifact_path) -> None:
    predictor = CreditRiskPredictor.from_artifact(trained_artifact_path)

    result = predictor.predict(
        {"duration_months": 24, "credit_amount": 1500, "checking_status": "medium", "credit_history": "good"}
    )

    assert result.risk_label in {"lower_risk", "higher_risk"}
    assert 0.0 <= result.risk_probability <= 1.0


def test_tree_shap_returns_one_attribution_per_input_feature(trained_artifact_path) -> None:
    predictor = CreditRiskPredictor.from_artifact(trained_artifact_path)
    explainer = TreeShapExplainer(predictor)

    attributions = explainer.explain(
        {"duration_months": 24, "credit_amount": 1500, "checking_status": "medium", "credit_history": "good"}
    )

    assert {item.feature for item in attributions} == {
        "duration_months", "credit_amount", "checking_status", "credit_history"
    }
```

- [ ] **Step 2: Run the prediction/XAI tests to verify they fail**

Run: `pytest tests/test_prediction_and_xai.py -v`

Expected: FAIL because the prediction and XAI modules do not exist.

- [ ] **Step 3: Implement the minimal adapters**

Create `ModelArtifactMissingError` and `InvalidModelInputError` in `app/core/errors.py`.

Implement `CreditRiskPredictor.from_artifact(artifact_path: Path) -> CreditRiskPredictor`. It loads only the serialized pipeline, infers the positive risk probability from `predict_proba`, and returns a `PredictionResult` with a manifest-derived model version. Reject missing required model features before calling scikit-learn.

Implement `TreeShapExplainer`. It transforms the single input row through `pipeline.named_steps["preprocessor"]`, creates `shap.TreeExplainer(pipeline.named_steps["classifier"])`, and selects the class-1 (higher-risk) SHAP matrix whether the installed SHAP version returns a class-indexed list or an `(samples, features, classes)` array. Aggregate one-hot encoded contributions back to original input features using `preprocessor.get_feature_names_out()` and each transformer's source-column list. It emits one `FeatureAttribution` per submitted feature with the original submitted display value and a sign that consistently means increased or decreased probability of the `higher_risk` class.

- [ ] **Step 4: Run the prediction/XAI tests to verify they pass**

Run: `pytest tests/test_prediction_and_xai.py -v`

Expected: PASS using the test fixture’s real local random forest artifact.

- [ ] **Step 5: Run all completed tests and static checks**

Run: `pytest tests/test_schemas.py tests/test_training.py tests/test_prediction_and_xai.py -v`, `ruff check app scripts tests`, and `mypy app`.

Expected: all tests and checks pass.

## Task 4: Validated evidence boundary

**Files:**
- Create: `app/evidence/__init__.py`
- Create: `app/evidence/validator.py`
- Create: `tests/test_evidence_validator.py`

**Interfaces:**
- Consumes: `PredictionResult` and raw `FeatureAttribution` from Task 3.
- Produces: `validate_evidence(prediction, attributions, submitted_features) -> ValidatedEvidence`.
- Consumed by: deterministic generation and fidelity verification.

- [ ] **Step 1: Write failing evidence tests**

Create `tests/test_evidence_validator.py`:

```python
import pytest

from app.evidence.validator import EvidenceValidationError, validate_evidence
from app.schemas.explanation import FeatureAttribution, PredictionResult


def test_validator_orders_factors_and_separates_risk_direction() -> None:
    prediction = PredictionResult(risk_label="higher_risk", risk_probability=0.7, model_version="test")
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

    evidence = validate_evidence(prediction, items, {"duration_months": 24, "credit_history": "good"})

    assert evidence.top_increases_risk[0].feature == "duration_months"
    assert evidence.top_decreases_risk[0].feature == "credit_history"


def test_validator_rejects_attribution_with_wrong_submitted_value() -> None:
    prediction = PredictionResult(risk_label="higher_risk", risk_probability=0.7, model_version="test")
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
```

- [ ] **Step 2: Run the evidence tests to verify they fail**

Run: `pytest tests/test_evidence_validator.py -v`

Expected: FAIL because `app.evidence.validator` does not exist.

- [ ] **Step 3: Implement canonical evidence validation**

Create `EvidenceValidationError(ValueError)`. In `validate_evidence`, require exactly one attribution for every submitted feature, require evidence IDs and feature names to match, compare each display value to the submitted value using the centralized formatter, require `absolute_importance == abs(contribution)` within tolerance, and require sign/direction agreement. Sort all attributes by descending `absolute_importance`, then create separate top lists for each direction.

- [ ] **Step 4: Run the evidence tests to verify they pass**

Run: `pytest tests/test_evidence_validator.py -v`

Expected: PASS with the valid package ordered correctly and the mismatched value rejected.

- [ ] **Step 5: Run completed tests and static checks**

Run: `pytest tests/test_schemas.py tests/test_training.py tests/test_prediction_and_xai.py tests/test_evidence_validator.py -v`, `ruff check app scripts tests`, and `mypy app`.

Expected: all completed tests and checks pass.

## Task 5: Deterministic multilevel rendering and claim-level fidelity

**Files:**
- Create: `app/explanations/__init__.py`
- Create: `app/explanations/generator.py`
- Create: `app/fidelity/__init__.py`
- Create: `app/fidelity/verifier.py`
- Create: `tests/test_generator.py`
- Create: `tests/test_fidelity_verifier.py`

**Interfaces:**
- Consumes: `ValidatedEvidence` from Task 4.
- Produces: `ExplanationGenerator.generate(evidence, level) -> GeneratedExplanation` and `verify_fidelity(explanation, evidence) -> FidelityResult`.
- Consumed by: workflow and API.

- [ ] **Step 1: Write failing generator and verifier tests**

Create `tests/test_generator.py`:

```python
from app.explanations.generator import DeterministicExplanationGenerator
from app.schemas.explanation import ExplanationLevel


def test_levels_render_same_evidence_with_different_detail(validated_evidence) -> None:
    generator = DeterministicExplanationGenerator()

    novice = generator.generate(validated_evidence, ExplanationLevel.NOVICE)
    expert = generator.generate(validated_evidence, ExplanationLevel.EXPERT)

    assert novice.claims[0].evidence_id == expert.claims[0].evidence_id
    assert "SHAP" not in novice.text
    assert "SHAP" in expert.text
```

Create `tests/test_fidelity_verifier.py`:

```python
from app.fidelity.verifier import verify_fidelity
from app.schemas.explanation import ExplanationClaim, GeneratedExplanation


def test_verifier_rejects_claim_with_wrong_direction(validated_evidence) -> None:
    source = validated_evidence.attributions[0]
    wrong = GeneratedExplanation(
        level="novice",
        text="Incorrect claim",
        claims=[
            ExplanationClaim(
                text="Incorrect claim",
                evidence_id=source.evidence_id,
                feature=source.feature,
                display_value=source.display_value,
                direction="decreases_risk" if source.direction == "increases_risk" else "increases_risk",
            )
        ],
    )

    result = verify_fidelity(wrong, validated_evidence)

    assert result.passed is False
    assert result.violations[0].code == "direction_mismatch"
```

- [ ] **Step 2: Run the generator and verifier tests to verify they fail**

Run: `pytest tests/test_generator.py tests/test_fidelity_verifier.py -v`

Expected: FAIL because the generator and verifier modules do not exist.

- [ ] **Step 3: Implement deterministic rendering and verification**

Define an `ExplanationGenerator` protocol. Implement `DeterministicExplanationGenerator` with three wording policies that iterate over the same ranked attributions:

- novice: plain language without technical XAI terms;
- intermediate: feature values plus direction and rank;
- expert: feature values, signed contribution, rank, and an explicit TreeSHAP method limitation.

Each sentence must create an `ExplanationClaim` using the exact `evidence_id`, `feature`, `display_value`, and `direction` from its source attribution.

Implement `verify_fidelity`. For every claim, find the referenced evidence record and compare its feature, display value, and direction. Return one `FidelityViolation` for every mismatch. Return `passed=True` only when there is at least one claim and no violations.

- [ ] **Step 4: Run the generator and verifier tests to verify they pass**

Run: `pytest tests/test_generator.py tests/test_fidelity_verifier.py -v`

Expected: PASS; the three levels share evidence IDs while the deliberately false direction is rejected.

- [ ] **Step 5: Run all completed tests and static checks**

Run: `pytest -v`, `ruff check app scripts tests`, and `mypy app`.

Expected: every completed test passes and static checks exit 0.

## Task 6: Workflow service and FastAPI contract

**Files:**
- Create: `app/core/config.py`
- Create: `app/workflow/__init__.py`
- Create: `app/workflow/service.py`
- Create: `app/api/__init__.py`
- Create: `app/api/dependencies.py`
- Create: `app/api/routes.py`
- Create: `app/main.py`
- Modify: `tests/conftest.py`
- Create: `tests/test_workflow.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes: predictor/XAI (Task 3), evidence validation (Task 4), and generator/verifier (Task 5).
- Produces: `ExplanationWorkflow.run(request) -> ExplanationResponse`, `create_app() -> FastAPI`, `GET /health`, and `POST /api/v1/explanations`.
- Consumed by: Streamlit and end-to-end test.

- [ ] **Step 1: Write failing workflow/API tests**

Create `tests/test_workflow.py`:

```python
from app.schemas.explanation import ExplanationLevel, ExplanationRequest
from app.workflow.service import ExplanationWorkflow


def test_workflow_withholds_text_when_verifier_rejects(validated_evidence) -> None:
    workflow = ExplanationWorkflow.with_test_doubles(
        evidence=validated_evidence,
        fidelity_passed=False,
    )

    response = workflow.run(ExplanationRequest(features={"duration_months": 24}, level=ExplanationLevel.NOVICE))

    assert response.explanation is None
    assert response.fidelity.passed is False
```

Create `tests/test_api.py`:

```python
from fastapi.testclient import TestClient

from app.main import create_app


def test_health_reports_artifact_readiness(tmp_path) -> None:
    client = TestClient(create_app(model_path=tmp_path / "missing.joblib"))

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
```

- [ ] **Step 2: Run workflow/API tests to verify they fail**

Run: `pytest tests/test_workflow.py tests/test_api.py -v`

Expected: FAIL because workflow and FastAPI application modules do not exist.

- [ ] **Step 3: Implement the workflow and routes**

Implement `Settings` paths in `app/core/config.py`. Create `ExplanationWorkflow` with constructor-injected predictor, explainer, validator, generator, and verifier. Its `run` method must return prediction/evidence/fidelity data and set `explanation=None` when evidence or fidelity fails.

Create `create_app(model_path: Path | None = None) -> FastAPI`. Wire domain errors to clear HTTP responses: invalid request `422`, model unavailable `503`, unverified explanation `200` with `explanation: null`, and unexpected error `500` with an opaque request ID. Do not expose stack traces, model serialization errors, or submitted values in server errors.

Expose `GET /health` and `POST /api/v1/explanations` in `app/api/routes.py`. Cache successful artifact loading through dependency injection, not module-level import side effects.

- [ ] **Step 4: Run workflow/API tests to verify they pass**

Run: `pytest tests/test_workflow.py tests/test_api.py -v`

Expected: PASS; a rejected verifier result produces no explanation and a missing artifact produces `503` readiness status.

- [ ] **Step 5: Run all backend tests and static checks**

Run: `pytest -v`, `ruff check app scripts tests`, and `mypy app`.

Expected: every backend test passes and static checks exit 0.

## Task 7: Full trained-model endpoint proof

**Files:**
- Create: `tests/test_end_to_end.py`
- Modify: `tests/conftest.py`

**Interfaces:**
- Consumes: local training function and real FastAPI pipeline from Tasks 2–6.
- Produces: a reproducible end-to-end proof with a trained test artifact.

- [ ] **Step 1: Write the failing end-to-end test**

Create `tests/test_end_to_end.py`:

```python
from fastapi.testclient import TestClient

from app.main import create_app


def test_real_trained_model_request_returns_verified_explanation(trained_artifact_path) -> None:
    client = TestClient(create_app(model_path=trained_artifact_path))

    response = client.post(
        "/api/v1/explanations",
        json={
            "features": {
                "duration_months": 24,
                "credit_amount": 1500,
                "checking_status": "medium",
                "credit_history": "good",
            },
            "level": "novice",
        },
    )

    body = response.json()
    assert response.status_code == 200
    assert body["prediction"]["risk_label"] in {"lower_risk", "higher_risk"}
    assert body["evidence"]["attributions"]
    assert body["fidelity"]["passed"] is True
    assert body["explanation"]["text"]
```

- [ ] **Step 2: Run the end-to-end test to verify it fails**

Run: `pytest tests/test_end_to_end.py -v`

Expected: FAIL until all real adapters and FastAPI wiring satisfy the full contract.

- [ ] **Step 3: Finish fixture wiring without mocks**

In `tests/conftest.py`, create a small normalized credit dataset fixture, train it through the real `train_model` function, and expose its generated artifact as `trained_artifact_path`. Reuse that fixture in prediction/XAI and end-to-end tests. Do not mock the model, TreeSHAP, evidence validator, generator, or fidelity verifier.

- [ ] **Step 4: Run the end-to-end test to verify it passes**

Run: `pytest tests/test_end_to_end.py -v`

Expected: PASS. The output proves the real trained Random Forest, TreeSHAP, evidence validator, deterministic generator, fidelity verifier, and FastAPI endpoint compose successfully with no LLM call.

- [ ] **Step 5: Run all quality checks**

Run: `pytest -v`, `ruff format --check app scripts tests`, `ruff check app scripts tests`, and `mypy app`.

Expected: all commands exit with code 0.

## Task 8: Streamlit demonstration interface and project guide

**Files:**
- Create: `frontend/streamlit_app.py`
- Create: `README.md`
- Create: `tests/test_frontend_contract.py`

**Interfaces:**
- Consumes: `POST /api/v1/explanations` response contract from Task 6.
- Produces: a local Streamlit page and documented run instructions.

- [ ] **Step 1: Write the failing frontend contract test**

Create `tests/test_frontend_contract.py`:

```python
from pathlib import Path


def test_streamlit_ui_mentions_educational_limitation_and_verification() -> None:
    source = Path("frontend/streamlit_app.py").read_text(encoding="utf-8")

    assert "Educational demonstration" in source
    assert "Verified against model evidence" in source
```

- [ ] **Step 2: Run the frontend test to verify it fails**

Run: `pytest tests/test_frontend_contract.py -v`

Expected: FAIL because `frontend/streamlit_app.py` does not exist.

- [ ] **Step 3: Implement the minimal Streamlit UI and guide**

Implement `frontend/streamlit_app.py` using the first-MVP form fields from `app.data.german_credit`. Add a “Use demo applicant” control, novice/intermediate/expert selector, and submit action that calls the local FastAPI endpoint with HTTPX. On success, show the educational limitation, predicted risk/probability, top-factor Plotly horizontal bar chart, explanation text, and “Verified against model evidence” status. On failure or `explanation: null`, show the prediction/status but no unverified explanation text.

Write `README.md` explaining the project purpose, limitation, prerequisites, virtual-environment setup, dataset fetch, model training, API startup, Streamlit startup, and test commands. State explicitly that no LLM, API key, or real lending decision is involved.

- [ ] **Step 4: Run the frontend contract test to verify it passes**

Run: `pytest tests/test_frontend_contract.py -v`

Expected: PASS.

- [ ] **Step 5: Run final quality verification**

Run: `pytest -v`, `ruff format --check app scripts tests frontend`, `ruff check app scripts tests frontend`, `mypy app`, and `git diff --check` when the directory is under Git.

Expected: all applicable commands exit with code 0; the app has a tested backend and a local UI that never displays an unverified explanation.
