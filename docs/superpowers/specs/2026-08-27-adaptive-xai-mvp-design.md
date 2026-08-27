# Adaptive XAI MVP Design

## Goal

Build a local, educational credit-risk explanation prototype that produces a
model prediction, validates its TreeSHAP evidence, renders that evidence at
three expertise levels, and withholds explanations that cannot be verified.

The prototype demonstrates faithfulness to its trained model. It is not a
real lending decision system and must state that its output is educational.

## Scope

The MVP implements one domain: credit risk using the German Credit dataset.
It uses a local deterministic explanation generator rather than an LLM. This
keeps the first complete pipeline reproducible and free of API keys, token
costs, external model services, and hardware requirements.

Included:

- A versioned local German Credit dataset and a training script.
- A scikit-learn `RandomForestClassifier` prediction pipeline.
- TreeSHAP feature attributions for each prediction.
- A canonical validated-evidence boundary.
- Novice, intermediate, and expert deterministic explanation levels.
- Claim-level fidelity verification before explanation text is returned.
- FastAPI endpoints and a Streamlit demonstration interface.
- Automated unit, API, and one real-model end-to-end test.

Explicitly deferred:

- Hosted or local LLM inference, API keys, and prompt management.
- LangGraph, multi-agent domain routing, and additional domains.
- PostgreSQL, user profiles, feedback storage, and offline learning.
- Docker, authentication, deployment, and production lending use.

## Architecture

The MVP is a local modular monolith. FastAPI owns the request pipeline;
Streamlit is a thin client that calls the API. Modules communicate through
typed Pydantic contracts so a future LLM generator can replace the local
generator without bypassing validation or verification.

```text
Applicant data + requested level
  -> prediction pipeline
  -> TreeSHAP attributions
  -> evidence validator
  -> deterministic explanation generator
  -> fidelity verifier
  -> FastAPI response
  -> Streamlit display
```

The authoritative explanation input is `ValidatedEvidence`, never raw user
input or raw SHAP output. The generator emits structured claims and rendered
text. Each claim refers to one evidence record, so verification is
deterministic rather than an LLM judgment.

## Model and Dataset

The project stores the German Credit dataset locally, together with its
source/version metadata. A reproducible training script creates a serialized
scikit-learn pipeline and a feature manifest. The pipeline preprocesses
categorical and numeric data, then uses `RandomForestClassifier` to produce a
credit-risk label and probability.

The application labels every result as an educational model demonstration.
It must not claim that a person should or should not receive a loan, or that
the explanation establishes real-world causation.

## Core Contracts

`ExplanationRequest` contains an applicant feature mapping and requested
level (`novice`, `intermediate`, or `expert`).

`PredictionResult` contains the model label, positive-class probability, and
model version.

`FeatureAttribution` contains a stable evidence ID, feature name,
human-readable value, signed contribution, absolute importance, and direction
(`increases_risk` or `decreases_risk`).

`ValidatedEvidence` contains the prediction, validated feature attributions,
top risk-increasing and risk-decreasing factors, warnings, and validation
metadata.

`ExplanationClaim` contains text plus the evidence ID, feature, input value,
and direction it asserts.

`GeneratedExplanation` contains level-specific rendered text and structured
claims.

`FidelityResult` contains `passed`, a list of violations, and the number of
checked claims.

`ExplanationResponse` contains the prediction and evidence status. It
contains explanation text only when the fidelity result passes.

## Evidence Validation and Fidelity

The evidence validator checks that every attribution references a known model
input feature, preserves the submitted value, has a finite contribution, and
has a direction consistent with the contribution sign. It sorts attributions
by absolute importance and produces canonical top-factor lists.

The fidelity verifier checks every generated claim against its referenced
attribution. It rejects claims whose evidence ID, feature, submitted value, or
direction disagree with the canonical evidence. A failed verifier result
causes FastAPI to omit the explanation text. It never attempts a speculative
replacement explanation.

This verifies faithfulness to the trained model and its accepted XAI evidence;
it does not establish the model's real-world correctness, fairness, or causal
validity.

## API and User Interface

FastAPI exposes:

- `GET /health` for startup and artifact readiness.
- `POST /api/v1/explanations` for the full predict-and-explain pipeline.

The Streamlit page provides feature controls, an explanation-level selector,
and a submit button. For a successful verified response it displays:

- The educational model prediction and probability.
- A clear model-use limitation.
- A bar chart of the top feature contributions.
- The chosen level's explanation text.
- A visible verified status.

If validation or verification fails, it displays the available prediction
status and a clear message that an explanation could not be verified. It does
not display unverified explanation text.

## Failure Handling

Pydantic rejects invalid input before model inference. Missing model artifacts
produce an explicit setup/readiness failure. XAI and validation errors retain
a generated request ID for log correlation and prevent explanation output.
Unexpected server failures use a generic error response; diagnostic details
remain in local logs. The MVP stores no user profile, feedback, or applicant
history.

## Testing Strategy

Unit tests cover the evidence validator, three-level explanation generator,
and fidelity verifier. They include incorrect feature IDs, values, and signs
to prove claims are rejected.

API tests cover input rejection, unavailable artifacts, and the rule that a
failed fidelity result has no returned explanation text.

One end-to-end test uses the actual locally trained Random Forest artifact and
TreeSHAP. It submits a representative applicant through the FastAPI endpoint
and asserts a prediction, validated evidence, generated explanation, and
passing fidelity result. This test does not call a hosted LLM or automate the
Streamlit browser interface.

## Acceptance Criteria

1. A developer can train the local model from the versioned dataset.
2. A valid request produces a model prediction and canonical TreeSHAP evidence.
3. The same evidence produces novice, intermediate, and expert explanations.
4. Explanations with mismatched claims are blocked.
5. The Streamlit interface displays a verified explanation and chart for a
   successful request.
6. The test suite proves both isolated validation rules and one full
   trained-model API request.

## Future Seam

`ExplanationGenerator` will remain an interface. A future provider-neutral
LLM implementation may generate structured `ExplanationClaim` objects from
`ValidatedEvidence`, but it must use the existing fidelity verifier and
withholding policy unchanged.
