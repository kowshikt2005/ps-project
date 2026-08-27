from app.schemas.explanation import (
    ExplanationLevel,
    ExplanationRequest,
    FidelityResult,
    FidelityViolation,
)
from app.workflow.service import ExplanationWorkflow


class _FakePredictor:
    def __init__(self, prediction) -> None:
        self._prediction = prediction

    def predict(self, _features):
        return self._prediction


class _FakeExplainer:
    def __init__(self, attributions) -> None:
        self._attributions = attributions

    def explain(self, _features):
        return self._attributions


def test_workflow_withholds_text_when_verifier_rejects(validated_evidence) -> None:
    workflow = ExplanationWorkflow(
        predictor=_FakePredictor(validated_evidence.prediction),
        explainer=_FakeExplainer(validated_evidence.attributions),
        validator=lambda _prediction, _attributions, _features: validated_evidence,
        verifier=lambda _explanation, _evidence: FidelityResult(
            passed=False,
            checked_claims=1,
            violations=[
                FidelityViolation(
                    code="direction_mismatch",
                    claim_index=0,
                    message="test rejection",
                )
            ],
        ),
    )

    response = workflow.run(
        ExplanationRequest(
            features={"duration_months": 24, "credit_history": "good"},
            level=ExplanationLevel.NOVICE,
        )
    )

    assert response.explanation is None
    assert response.fidelity.passed is False
    assert response.explanation_status == "withheld"
