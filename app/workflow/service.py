"""Compose prediction, XAI, evidence, generation, and fidelity verification."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol
from uuid import uuid4

from app.evidence.validator import EvidenceValidationError, validate_evidence
from app.explanations.generator import DeterministicExplanationGenerator, ExplanationGenerator
from app.fidelity.verifier import verify_fidelity
from app.schemas.explanation import (
    ExplanationRequest,
    ExplanationResponse,
    FeatureAttribution,
    FidelityResult,
    FidelityViolation,
    GeneratedExplanation,
    PredictionResult,
    ValidatedEvidence,
)


class Predictor(Protocol):
    """A model adapter that produces one prediction from one ordered feature row."""

    def predict(self, features: Mapping[str, str | int | float]) -> PredictionResult:
        """Return a model prediction for the submitted feature values."""


class Explainer(Protocol):
    """An adapter that emits raw feature attributions for one feature row."""

    def explain(self, features: Mapping[str, str | int | float]) -> list[FeatureAttribution]:
        """Return raw local XAI attributions."""


EvidenceValidator = Callable[
    [PredictionResult, list[FeatureAttribution], Mapping[str, str | int | float]],
    ValidatedEvidence,
]
FidelityVerifier = Callable[[GeneratedExplanation, ValidatedEvidence], FidelityResult]


class ExplanationWorkflow:
    """The fail-closed local workflow behind the application API."""

    def __init__(
        self,
        predictor: Predictor,
        explainer: Explainer,
        validator: EvidenceValidator = validate_evidence,
        generator: ExplanationGenerator | None = None,
        verifier: FidelityVerifier = verify_fidelity,
    ) -> None:
        self._predictor = predictor
        self._explainer = explainer
        self._validator = validator
        self._generator = generator or DeterministicExplanationGenerator()
        self._verifier = verifier

    def run(self, request: ExplanationRequest) -> ExplanationResponse:
        """Run the complete local workflow and withhold unverified explanation text."""

        request_id = str(uuid4())
        prediction = self._predictor.predict(request.features)
        try:
            evidence = self._validator(
                prediction,
                self._explainer.explain(request.features),
                request.features,
            )
        except EvidenceValidationError:
            return ExplanationResponse(
                request_id=request_id,
                prediction=prediction,
                fidelity=FidelityResult(
                    passed=False,
                    checked_claims=0,
                    violations=[
                        FidelityViolation(
                            code="evidence_validation_failed",
                            claim_index=0,
                            message="Model evidence could not be validated.",
                        )
                    ],
                ),
                explanation=None,
                explanation_status="unavailable",
            )

        explanation = self._generator.generate(evidence, request.level)
        fidelity = self._verifier(explanation, evidence)
        if not fidelity.passed:
            return ExplanationResponse(
                request_id=request_id,
                prediction=prediction,
                evidence=evidence,
                fidelity=fidelity,
                explanation=None,
                explanation_status="withheld",
            )
        return ExplanationResponse(
            request_id=request_id,
            prediction=prediction,
            evidence=evidence,
            fidelity=fidelity,
            explanation=explanation,
            explanation_status="verified",
        )
