"""Pydantic contracts that carry verified model evidence through the MVP."""

from __future__ import annotations

import math
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

RiskDirection = Literal["increases_risk", "decreases_risk"]
RiskLabel = Literal["lower_risk", "higher_risk"]


class ExplanationLevel(str, Enum):
    """Amount of technical detail shown to a user."""

    NOVICE = "novice"
    INTERMEDIATE = "intermediate"
    EXPERT = "expert"


class ExplanationRequest(BaseModel):
    """A model input row and the requested explanation detail level."""

    features: dict[str, str | int | float] = Field(min_length=1)
    level: ExplanationLevel


class PredictionResult(BaseModel):
    """The educational model's risk output for one applicant input."""

    risk_label: RiskLabel
    risk_probability: float = Field(ge=0.0, le=1.0)
    model_version: str = Field(min_length=1)


class FeatureAttribution(BaseModel):
    """One original input feature's signed contribution to higher-risk output."""

    evidence_id: str = Field(min_length=1)
    feature: str = Field(min_length=1)
    display_value: str = Field(min_length=1)
    contribution: float
    absolute_importance: float = Field(ge=0.0)
    direction: RiskDirection

    @model_validator(mode="after")
    def validate_finite_numbers(self) -> FeatureAttribution:
        """Reject non-finite evidence before it can reach an explanation."""

        if not math.isfinite(self.contribution):
            raise ValueError("contribution must be finite")
        if not math.isfinite(self.absolute_importance):
            raise ValueError("absolute_importance must be finite")
        return self


class ValidatedEvidence(BaseModel):
    """The canonical boundary between raw SHAP output and explanation text."""

    prediction: PredictionResult
    attributions: list[FeatureAttribution] = Field(min_length=1)
    top_increases_risk: list[FeatureAttribution] = Field(default_factory=list)
    top_decreases_risk: list[FeatureAttribution] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ExplanationClaim(BaseModel):
    """A rendered statement tied to exactly one canonical evidence record."""

    text: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)
    feature: str = Field(min_length=1)
    display_value: str = Field(min_length=1)
    direction: RiskDirection


class GeneratedExplanation(BaseModel):
    """Level-specific text plus the claims that make it auditable."""

    level: ExplanationLevel
    text: str = Field(min_length=1)
    claims: list[ExplanationClaim] = Field(min_length=1)


class FidelityViolation(BaseModel):
    """A structured reason an explanation claim cannot be shown."""

    code: str = Field(min_length=1)
    claim_index: int = Field(ge=0)
    message: str = Field(min_length=1)


class FidelityResult(BaseModel):
    """The deterministic check result for every generated claim."""

    passed: bool
    checked_claims: int = Field(ge=0)
    violations: list[FidelityViolation] = Field(default_factory=list)


class ExplanationResponse(BaseModel):
    """Public API response that withholds text after any fidelity failure."""

    request_id: str = Field(min_length=1)
    prediction: PredictionResult
    evidence: ValidatedEvidence | None = None
    fidelity: FidelityResult
    explanation: GeneratedExplanation | None = None
    explanation_status: Literal["verified", "withheld", "unavailable"]
