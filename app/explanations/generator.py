"""Render the same validated evidence at novice, intermediate, and expert levels."""

from __future__ import annotations

from typing import Protocol

from app.data.german_credit import FEATURE_LABELS
from app.schemas.explanation import (
    ExplanationClaim,
    ExplanationLevel,
    FeatureAttribution,
    GeneratedExplanation,
    ValidatedEvidence,
)

MAX_EXPLAINED_FEATURES = 3


class ExplanationGenerator(Protocol):
    """Future deterministic or LLM renderers must consume only validated evidence."""

    def generate(
        self,
        evidence: ValidatedEvidence,
        level: ExplanationLevel,
    ) -> GeneratedExplanation:
        """Render an auditable explanation from canonical evidence."""


class DeterministicExplanationGenerator:
    """A local template renderer that makes no claims beyond the evidence package."""

    def generate(
        self,
        evidence: ValidatedEvidence,
        level: ExplanationLevel,
    ) -> GeneratedExplanation:
        """Create level-specific wording while preserving identical evidence references."""

        selected = evidence.attributions[:MAX_EXPLAINED_FEATURES]
        claims = [
            self._claim_for(attribution, rank=index, level=level)
            for index, attribution in enumerate(selected, start=1)
        ]
        introductory_text = self._introduction(evidence, level)
        claim_text = " ".join(claim.text for claim in claims)
        return GeneratedExplanation(
            level=level,
            text=f"{introductory_text} {claim_text}",
            claims=claims,
        )

    @staticmethod
    def _introduction(evidence: ValidatedEvidence, level: ExplanationLevel) -> str:
        probability = f"{evidence.prediction.risk_probability:.0%}"
        model_label = evidence.prediction.risk_label.replace("_", " ")
        if level is ExplanationLevel.NOVICE:
            return (
                f"This educational model estimated {model_label} ({probability} probability). "
                "The points below describe this model, not a real lending decision."
            )
        if level is ExplanationLevel.INTERMEDIATE:
            return (
                f"This educational model returned {model_label} with {probability} higher-risk "
                "probability. The ranked factors below show how each input moved "
                "the model estimate."
            )
        return (
            f"Model output: {model_label}; class-1 probability: {probability}. "
            "The ranked signed contributions below are TreeSHAP evidence for this model, "
            "not causal proof."
        )

    @staticmethod
    def _claim_for(
        attribution: FeatureAttribution,
        rank: int,
        level: ExplanationLevel,
    ) -> ExplanationClaim:
        feature_label = FEATURE_LABELS.get(
            attribution.feature, attribution.feature.replace("_", " ")
        )
        direction_words = (
            "increased this model's risk estimate"
            if attribution.direction == "increases_risk"
            else "decreased this model's risk estimate"
        )
        if level is ExplanationLevel.NOVICE:
            text = f"{feature_label} ({attribution.display_value}) {direction_words}."
        elif level is ExplanationLevel.INTERMEDIATE:
            text = (
                f"Rank {rank}: {feature_label} was {attribution.display_value}, which "
                f"{direction_words}."
            )
        else:
            text = (
                f"TreeSHAP rank {rank}: {feature_label}={attribution.display_value} had signed "
                f"contribution {attribution.contribution:+.4f}, which {direction_words}."
            )
        return ExplanationClaim(
            text=text,
            evidence_id=attribution.evidence_id,
            feature=attribution.feature,
            display_value=attribution.display_value,
            direction=attribution.direction,
        )
