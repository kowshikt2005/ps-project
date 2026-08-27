"""Deterministically compare rendered explanation claims to validated evidence."""

from __future__ import annotations

from app.schemas.explanation import (
    FidelityResult,
    FidelityViolation,
    GeneratedExplanation,
    ValidatedEvidence,
)


def verify_fidelity(
    explanation: GeneratedExplanation,
    evidence: ValidatedEvidence,
) -> FidelityResult:
    """Return violations for every claim that disagrees with its evidence record."""

    evidence_by_id = {attribution.evidence_id: attribution for attribution in evidence.attributions}
    violations: list[FidelityViolation] = []
    for index, claim in enumerate(explanation.claims):
        attribution = evidence_by_id.get(claim.evidence_id)
        if attribution is None:
            violations.append(
                FidelityViolation(
                    code="unknown_evidence",
                    claim_index=index,
                    message=f"claim references unknown evidence_id {claim.evidence_id!r}",
                )
            )
            continue
        if claim.feature != attribution.feature:
            violations.append(
                FidelityViolation(
                    code="feature_mismatch",
                    claim_index=index,
                    message="claim feature differs from its evidence feature",
                )
            )
        if claim.display_value != attribution.display_value:
            violations.append(
                FidelityViolation(
                    code="value_mismatch",
                    claim_index=index,
                    message="claim value differs from its evidence value",
                )
            )
        if claim.direction != attribution.direction:
            violations.append(
                FidelityViolation(
                    code="direction_mismatch",
                    claim_index=index,
                    message="claim direction differs from its evidence direction",
                )
            )
    return FidelityResult(
        passed=not violations and bool(explanation.claims),
        checked_claims=len(explanation.claims),
        violations=violations,
    )
