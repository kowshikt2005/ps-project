from app.fidelity.verifier import verify_fidelity
from app.schemas.explanation import ExplanationClaim, GeneratedExplanation


def test_verifier_rejects_claim_with_wrong_direction(validated_evidence) -> None:
    source = validated_evidence.attributions[0]
    wrong_direction = "decreases_risk" if source.direction == "increases_risk" else "increases_risk"
    wrong = GeneratedExplanation(
        level="novice",
        text="Incorrect claim",
        claims=[
            ExplanationClaim(
                text="Incorrect claim",
                evidence_id=source.evidence_id,
                feature=source.feature,
                display_value=source.display_value,
                direction=wrong_direction,
            )
        ],
    )

    result = verify_fidelity(wrong, validated_evidence)

    assert result.passed is False
    assert result.violations[0].code == "direction_mismatch"
