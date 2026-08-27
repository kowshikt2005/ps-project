from app.explanations.generator import DeterministicExplanationGenerator
from app.schemas.explanation import ExplanationLevel


def test_levels_render_same_evidence_with_different_detail(validated_evidence) -> None:
    generator = DeterministicExplanationGenerator()

    novice = generator.generate(validated_evidence, ExplanationLevel.NOVICE)
    expert = generator.generate(validated_evidence, ExplanationLevel.EXPERT)

    assert novice.claims[0].evidence_id == expert.claims[0].evidence_id
    assert "SHAP" not in novice.text
    assert "SHAP" in expert.text
