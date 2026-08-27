from app.prediction.service import CreditRiskPredictor
from app.xai.tree_shap import TreeShapExplainer


def test_predictor_returns_probability_for_one_row(trained_artifact_path) -> None:
    predictor = CreditRiskPredictor.from_artifact(trained_artifact_path)

    result = predictor.predict(
        {
            "duration_months": 24,
            "credit_amount": 1500,
            "checking_status": "medium",
            "credit_history": "good",
        }
    )

    assert result.risk_label in {"lower_risk", "higher_risk"}
    assert 0.0 <= result.risk_probability <= 1.0


def test_tree_shap_returns_one_attribution_per_input_feature(trained_artifact_path) -> None:
    predictor = CreditRiskPredictor.from_artifact(trained_artifact_path)
    explainer = TreeShapExplainer(predictor)

    attributions = explainer.explain(
        {
            "duration_months": 24,
            "credit_amount": 1500,
            "checking_status": "medium",
            "credit_history": "good",
        }
    )

    assert {item.feature for item in attributions} == {
        "duration_months",
        "credit_amount",
        "checking_status",
        "credit_history",
    }
