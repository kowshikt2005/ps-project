import httpx
import pytest

from app.core.config import Settings
from app.data.german_credit import DEMO_APPLICANT
from app.main import create_app


@pytest.mark.asyncio
async def test_real_trained_model_request_returns_verified_explanation() -> None:
    transport = httpx.ASGITransport(app=create_app(model_path=Settings.default().model_path))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/explanations",
            json={"features": DEMO_APPLICANT, "level": "novice"},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["prediction"]["risk_label"] in {"lower_risk", "higher_risk"}
    assert body["evidence"]["attributions"]
    assert body["fidelity"]["passed"] is True
    assert body["explanation"]["text"]
