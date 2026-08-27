from pathlib import Path


def test_streamlit_ui_mentions_educational_limitation_and_verification() -> None:
    source = Path("frontend/streamlit_app.py").read_text(encoding="utf-8")

    assert "Educational demonstration" in source
    assert "Verified against model evidence" in source
