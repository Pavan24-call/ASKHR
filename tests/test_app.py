"""Streamlit UI smoke tests using Streamlit's headless AppTest runner."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def env(monkeypatch, settings):
    monkeypatch.setenv("ASKHR_POLICY_DIR", str(settings.policy_dir))
    monkeypatch.setenv("ASKHR_INDEX_DIR", str(settings.index_dir))
    monkeypatch.setenv("ASKHR_LLM_PROVIDER", "offline")
    monkeypatch.setenv("ASKHR_EMBEDDING_PROVIDER", "hashing")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_app_renders(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.header[0].value == "HR Policy Assistant"
    assert len(at.sidebar.radio) == 1 and len(at.sidebar.slider) == 1


def test_app_answers_question_with_sources(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("Which form is needed for international travel approval?").run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "Form T-12" in texts
    assert any("travel_expense_policy.pdf" in e.label for e in at.expander)


def test_app_declines_out_of_scope(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("What is the dress code?").run()
    assert not at.exception
    assert any("couldn't find" in m.value for m in at.markdown)
    assert not at.expander
