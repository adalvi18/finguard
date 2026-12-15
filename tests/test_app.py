"""Run the Streamlit demo headless and drive it like a user."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def at():
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return app


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def test_renders_all_tabs(at):
    assert len(at.tabs) == 3
    assert metric(at, "Frauds caught") == "56 of 75"  # deployed setting matches the report


def test_lower_threshold_catches_more(at):
    at.slider[0].set_value(0.05).run()
    assert not at.exception
    caught = int(metric(at, "Frauds caught").split()[0])
    assert caught > 56


def test_tax_presets(at):
    at.session_state["preset"] = "Home owner · ₹20L"
    for key, val in {"tax_salary": 2_000_000, "tax_age": 34, "tax_sec_80c": 100_000,
                     "tax_home_loan": 200_000, "tax_health_self": 25_000,
                     "tax_health_parents": 50_000, "tax_parents_senior": True,
                     "tax_hra": 250_000, "tax_lock_in": 40}.items():
        at.session_state[key] = val
    at.run()
    assert not at.exception
    assert any("old regime" in m.value for m in at.markdown)
    assert metric(at, "Tax you pay") == "₹1,87,200"


def test_low_salary_needs_no_investment(at):
    at.session_state["tax_salary"] = 900_000
    at.run()
    assert metric(at, "Tax you pay") == "₹0"
    assert any("No tax-saving investment needed" in s.value for s in at.success)
