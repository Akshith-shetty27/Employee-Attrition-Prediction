"""Headless tests of the Streamlit app using Streamlit's AppTest.

Run from the project root:
    python -m pytest -q
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def number_input(app, label):
    return next(widget for widget in app.number_input if widget.label == label)


def test_app_starts_without_errors(app):
    assert not app.exception
    assert not app.error
    assert app.title[0].value.endswith("Employee Attrition Prediction")


def test_default_employee_gets_a_prediction(app):
    app.button[0].click().run()
    assert not app.exception
    assert app.success or app.error  # green "NO" or red "YES" result box
    probability = next(m for m in app.metric if m.label == "Attrition probability")
    assert probability.value.endswith("%")


def test_high_risk_employee_is_flagged(app):
    number_input(app, "Age").set_value(24)
    number_input(app, "Monthly income ($)").set_value(2200)
    number_input(app, "Years at company").set_value(1)
    number_input(app, "Distance from home").set_value(22)
    app.selectbox[0].select("Sales")  # Department
    app.selectbox[1].select(1)  # Job satisfaction: 1 - Low
    app.selectbox[2].select(1)  # Work-life balance: 1 - Bad
    app.radio[0].set_value("Yes")  # Overtime
    app.button[0].click().run()
    assert not app.exception
    assert "Attrition: YES" in app.error[0].value


def test_negative_values_show_validation_errors(app):
    number_input(app, "Age").set_value(-5)
    number_input(app, "Monthly income ($)").set_value(-100)
    app.button[0].click().run()
    assert not app.exception
    message = app.error[0].value
    assert "Age cannot be negative" in message
    assert "Monthly income cannot be negative" in message
