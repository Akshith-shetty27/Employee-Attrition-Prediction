"""Tests for input validation, model loading and prediction.

Run from the project root:
    python -m pytest -q
"""

import json

import pytest

from src.predict import (
    InvalidInputError,
    ModelLoadError,
    load_model,
    predict_attrition,
    validate_employee,
)
from src.utils import APP_FEATURES, METADATA_PATH

VALID_EMPLOYEE = {
    "Age": 35,
    "Department": "Sales",
    "MonthlyIncome": 5000,
    "YearsAtCompany": 5,
    "JobSatisfaction": 3,
    "WorkLifeBalance": 3,
    "PerformanceRating": 3,
    "OverTime": "No",
    "DistanceFromHome": 10,
}


def employee(**changes):
    """A copy of the valid employee with some fields changed."""
    return {**VALID_EMPLOYEE, **changes}


@pytest.fixture(scope="module")
def trained():
    """Load the real saved model once for all prediction tests."""
    return load_model()


# ---------------------------------------------------------------------------
# Valid input
# ---------------------------------------------------------------------------
def test_valid_employee_passes_and_keeps_feature_order():
    clean = validate_employee(VALID_EMPLOYEE)
    assert list(clean) == APP_FEATURES


def test_text_inputs_are_normalised():
    clean = validate_employee(
        employee(Department="  sales ", OverTime="yes", JobSatisfaction="4",
                 Age="40", MonthlyIncome="6500.50")
    )
    assert clean["Department"] == "Sales"
    assert clean["OverTime"] == "Yes"
    assert clean["JobSatisfaction"] == 4
    assert clean["Age"] == 40
    assert clean["MonthlyIncome"] == 6500.5


def test_boundary_values_are_accepted():
    validate_employee(employee(Age=18, YearsAtCompany=0, MonthlyIncome=1009,
                               DistanceFromHome=1))
    validate_employee(employee(Age=60, YearsAtCompany=40, MonthlyIncome=19999,
                               DistanceFromHome=29))


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changes, expected_text",
    [
        ({"Age": -5}, "Age cannot be negative"),
        ({"MonthlyIncome": -100}, "Monthly income cannot be negative"),
        ({"Age": 75}, "Age must be between 18 and 60"),
        ({"MonthlyIncome": 50000}, "Monthly income must be between"),
        ({"Age": "thirty"}, "Age must be a number"),
        ({"Age": 30.5}, "Age must be a whole number"),
        ({"Age": True}, "Age must be a number, not True"),
        ({"MonthlyIncome": float("nan")}, "must be a finite number"),
        ({"Department": "Marketing"}, "Department 'Marketing' is not valid"),
        ({"OverTime": "maybe"}, "Overtime 'maybe' is not valid"),
        ({"JobSatisfaction": 7}, "Job satisfaction must be one of"),
        ({"WorkLifeBalance": 2.5}, "Work-life balance must be one of"),
        ({"PerformanceRating": 1}, "Performance rating must be one of"),
        ({"Age": 20, "YearsAtCompany": 10}, "too high for age 20"),
    ],
)
def test_invalid_values_are_rejected_with_clear_messages(changes, expected_text):
    with pytest.raises(InvalidInputError) as error:
        validate_employee(employee(**changes))
    assert any(expected_text in message for message in error.value.errors)


def test_missing_fields_are_listed():
    incomplete = {k: v for k, v in VALID_EMPLOYEE.items() if k != "Age"}
    incomplete["Department"] = ""
    with pytest.raises(InvalidInputError) as error:
        validate_employee(incomplete)
    assert "Age" in error.value.errors[0]
    assert "Department" in error.value.errors[0]


def test_all_problems_reported_together():
    with pytest.raises(InvalidInputError) as error:
        validate_employee(employee(Age=-1, Department="IT", OverTime="?"))
    assert len(error.value.errors) == 3


def test_non_dict_input_rejected():
    with pytest.raises(InvalidInputError):
        validate_employee(["Sales", 35])


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def test_missing_model_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train_model"):
        load_model(model_path=tmp_path / "missing.joblib")


def test_corrupt_model_file_raises_model_load_error(tmp_path):
    broken = tmp_path / "broken.joblib"
    broken.write_text("this is not a model")
    with pytest.raises(ModelLoadError, match="Could not load the model"):
        load_model(model_path=broken)


def test_metadata_with_wrong_features_is_rejected(tmp_path):
    metadata = json.loads(METADATA_PATH.read_text())
    metadata["features"] = ["Age"]
    bad_metadata = tmp_path / "metadata.json"
    bad_metadata.write_text(json.dumps(metadata))
    with pytest.raises(ModelLoadError, match="different features"):
        load_model(metadata_path=bad_metadata)


# ---------------------------------------------------------------------------
# Prediction with the real saved model
# ---------------------------------------------------------------------------
def test_prediction_output_format(trained):
    model, metadata = trained
    result = predict_attrition(VALID_EMPLOYEE, model, metadata)
    assert result["prediction"] in {"Yes", "No"}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["threshold"] == metadata["decision_threshold"]
    expected = "Yes" if result["probability"] >= result["threshold"] else "No"
    assert result["prediction"] == expected


def test_riskier_profile_gets_higher_probability(trained):
    model, metadata = trained
    low = predict_attrition(
        employee(Age=45, Department="Research & Development", MonthlyIncome=12000,
                 YearsAtCompany=15, JobSatisfaction=4, OverTime="No",
                 DistanceFromHome=2),
        model, metadata,
    )
    high = predict_attrition(
        employee(Age=24, MonthlyIncome=2200, YearsAtCompany=1, JobSatisfaction=1,
                 WorkLifeBalance=1, OverTime="Yes", DistanceFromHome=22),
        model, metadata,
    )
    assert high["probability"] > low["probability"]
    assert high["prediction"] == "Yes"
    assert low["prediction"] == "No"


def test_same_input_gives_same_prediction(trained):
    model, metadata = trained
    first = predict_attrition(VALID_EMPLOYEE, model, metadata)
    second = predict_attrition(dict(VALID_EMPLOYEE), model, metadata)
    assert first["probability"] == second["probability"]


def test_invalid_input_never_reaches_the_model(trained):
    model, metadata = trained
    with pytest.raises(InvalidInputError):
        predict_attrition(employee(Department="Marketing"), model, metadata)
