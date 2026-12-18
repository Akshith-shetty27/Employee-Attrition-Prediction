"""Load the trained model and predict attrition for one employee.

The Streamlit app and the tests both use this module, so validation and
prediction logic exist in exactly one place.

Usage:
    from src.predict import load_model, predict_attrition

    model, metadata = load_model()
    result = predict_attrition({"Age": 30, "Department": "Sales", ...},
                               model, metadata)
    # {"prediction": "Yes", "probability": 0.42, "threshold": 0.13, ...}

Run this file for a quick demo:
    python -m src.predict
"""

import math

import joblib
import pandas as pd

from src.utils import (
    APP_FEATURES,
    METADATA_PATH,
    MIN_WORKING_AGE,
    MODEL_PATH,
    NUMERIC_INPUT_RANGES,
    ORDINAL_CHOICES,
    VALID_DEPARTMENTS,
    VALID_OVERTIME,
    load_json,
)

# Numeric inputs that must be whole numbers (income may have cents)
WHOLE_NUMBER_FIELDS = {"Age", "YearsAtCompany", "DistanceFromHome"}

FIELD_NAMES = {
    "Age": "Age",
    "Department": "Department",
    "MonthlyIncome": "Monthly income",
    "YearsAtCompany": "Years at company",
    "JobSatisfaction": "Job satisfaction",
    "WorkLifeBalance": "Work-life balance",
    "PerformanceRating": "Performance rating",
    "OverTime": "Overtime",
    "DistanceFromHome": "Distance from home",
}


class InvalidInputError(ValueError):
    """Raised when employee data fails validation. `errors` lists every problem."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("Invalid employee data: " + "; ".join(self.errors))


class ModelLoadError(RuntimeError):
    """Raised when the saved model or its metadata cannot be used."""


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    """Load the saved pipeline and its metadata, with clear error messages."""
    for path in (model_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}. "
                "Train the model first with `python -m src.train_model`."
            )

    try:
        model = joblib.load(model_path)
    except Exception as error:  # corrupt file, wrong library version, etc.
        raise ModelLoadError(
            f"Could not load the model from {model_path}: {error}. "
            "Retrain it with `python -m src.train_model`, and check that the "
            "installed packages match requirements.txt."
        ) from error

    try:
        metadata = load_json(metadata_path)
        threshold = float(metadata["decision_threshold"])
        features = metadata["features"]
    except (ValueError, KeyError, TypeError) as error:
        raise ModelLoadError(
            f"Model metadata in {metadata_path} is missing or damaged: {error}"
        ) from error

    if not hasattr(model, "predict_proba"):
        raise ModelLoadError("The saved object is not a probability classifier.")
    if not 0 < threshold < 1:
        raise ModelLoadError(f"Invalid decision threshold in metadata: {threshold}")
    if features != APP_FEATURES:
        raise ModelLoadError(
            "The saved model was trained on different features than the app "
            f"collects ({features}). Retrain with `python -m src.train_model`."
        )
    return model, metadata


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _to_number(value, field, errors):
    """Convert value to a finite float, or record an error and return None."""
    label = FIELD_NAMES[field]
    if isinstance(value, bool):  # True/False would silently become 1/0
        errors.append(f"{label} must be a number, not {value}.")
        return None
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        errors.append(f"{label} must be a number (got '{value}').")
        return None
    if not math.isfinite(number):
        errors.append(f"{label} must be a finite number.")
        return None
    return number


def _validate_numeric(field, value, errors):
    label = FIELD_NAMES[field]
    number = _to_number(value, field, errors)
    if number is None:
        return None
    if number < 0:
        errors.append(f"{label} cannot be negative (got {number:g}).")
        return None
    if field in WHOLE_NUMBER_FIELDS and not number.is_integer():
        errors.append(f"{label} must be a whole number (got {number:g}).")
        return None

    low, high = NUMERIC_INPUT_RANGES[field]
    if not low <= number <= high:
        errors.append(
            f"{label} must be between {low:,} and {high:,} (got {number:,g}). "
            "The model was trained only on this range."
        )
        return None
    return int(number) if field in WHOLE_NUMBER_FIELDS else number


def _validate_choice(field, value, allowed, errors):
    """Match text case-insensitively against the allowed values."""
    label = FIELD_NAMES[field]
    if isinstance(value, bool) and field == "OverTime":
        return "Yes" if value else "No"
    text = str(value).strip().lower() if value is not None else ""
    for option in allowed:
        if text == option.lower():
            return option
    errors.append(
        f"{label} '{value}' is not valid. Choose one of: {', '.join(allowed)}."
    )
    return None


def _validate_ordinal(field, value, errors):
    label = FIELD_NAMES[field]
    allowed = ORDINAL_CHOICES[field]
    number = _to_number(value, field, errors)
    if number is None:
        return None
    if not number.is_integer() or int(number) not in allowed:
        options = ", ".join(f"{k} ({v})" for k, v in allowed.items())
        errors.append(f"{label} must be one of {options} (got {value}).")
        return None
    return int(number)


def validate_employee(raw):
    """Check and clean one employee's data.

    Returns a dict with exactly APP_FEATURES, in canonical form (for example
    "sales" -> "Sales", "4" -> 4). Raises InvalidInputError listing EVERY
    problem at once, so the user can fix them all in one go.
    """
    if not isinstance(raw, dict):
        raise InvalidInputError(["Employee data must be a dictionary of fields."])

    missing = [f for f in APP_FEATURES if raw.get(f) is None or raw.get(f) == ""]
    if missing:
        raise InvalidInputError(
            [f"Missing value for: {', '.join(FIELD_NAMES[f] for f in missing)}."]
        )

    errors = []
    clean = {}
    for field in NUMERIC_INPUT_RANGES:
        clean[field] = _validate_numeric(field, raw[field], errors)
    for field in ORDINAL_CHOICES:
        clean[field] = _validate_ordinal(field, raw[field], errors)
    clean["Department"] = _validate_choice(
        "Department", raw["Department"], VALID_DEPARTMENTS, errors
    )
    clean["OverTime"] = _validate_choice(
        "OverTime", raw["OverTime"], VALID_OVERTIME, errors
    )

    # Consistency check: nobody starts working before MIN_WORKING_AGE
    age, years = clean["Age"], clean["YearsAtCompany"]
    if age is not None and years is not None and years > age - MIN_WORKING_AGE:
        errors.append(
            f"Years at company ({years}) is too high for age {age}: "
            f"it can be at most {age - MIN_WORKING_AGE}."
        )

    if errors:
        raise InvalidInputError(errors)
    return {field: clean[field] for field in APP_FEATURES}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_attrition(raw, model, metadata):
    """Validate one employee and return the prediction and probability."""
    employee = validate_employee(raw)
    # One-row DataFrame with the exact training column names and order; the
    # saved pipeline does all encoding and scaling itself.
    row = pd.DataFrame([employee], columns=APP_FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    threshold = float(metadata["decision_threshold"])
    return {
        "prediction": "Yes" if probability >= threshold else "No",
        "probability": probability,
        "threshold": threshold,
        "employee": employee,
    }


if __name__ == "__main__":
    loaded_model, loaded_metadata = load_model()
    examples = {
        "High-risk profile": {
            "Age": 24, "Department": "Sales", "MonthlyIncome": 2200,
            "YearsAtCompany": 1, "JobSatisfaction": 1, "WorkLifeBalance": 1,
            "PerformanceRating": 3, "OverTime": "Yes", "DistanceFromHome": 22,
        },
        "Low-risk profile": {
            "Age": 45, "Department": "Research & Development",
            "MonthlyIncome": 12000, "YearsAtCompany": 15, "JobSatisfaction": 4,
            "WorkLifeBalance": 3, "PerformanceRating": 3, "OverTime": "No",
            "DistanceFromHome": 2,
        },
        "Invalid input": {
            "Age": -5, "Department": "Marketing", "MonthlyIncome": "abc",
            "YearsAtCompany": 3, "JobSatisfaction": 7, "WorkLifeBalance": 2,
            "PerformanceRating": 3, "OverTime": "maybe", "DistanceFromHome": 4,
        },
    }
    for name, data in examples.items():
        try:
            result = predict_attrition(data, loaded_model, loaded_metadata)
            print(f"{name}: attrition = {result['prediction']}, "
                  f"probability = {result['probability']:.1%}")
        except InvalidInputError as error:
            print(f"{name}: rejected")
            for message in error.errors:
                print(f"  - {message}")
