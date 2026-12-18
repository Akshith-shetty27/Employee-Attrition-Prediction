"""Shared configuration and small helpers used across the project.

Keeping paths, feature lists and input limits in one place means the
training code, the prediction code and the Streamlit app can never
silently disagree about them.
"""

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (built from this file's location, so scripts work from any directory)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "employee_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# ---------------------------------------------------------------------------
# Reproducibility and splitting
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2  # 20% of rows are held out and used only once, at the end

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET = "Attrition"
TARGET_MAPPING = {"No": 0, "Yes": 1}

# ---------------------------------------------------------------------------
# Data cleaning: columns that carry no information at all (Phase 1 audit)
# ---------------------------------------------------------------------------
CONSTANT_COLUMNS = ["EmployeeCount", "StandardHours", "Over18"]  # one value only
ID_COLUMNS = ["EmployeeNumber"]  # unique per row, describes nothing

# ---------------------------------------------------------------------------
# Feature selection: columns we keep in the data but exclude from modelling
# ---------------------------------------------------------------------------
EXCLUDED_FEATURES = {
    "DailyRate": "No relationship with attrition or income; undocumented meaning",
    "HourlyRate": "No relationship with attrition or income; undocumented meaning",
    "MonthlyRate": "No relationship with attrition or income; undocumented meaning",
    "Gender": "Protected attribute; excluded for ethical reasons",
    "MaritalStatus": "Protected attribute; excluded for ethical reasons",
    "JobLevel": "Redundant with MonthlyIncome (r = 0.95)",
}

# Columns that hold categories with no natural order -> one-hot encoded.
# Every other feature is numeric (continuous values or ordered 1-4 scales).
CATEGORICAL_COLUMNS = [
    "Department",
    "OverTime",
    "BusinessTravel",
    "EducationField",
    "JobRole",
]

# The 9 features the Streamlit app collects. The deployed model is trained
# on exactly these, so the app never has to invent missing values.
APP_FEATURES = [
    "Age",
    "Department",
    "MonthlyIncome",
    "YearsAtCompany",
    "JobSatisfaction",
    "WorkLifeBalance",
    "PerformanceRating",
    "OverTime",
    "DistanceFromHome",
]

# The fuller feature set, used only as a benchmark to measure how much
# accuracy the 9-feature app model gives up.
BENCHMARK_FEATURES = [
    "Age",
    "BusinessTravel",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobRole",
    "JobSatisfaction",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

FEATURE_SETS = {"app": APP_FEATURES, "benchmark": BENCHMARK_FEATURES}

# ---------------------------------------------------------------------------
# Valid inputs for the app (taken from the ranges seen in the training data)
# ---------------------------------------------------------------------------
VALID_DEPARTMENTS = ["Human Resources", "Research & Development", "Sales"]
VALID_OVERTIME = ["No", "Yes"]

# (min, max) for numeric inputs. Values outside these ranges were never seen
# during training, so a prediction there would be a guess.
NUMERIC_INPUT_RANGES = {
    "Age": (18, 60),
    "MonthlyIncome": (1009, 19999),
    "YearsAtCompany": (0, 40),
    "DistanceFromHome": (1, 29),
}

# Allowed values and their meaning (from the IBM dataset's codebook).
ORDINAL_CHOICES = {
    "JobSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
    # Only 3 and 4 occur in the data, so the model has never seen 1 or 2.
    "PerformanceRating": {3: "Excellent", 4: "Outstanding"},
}

MIN_WORKING_AGE = 14  # YearsAtCompany cannot exceed Age - MIN_WORKING_AGE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_feature_list(feature_set):
    """Return the list of feature names for 'app' or 'benchmark'."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set '{feature_set}'. "
            f"Choose one of: {list(FEATURE_SETS)}"
        )
    return list(FEATURE_SETS[feature_set])


def save_json(data, path):
    """Write a dictionary to a JSON file, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(path):
    """Read a JSON file into a dictionary."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)
