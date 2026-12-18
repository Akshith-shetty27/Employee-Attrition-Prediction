"""Data loading, cleaning, splitting and the preprocessing transformer.

Order of operations (this order is what prevents data leakage):
    1. load_raw_data      read the CSV and check the expected columns exist
    2. clean_data         fix whitespace, drop duplicates and useless columns
    3. split_features_target   pick a feature set, encode Attrition as 0/1
    4. split_train_test   stratified split BEFORE any statistic is learned
    5. build_preprocessor returns an UNFITTED transformer; it is fitted later,
                          inside the model pipeline, on training data only

Run this file directly to check everything works:
    python -m src.preprocessing
"""

import logging

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils import (
    CATEGORICAL_COLUMNS,
    CONSTANT_COLUMNS,
    DATA_PATH,
    FEATURE_SETS,
    ID_COLUMNS,
    RANDOM_STATE,
    TARGET,
    TARGET_MAPPING,
    TEST_SIZE,
    get_feature_list,
)

logger = logging.getLogger(__name__)


def load_raw_data(path=DATA_PATH):
    """Read the employee CSV and check that every needed column is present."""
    try:
        # utf-8-sig removes the invisible BOM at the start of this file.
        df = pd.read_csv(path, encoding="utf-8-sig")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download the IBM HR Analytics "
            "Employee Attrition dataset and save it as data/employee_data.csv."
        ) from None

    needed = {TARGET, *FEATURE_SETS["benchmark"], *FEATURE_SETS["app"]}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    logger.info("Loaded %d rows x %d columns from %s", *df.shape, path)
    return df


def clean_data(df):
    """Return a cleaned copy of the raw data.

    - strips stray spaces from column names and text values
    - removes rows without a valid Attrition label
    - removes exact duplicate rows
    - drops columns that carry no information (constant values and IDs)
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    text_columns = [
        c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
    ]
    for column in text_columns:
        df[column] = df[column].str.strip()

    # A row is unusable for training if we do not know whether the person left.
    valid_target = df[TARGET].isin(TARGET_MAPPING.keys())
    invalid_count = int((~valid_target).sum())
    if invalid_count:
        logger.warning(
            "Dropping %d rows with missing/invalid %s", invalid_count, TARGET
        )
    df = df[valid_target]

    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d duplicate rows", before - len(df))

    useless = [c for c in CONSTANT_COLUMNS + ID_COLUMNS if c in df.columns]
    df = df.drop(columns=useless)
    logger.info("Dropped columns with no information: %s", useless)

    return df.reset_index(drop=True)


def split_features_target(df, feature_set="app"):
    """Select the features for 'app' or 'benchmark' and encode the target as 0/1."""
    features = get_feature_list(feature_set)
    X = df[features].copy()
    y = df[TARGET].map(TARGET_MAPPING).astype(int)
    return X, y


def split_train_test(X, y):
    """Stratified split: train and test keep the same share of leavers."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def get_feature_groups(features):
    """Split a feature list into (numeric, categorical) column names."""
    categorical = [c for c in features if c in CATEGORICAL_COLUMNS]
    numeric = [c for c in features if c not in CATEGORICAL_COLUMNS]
    return numeric, categorical


def build_preprocessor(feature_set="app"):
    """Return an UNFITTED ColumnTransformer for the chosen feature set.

    Numeric columns:     fill missing with the median, then standardise
                         (mean 0, std 1) so Logistic Regression treats them fairly.
    Categorical columns: fill missing with the most frequent value, then one-hot
                         encode. Unknown categories become all zeros instead of
                         crashing; the app also validates inputs beforehand.

    The 1-4 satisfaction scales stay numeric because their order is meaningful.
    """
    numeric, categorical = get_feature_groups(get_feature_list(feature_set))

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        verbose_feature_names_out=False,  # keep names like "OverTime_Yes"
    )


def load_and_split(feature_set="app", path=DATA_PATH):
    """Convenience wrapper: load -> clean -> select features -> stratified split."""
    df = clean_data(load_raw_data(path))
    X, y = split_features_target(df, feature_set)
    return split_train_test(X, y)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    for name in FEATURE_SETS:
        X_train, X_test, y_train, y_test = load_and_split(name)

        preprocessor = build_preprocessor(name)
        X_train_t = preprocessor.fit_transform(X_train)  # learn from train only
        X_test_t = preprocessor.transform(X_test)  # reuse what was learned

        print(f"\n=== Feature set: {name} ({X_train.shape[1]} raw features) ===")
        print(f"Train: {X_train.shape[0]} rows, attrition rate {y_train.mean():.2%}")
        print(f"Test:  {X_test.shape[0]} rows, attrition rate {y_test.mean():.2%}")
        print(f"After preprocessing: train {X_train_t.shape}, test {X_test_t.shape}")
        print("Model input columns:", list(preprocessor.get_feature_names_out()))
