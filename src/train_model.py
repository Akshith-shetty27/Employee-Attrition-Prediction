"""Train, tune and compare models with cross-validation, then save them.

All decisions use the TRAINING set only (5-fold stratified cross-validation).
The test set is untouched here; evaluate_model.py scores it once at the end.

Four steps per model:
  1. Hyperparameters + imbalance strategy (SMOTE vs class_weight="balanced")
     are chosen by GridSearchCV on ROC-AUC: how well the model RANKS leavers
     above stayers, independent of any cut-off.
  2. Probabilities are calibrated (Platt / sigmoid scaling). Class weighting
     and SMOTE push raw scores upward; calibration maps them back to
     realistic probabilities without changing the order of employees.
  3. The decision threshold is tuned on out-of-fold calibrated probabilities
     to maximise F2, a score that weighs recall twice as much as precision.
  4. The deployed app model is picked with the one-standard-error rule.

Run:
    python -m src.train_model
"""

import logging
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from src.preprocessing import build_preprocessor, load_and_split
from src.utils import (
    FEATURE_SETS,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    get_feature_list,
    save_json,
)

logger = logging.getLogger(__name__)

CV_FOLDS = 5
TUNING_METRIC = "roc_auc"  # used to pick hyperparameters
THRESHOLD_BETA = 2  # F2: recall counts twice as much as precision
CALIBRATION_METHOD = "sigmoid"  # Platt scaling: 2 parameters, safe on small data
CANDIDATE_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

# Model type -> (estimator, hyperparameters to search).
# Listed from simplest to most complex; the order matters for model selection.
MODEL_CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=5000),
        # alpha = regularisation strength: larger alpha = simpler model
        # (scikit-learn 1.10 replaced C with alpha = 1 / C)
        {"classifier__alpha": [1000, 100, 10, 1, 0.1]},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        {
            "classifier__max_depth": [4, 8, None],  # None = grow fully
            "classifier__min_samples_leaf": [1, 5, 10],
            "classifier__max_features": ["sqrt", 0.5],
        },
    ),
}


def make_cv():
    """The same 5 stratified folds for every step, so results are comparable."""
    return StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def build_pipeline(feature_set, classifier):
    """Preprocessing -> optional resampling -> classifier, as one object.

    imblearn's Pipeline applies SMOTE only while fitting, so validation folds
    (and later the test set and the app) always see real data only.
    """
    return Pipeline([
        ("preprocessor", build_preprocessor(feature_set)),
        ("resampler", "passthrough"),  # replaced by SMOTE in half of the grid
        ("classifier", classifier),
    ])


def build_param_grid(model_params):
    """Search the same hyperparameters under both imbalance strategies."""
    return [
        {
            "resampler": [SMOTE(random_state=RANDOM_STATE)],
            "classifier__class_weight": [None],
            **model_params,
        },
        {
            "resampler": ["passthrough"],
            "classifier__class_weight": ["balanced"],
            **model_params,
        },
    ]


def strategy_of(params):
    """Name the imbalance strategy used by one grid-search candidate."""
    if params["resampler"] == "passthrough":
        return "class_weight=balanced"
    return "SMOTE"


def tune_hyperparameters(feature_set, model_name, X_train, y_train):
    """Step 1: GridSearchCV over hyperparameters and imbalance strategy."""
    estimator, model_params = MODEL_CANDIDATES[model_name]
    search = GridSearchCV(
        build_pipeline(feature_set, estimator),
        build_param_grid(model_params),
        scoring=TUNING_METRIC,
        cv=make_cv(),
        return_train_score=True,  # lets us spot overfitting
        n_jobs=-1,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    logger.info(
        "%s / %s: %d candidates x %d folds in %.0fs",
        feature_set, model_name, len(search.cv_results_["params"]), CV_FOLDS,
        time.perf_counter() - start,
    )
    return search


def classification_scores(y_true, y_prob, threshold):
    """All evaluation metrics for probabilities cut at one threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "f2": fbeta_score(y_true, y_pred, beta=THRESHOLD_BETA),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def calibrate(pipeline):
    """Step 2: wrap a pipeline so its probabilities are calibrated.

    The calibrator is learned from out-of-fold predictions on the training
    set. ensemble=False keeps ONE pipeline (fitted on all training rows)
    plus one sigmoid mapping, so the order of employees never changes.
    """
    return CalibratedClassifierCV(
        pipeline, method=CALIBRATION_METHOD, cv=make_cv(), ensemble=False
    )


def oof_probabilities(model, X_train, y_train):
    """Out-of-fold probabilities of leaving for every training row.

    cross_val_predict refits the model on 4 folds and predicts the 5th, so
    each row is scored by a model that never saw it.
    """
    return cross_val_predict(
        model, X_train, y_train, cv=make_cv(), method="predict_proba", n_jobs=-1
    )[:, 1]


def tune_threshold(oof_prob, X_train, y_train):
    """Step 3: pick the probability cut-off that maximises F2.

    Choosing the threshold on out-of-fold probabilities is honest; choosing
    it on the test set would not be.
    """
    y_true = y_train.to_numpy()
    f2_by_threshold = [
        fbeta_score(y_true, (oof_prob >= t).astype(int), beta=THRESHOLD_BETA)
        for t in CANDIDATE_THRESHOLDS
    ]
    threshold = float(CANDIDATE_THRESHOLDS[int(np.argmax(f2_by_threshold))])

    # Per-fold F2 at the chosen threshold, to measure how stable it is
    fold_f2 = [
        fbeta_score(
            y_true[val_idx], (oof_prob[val_idx] >= threshold).astype(int),
            beta=THRESHOLD_BETA,
        )
        for _, val_idx in make_cv().split(X_train, y_train)
    ]
    return {
        "threshold": threshold,
        "oof_scores": {
            name: round(float(value), 4)
            for name, value in classification_scores(
                y_true, oof_prob, threshold
            ).items()
        },
        "oof_scores_at_0.5": {
            name: round(float(value), 4)
            for name, value in classification_scores(y_true, oof_prob, 0.5).items()
        },
        "fold_f2_mean": round(float(np.mean(fold_f2)), 4),
        "fold_f2_std": round(float(np.std(fold_f2)), 4),
        "oof_brier": round(float(brier_score_loss(y_true, oof_prob)), 4),
    }


def summarise_search(search):
    """JSON-friendly summary of the hyperparameter search."""
    results = search.cv_results_
    best = search.best_index_

    best_auc_by_strategy = {}
    for index, params in enumerate(results["params"]):
        name = strategy_of(params)
        score = float(results["mean_test_score"][index])
        best_auc_by_strategy[name] = max(best_auc_by_strategy.get(name, 0), score)

    return {
        "imbalance_strategy": strategy_of(search.best_params_),
        "best_params": {
            key.replace("classifier__", ""): value
            for key, value in search.best_params_.items()
            if key not in ("resampler", "classifier__class_weight")
        },
        "cv_roc_auc": round(float(results["mean_test_score"][best]), 4),
        "cv_roc_auc_std": round(float(results["std_test_score"][best]), 4),
        "train_roc_auc": round(float(results["mean_train_score"][best]), 4),
        "cv_roc_auc_by_strategy": {
            name: round(score, 4) for name, score in best_auc_by_strategy.items()
        },
    }


def select_model(results):
    """Step 3: the one-standard-error rule.

    Take the best mean CV F2. Any model whose score is within one standard
    error of it is statistically indistinguishable, so prefer the simplest
    of those (MODEL_CANDIDATES is ordered simplest first).
    """
    best_name = max(results, key=lambda name: results[name]["fold_f2_mean"])
    best = results[best_name]
    standard_error = best["fold_f2_std"] / np.sqrt(CV_FOLDS)
    cutoff = best["fold_f2_mean"] - standard_error

    for name in MODEL_CANDIDATES:  # simplest first
        if results[name]["fold_f2_mean"] >= cutoff:
            return name, round(float(cutoff), 4)
    return best_name, round(float(cutoff), 4)


def train_all():
    """Tune every model on every feature set, save them, pick the app model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for feature_set in FEATURE_SETS:
        # The test split is deliberately ignored here (the "_" variables).
        X_train, _, y_train, _ = load_and_split(feature_set)
        summary[feature_set] = {}

        for model_name in MODEL_CANDIDATES:
            search = tune_hyperparameters(feature_set, model_name, X_train, y_train)

            # Brier score before calibration, for the before/after comparison
            raw_prob = oof_probabilities(search.best_estimator_, X_train, y_train)
            # clone() = same settings, unfitted; avoids storing a second fitted copy
            model = calibrate(clone(search.best_estimator_))
            threshold_info = tune_threshold(
                oof_probabilities(model, X_train, y_train), X_train, y_train
            )
            model.fit(X_train, y_train)  # final fit on all training rows

            path = MODELS_DIR / f"{feature_set}_{model_name}.joblib"
            joblib.dump(model, path)
            summary[feature_set][model_name] = {
                **summarise_search(search),
                **threshold_info,
                "oof_brier_uncalibrated": round(
                    float(brier_score_loss(y_train, raw_prob)), 4
                ),
                "model_file": path.name,
            }

    selected, f2_cutoff = select_model(summary["app"])
    joblib.dump(
        joblib.load(MODELS_DIR / summary["app"][selected]["model_file"]), MODEL_PATH
    )

    metadata = {
        "selected_model": selected,
        "selection_rule": "one-standard-error rule on cross-validated F2",
        "calibration": f"{CALIBRATION_METHOD} (Platt scaling), {CV_FOLDS}-fold, "
        "ensemble=False",
        "selection_f2_cutoff": f2_cutoff,
        "feature_set": "app",
        "features": get_feature_list("app"),
        "decision_threshold": summary["app"][selected]["threshold"],
        "cv_folds": CV_FOLDS,
        "train_rows": int(len(y_train)),
        "train_attrition_rate": round(float(y_train.mean()), 4),
        "random_state": RANDOM_STATE,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "cv_results": summary,
    }
    save_json(metadata, METADATA_PATH)
    logger.info("Saved %s (%s) and %s", MODEL_PATH.name, selected, METADATA_PATH.name)
    return metadata


def print_comparison(metadata):
    """Print the cross-validation comparison tables."""
    metrics = ["accuracy", "precision", "recall", "f1", "f2", "roc_auc"]
    print("\nOut-of-fold results on the TRAINING set at each model's tuned threshold")
    header = f"{'set':<10}{'model':<21}{'threshold':>10}" + "".join(
        f"{m:>10}" for m in metrics
    ) + f"{'fold F2':>16}"
    print(header)
    print("-" * len(header))
    for feature_set, models in metadata["cv_results"].items():
        for name, result in models.items():
            scores = "".join(f"{result['oof_scores'][m]:>10.3f}" for m in metrics)
            print(
                f"{feature_set:<10}{name:<21}{result['threshold']:>10.2f}{scores}"
                f"{result['fold_f2_mean']:>9.3f}+/-{result['fold_f2_std']:.3f}"
            )

    print("\nSame models at the default 0.5 threshold (for comparison)")
    for feature_set, models in metadata["cv_results"].items():
        for name, result in models.items():
            at_half = result["oof_scores_at_0.5"]
            print(
                f"  {feature_set:<10}{name:<21} recall {at_half['recall']:.3f}  "
                f"precision {at_half['precision']:.3f}  f2 {at_half['f2']:.3f}"
            )

    print("\nProbability quality: out-of-fold Brier score (lower is better)")
    for feature_set, models in metadata["cv_results"].items():
        for name, result in models.items():
            print(
                f"  {feature_set:<10}{name:<21} before calibration "
                f"{result['oof_brier_uncalibrated']:.3f}  "
                f"after {result['oof_brier']:.3f}"
            )

    print("\nHyperparameter search (ROC-AUC, mean over 5 folds)")
    for feature_set, models in metadata["cv_results"].items():
        for name, result in models.items():
            print(
                f"  {feature_set:<10}{name:<21} cv {result['cv_roc_auc']:.3f}"
                f"+/-{result['cv_roc_auc_std']:.3f}"
                f"  train {result['train_roc_auc']:.3f}"
                f"  {result['imbalance_strategy']:<22} {result['best_params']}"
            )
            print(f"  {'':<31} best by strategy: {result['cv_roc_auc_by_strategy']}")

    print(
        f"\nSelected app model: {metadata['selected_model']} "
        f"(F2 cut-off for one-SE rule: {metadata['selection_f2_cutoff']}, "
        f"threshold {metadata['decision_threshold']}) -> {MODEL_PATH.name}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print_comparison(train_all())
