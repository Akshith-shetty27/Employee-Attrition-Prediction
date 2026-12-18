"""Final evaluation on the held-out test set, plus model explainability.

This is the ONLY place the 294 test rows are used, and they are used once:
every model, hyperparameter and threshold was already fixed by
train_model.py using cross-validation on the training set.

Outputs:
    - comparison table of all four models (printed, and saved in metadata)
    - visuals/09-14: feature importance, permutation importance,
      Logistic Regression coefficients, confusion matrix, ROC curves,
      calibration (predicted probability vs actual leaving rate)

Run (after python -m src.train_model):
    python -m src.evaluate_model
"""

import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_curve

from src.eda import (
    AXIS_COLOR,
    LEFT_COLOR,
    NEGATIVE_COLOR,
    POSITIVE_COLOR,
    SECONDARY_TEXT,
    STAYED_COLOR,
    TEXT_COLOR,
    save_figure,
    set_chart_style,
)
from src.preprocessing import load_and_split
from src.train_model import classification_scores
from src.utils import METADATA_PATH, MODELS_DIR, RANDOM_STATE, load_json, save_json

logger = logging.getLogger(__name__)

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}
MODEL_COLORS = {"logistic_regression": STAYED_COLOR, "random_forest": LEFT_COLOR}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_trained_models():
    """Load metadata and every candidate model saved by train_model.py."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"{METADATA_PATH} not found. Run `python -m src.train_model` first."
        )
    metadata = load_json(METADATA_PATH)
    models = {}
    for feature_set, results in metadata["cv_results"].items():
        for model_name, result in results.items():
            path = MODELS_DIR / result["model_file"]
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found. Run `python -m src.train_model` to rebuild "
                    "the candidate models."
                )
            models[(feature_set, model_name)] = {
                "model": joblib.load(path),
                "threshold": result["threshold"],
            }
    return metadata, models


def underlying_pipeline(model):
    """The fitted preprocessing + classifier pipeline inside a calibrated model.

    Calibration only rescales probabilities; feature importances and
    coefficients live in this inner pipeline.
    """
    if isinstance(model, CalibratedClassifierCV):
        return model.calibrated_classifiers_[0].estimator
    return model


# ---------------------------------------------------------------------------
# Test-set scoring
# ---------------------------------------------------------------------------
def evaluate_on_test(models):
    """Score every model on the test set at its tuned threshold (and at 0.5)."""
    results, predictions, raw_predictions, test_sets = {}, {}, {}, {}
    for (feature_set, model_name), item in models.items():
        if feature_set not in test_sets:
            _, X_test, _, y_test = load_and_split(feature_set)
            test_sets[feature_set] = (X_test, y_test)
        X_test, y_test = test_sets[feature_set]

        prob = item["model"].predict_proba(X_test)[:, 1]
        # Same model without the calibration step, to show what calibration fixed
        raw_prob = underlying_pipeline(item["model"]).predict_proba(X_test)[:, 1]
        threshold = item["threshold"]
        tn, fp, fn, tp = confusion_matrix(
            y_test, (prob >= threshold).astype(int)
        ).ravel()

        results[(feature_set, model_name)] = {
            "threshold": threshold,
            "scores": classification_scores(y_test, prob, threshold),
            "scores_at_0.5": classification_scores(y_test, prob, 0.5),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "brier_score": brier_score_loss(y_test, prob),
            "brier_score_uncalibrated": brier_score_loss(y_test, raw_prob),
        }
        predictions[(feature_set, model_name)] = prob
        raw_predictions[(feature_set, model_name)] = raw_prob
    return results, predictions, raw_predictions, test_sets


def calibration_table(y_true, prob, bins=5):
    """Average predicted risk vs actual leaving rate, in equal-sized groups."""
    table = pd.DataFrame({"risk": prob, "left": np.asarray(y_true)})
    table["group"] = pd.qcut(table["risk"], q=bins, duplicates="drop")
    summary = table.groupby("group", observed=True).agg(
        employees=("left", "size"),
        mean_predicted_risk=("risk", "mean"),
        actual_leaving_rate=("left", "mean"),
    )
    return summary.round(3)


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
def original_feature_of(column, features):
    """Map an encoded column such as 'OverTime_Yes' back to 'OverTime'."""
    for feature in features:
        if column == feature or column.startswith(f"{feature}_"):
            return feature
    return column


def random_forest_importance(pipeline, features):
    """Impurity-based importance, one-hot columns summed per original feature."""
    encoded_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    table = pd.Series(importances, index=encoded_names)
    grouped = table.groupby(lambda name: original_feature_of(name, features)).sum()
    return grouped.sort_values()


def permutation_importance_table(pipeline, X_test, y_test):
    """How much test ROC-AUC drops when one feature's values are shuffled."""
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=30,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    return pd.DataFrame(
        {"mean": result.importances_mean, "std": result.importances_std},
        index=X_test.columns,
    ).sort_values("mean")


def logistic_coefficients(pipeline):
    """Coefficients on the scaled/encoded inputs (positive = more likely to leave)."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    return pd.Series(coefficients, index=names).sort_values()


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _label_bars(ax, values, fmt, offset=4):
    """Write each bar's value just past its end."""
    for y_position, value in enumerate(values):
        ax.annotate(
            fmt.format(value), (value, y_position), va="center",
            ha="left" if value >= 0 else "right",
            xytext=(offset if value >= 0 else -offset, 0),
            textcoords="offset points", fontsize=9, color=TEXT_COLOR,
        )


def plot_feature_importance(importance, model_label):
    """Required chart: Random Forest feature importance (deployed model)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance.index, importance.values, color=LEFT_COLOR, height=0.6)
    _label_bars(ax, importance.values, "{:.3f}")
    ax.set_xlim(0, importance.max() * 1.2)
    fig.suptitle(
        f"Feature importance: {model_label} (deployed model)",
        fontsize=13, fontweight="bold", color=TEXT_COLOR,
    )
    ax.set_title(
        "Mean decrease in impurity; one-hot columns summed per feature",
        fontsize=10, fontweight="normal", color=SECONDARY_TEXT,
    )
    ax.set_xlabel("Importance (sums to 1)")
    ax.grid(axis="y", visible=False)
    save_figure(fig, "09_feature_importance.png")
    return fig


def plot_permutation_importance(table, model_label):
    """Model-agnostic importance measured on the test set."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        table.index, table["mean"], xerr=table["std"], color=LEFT_COLOR,
        height=0.6, error_kw={"ecolor": SECONDARY_TEXT, "capsize": 3, "lw": 1},
    )
    ax.axvline(0, color=SECONDARY_TEXT, linewidth=1)
    fig.suptitle(
        f"Permutation importance on the test set: {model_label}",
        fontsize=13, fontweight="bold", color=TEXT_COLOR,
    )
    ax.set_title(
        "Drop in ROC-AUC when a feature is shuffled (30 repeats, bars = 1 std)",
        fontsize=10, fontweight="normal", color=SECONDARY_TEXT,
    )
    ax.set_xlabel("Decrease in ROC-AUC")
    ax.grid(axis="y", visible=False)
    save_figure(fig, "10_permutation_importance.png")
    return fig


def plot_logistic_coefficients(coefficients):
    """Signed Logistic Regression coefficients for the app feature set."""
    colors = [POSITIVE_COLOR if c > 0 else NEGATIVE_COLOR for c in coefficients]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(coefficients.index, coefficients.values, color=colors, height=0.6)
    _label_bars(ax, coefficients.values, "{:+.2f}")
    limit = coefficients.abs().max() * 1.35
    ax.set_xlim(-limit, limit)
    ax.axvline(0, color=SECONDARY_TEXT, linewidth=1)
    fig.suptitle(
        "Logistic Regression coefficients (app features)",
        fontsize=13, fontweight="bold", color=TEXT_COLOR,
    )
    ax.set_title(
        "Red = raises the odds of leaving, blue = lowers them "
        "(numeric inputs standardised)",
        fontsize=10, fontweight="normal", color=SECONDARY_TEXT,
    )
    ax.set_xlabel("Change in log-odds of leaving")
    ax.grid(axis="y", visible=False)
    save_figure(fig, "11_logistic_regression_coefficients.png")
    return fig


def plot_confusion_matrix(counts, model_label, threshold):
    """Confusion matrix of the deployed model on the test set."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    labels = [
        ["Correctly predicted\nto stay", "False alarm\n(predicted leave, stayed)"],
        ["Missed leaver\n(predicted stay, left)", "Correctly caught\nleaver"],
    ]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.6)
    for row in range(2):
        for col in range(2):
            ax.text(
                col, row, f"{matrix[row, col]}\n{labels[row][col]}",
                ha="center", va="center", fontsize=10, color=TEXT_COLOR,
            )
    ax.set_xticks([0, 1], ["Predicted: Stay", "Predicted: Leave"])
    ax.set_yticks([0, 1], ["Actual: Stayed", "Actual: Left"])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(
        f"Confusion matrix: {model_label} on the test set",
        fontsize=13, fontweight="bold", color=TEXT_COLOR,
    )
    ax.set_title(
        f"{matrix.sum()} held-out employees, decision threshold {threshold:.2f}",
        fontsize=10, fontweight="normal", color=SECONDARY_TEXT,
    )
    save_figure(fig, "12_confusion_matrix.png")
    return fig


def plot_roc_curves(predictions, test_sets, results):
    """ROC curves of all four models on the test set."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for (feature_set, model_name), prob in predictions.items():
        y_test = test_sets[feature_set][1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = results[(feature_set, model_name)]["scores"]["roc_auc"]
        ax.plot(
            fpr, tpr, color=MODEL_COLORS[model_name], linewidth=2,
            linestyle="-" if feature_set == "app" else "--",
            label=f"{MODEL_LABELS[model_name]}, {feature_set} (AUC {auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], color=SECONDARY_TEXT, linewidth=1, linestyle=":",
            label="Random guessing (AUC 0.500)")
    ax.set_xlabel("False positive rate (stayers wrongly flagged)")
    ax.set_ylabel("True positive rate = recall (leavers caught)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("ROC curves on the test set (solid = app, dashed = benchmark)")
    save_figure(fig, "13_roc_curves.png")
    return fig


def plot_calibration(y_test, calibrated_prob, raw_prob, model_label):
    """Predicted probability vs actual leaving rate, before/after calibration."""
    fig, ax = plt.subplots(figsize=(7, 6))
    series = [
        ("Before calibration", raw_prob, SECONDARY_TEXT, "s", "--"),
        ("After calibration (deployed)", calibrated_prob, STAYED_COLOR, "o", "-"),
    ]
    for label, prob, color, marker, style in series:
        table = calibration_table(y_test, prob)
        brier = brier_score_loss(y_test, prob)
        ax.plot(
            table["mean_predicted_risk"], table["actual_leaving_rate"],
            color=color, marker=marker, markersize=8, linewidth=2, linestyle=style,
            label=f"{label} (Brier {brier:.3f})",
        )
    ax.plot([0, 1], [0, 1], color=AXIS_COLOR, linewidth=1, linestyle=":",
            label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Average predicted probability of leaving")
    ax.set_ylabel("Actual share who left")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle(
        f"Calibration on the test set: {model_label}",
        fontsize=13, fontweight="bold", color=TEXT_COLOR,
    )
    ax.set_title(
        "Each point = 1/5 of test employees, grouped by predicted probability",
        fontsize=10, fontweight="normal", color=SECONDARY_TEXT,
    )
    save_figure(fig, "14_calibration.png")
    return fig


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def to_builtin(value):
    """Convert numpy numbers to plain Python numbers for JSON."""
    if isinstance(value, dict):
        return {key: to_builtin(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, 4)
    return value


def run_evaluation():
    """Evaluate all models, build explainability charts, save test results."""
    set_chart_style()
    metadata, models = load_trained_models()
    results, predictions, raw_predictions, test_sets = evaluate_on_test(models)

    selected = ("app", metadata["selected_model"])
    selected_label = MODEL_LABELS[metadata["selected_model"]]
    X_test, y_test = test_sets["app"]
    features = metadata["features"]

    rf_pipeline = underlying_pipeline(models[("app", "random_forest")]["model"])
    lr_pipeline = underlying_pipeline(models[("app", "logistic_regression")]["model"])
    deployed = models[selected]["model"]

    explanations = {
        "random_forest_importance": random_forest_importance(rf_pipeline, features),
        "permutation_importance": permutation_importance_table(
            deployed, X_test, y_test
        ),
        "logistic_coefficients": logistic_coefficients(lr_pipeline),
        "calibration": calibration_table(y_test, predictions[selected]),
        "calibration_before": calibration_table(y_test, raw_predictions[selected]),
    }

    figures = [
        plot_feature_importance(
            explanations["random_forest_importance"], "Random Forest"
        ),
        plot_permutation_importance(
            explanations["permutation_importance"], selected_label
        ),
        plot_logistic_coefficients(explanations["logistic_coefficients"]),
        plot_confusion_matrix(
            results[selected]["confusion_matrix"], selected_label,
            results[selected]["threshold"],
        ),
        plot_roc_curves(predictions, test_sets, results),
        plot_calibration(
            y_test, predictions[selected], raw_predictions[selected], selected_label
        ),
    ]
    for fig in figures:
        plt.close(fig)

    metadata["test_results"] = {
        f"{feature_set}/{model_name}": to_builtin(result)
        for (feature_set, model_name), result in results.items()
    }
    metadata["test_rows"] = int(len(y_test))
    # Brier score of a "model" that predicts the attrition rate for everyone
    base_rate = float(y_test.mean())
    metadata["test_baseline_brier"] = round(base_rate * (1 - base_rate), 4)
    save_json(metadata, METADATA_PATH)
    logger.info("Saved test results to %s", METADATA_PATH.name)
    return metadata, results, explanations


def print_report(metadata, results, explanations):
    """Print the final comparison and explainability tables."""
    rows = []
    for (feature_set, model_name), result in results.items():
        row = {"feature set": feature_set, "model": MODEL_LABELS[model_name],
               "threshold": result["threshold"]}
        row.update({m: result["scores"][m] for m in METRICS})
        row["brier"] = result["brier_score"]
        row["brier (uncalibrated)"] = result["brier_score_uncalibrated"]
        rows.append(row)
    table = pd.DataFrame(rows).round(3)
    print(f"\n=== TEST SET results ({metadata['test_rows']} employees) ===")
    print(table.to_string(index=False))

    print("\n=== Same models at the default 0.5 threshold ===")
    for (feature_set, model_name), result in results.items():
        half = result["scores_at_0.5"]
        print(f"  {feature_set:<10}{MODEL_LABELS[model_name]:<20} "
              f"recall {half['recall']:.3f}  precision {half['precision']:.3f}  "
              f"f1 {half['f1']:.3f}")

    selected = ("app", metadata["selected_model"])
    counts = to_builtin(results[selected]["confusion_matrix"])
    print(f"\n=== Confusion matrix, deployed model: {counts}")
    print("\n=== Random Forest importance (app) ===")
    print(explanations["random_forest_importance"][::-1].round(3).to_string())
    print("\n=== Permutation importance on test (deployed model, ROC-AUC drop) ===")
    print(explanations["permutation_importance"][::-1].round(4).to_string())
    print("\n=== Logistic Regression coefficients (app) ===")
    print(explanations["logistic_coefficients"][::-1].round(3).to_string())
    print("\n=== Calibration BEFORE (deployed model, test set) ===")
    print(explanations["calibration_before"].to_string())
    print("\n=== Calibration AFTER (deployed model, test set) ===")
    print(explanations["calibration"].to_string())
    print(
        "\nReference: always predicting the test attrition rate gives Brier "
        f"{metadata['test_baseline_brier']:.3f}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    pd.set_option("display.width", 140)
    print_report(*run_evaluation())
