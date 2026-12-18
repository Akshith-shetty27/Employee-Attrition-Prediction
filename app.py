"""Streamlit interface for the Employee Attrition Prediction System.

Run from the project root:
    streamlit run app.py

The app never retrains anything: it loads models/best_model.joblib once
(cached) and sends every input through src.predict, which validates it and
uses the exact preprocessing pipeline saved with the model.
"""

import streamlit as st

from src.predict import (
    FIELD_NAMES,
    InvalidInputError,
    ModelLoadError,
    load_model,
    predict_attrition,
)
from src.utils import (
    NUMERIC_INPUT_RANGES,
    ORDINAL_CHOICES,
    VALID_DEPARTMENTS,
    VALID_OVERTIME,
)

MODEL_LABELS = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
}

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="🏢",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading the trained model...")
def get_model():
    """Load the model once per server session instead of on every click."""
    return load_model()


def range_help(field):
    low, high = NUMERIC_INPUT_RANGES[field]
    return f"Allowed range: {low:,} to {high:,} (the range seen in training data)."


def ordinal_select(field, default):
    """Selectbox showing '3 - High' style labels but returning the number."""
    choices = ORDINAL_CHOICES[field]
    options = list(choices)
    return st.selectbox(
        FIELD_NAMES[field],
        options,
        index=options.index(default),
        format_func=lambda value: f"{value} - {choices[value]}",
    )


def render_sidebar(metadata):
    """Model facts, all read from the saved metadata (nothing hard-coded)."""
    selected = metadata["selected_model"]
    test = metadata.get("test_results", {}).get(f"app/{selected}")

    st.sidebar.header("About the model")
    st.sidebar.write(f"**Model:** {MODEL_LABELS.get(selected, selected)} "
                     "with calibrated probabilities")
    st.sidebar.write(f"**Trained:** {metadata['trained_at'][:10]} on "
                     f"{metadata['train_rows']:,} employees")
    st.sidebar.write(f"**Decision threshold:** {metadata['decision_threshold']:.0%}")

    if test:
        scores = test["scores"]
        st.sidebar.subheader(
            f"Test-set performance ({metadata['test_rows']} employees)"
        )
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Recall", f"{scores['recall']:.0%}")
        col2.metric("Precision", f"{scores['precision']:.0%}")
        col1.metric("ROC-AUC", f"{scores['roc_auc']:.3f}")
        col2.metric("Accuracy", f"{scores['accuracy']:.0%}")
        st.sidebar.caption(
            "Recall = share of actual leavers the model catches. Precision = share "
            "of flagged employees who actually left."
        )
    else:
        st.sidebar.info("Run `python -m src.evaluate_model` to show test metrics.")

    st.sidebar.divider()
    st.sidebar.caption(
        "Trained on the IBM HR Analytics Attrition dataset, a **fictional** dataset "
        "created by IBM data scientists. Predictions reflect patterns in that data, "
        "not proven causes of attrition."
    )


def render_result(result, metadata):
    """Show the prediction with a clear colour-coded result."""
    probability = result["probability"]
    threshold = result["threshold"]
    average = metadata["train_attrition_rate"]

    st.subheader("Prediction")
    if result["prediction"] == "Yes":
        st.error("### ⚠️ Attrition: YES. This employee is likely to leave.")
    else:
        st.success("### ✅ Attrition: NO. This employee is likely to stay.")

    col1, col2 = st.columns(2)
    col1.metric("Attrition probability", f"{probability:.1%}")
    col2.metric(
        "Compared with average",
        f"{probability / average:.1f}x",
        delta=f"{(probability - average) * 100:+.1f} percentage points",
        delta_color="inverse",  # higher risk shown in red
        help=f"Average attrition in the training data: {average:.1%}",
    )
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        f"Employees are flagged when the probability is at least {threshold:.0%}. "
        "This low threshold was chosen to catch more potential leavers, so some "
        "flagged employees will stay."
    )

    with st.expander("How should I read this result?"):
        st.markdown(
            f"""
- The probability is **calibrated**: among employees given about
  {probability:.0%}, roughly that share left in the data.
- The model favours **recall**: it catches most leavers but also raises false
  alarms. Treat a "Yes" as a prompt for a conversation, not a decision.
- Feature effects are **associations, not causes**. For example, overtime is
  strongly linked to leaving, but the model cannot prove it causes it.
- `PerformanceRating` only took values 3 and 4 in the data and has almost no
  influence on predictions.
"""
        )


def main():
    st.title("🏢 Employee Attrition Prediction")
    st.write(
        "Enter an employee's details to estimate how likely they are to leave "
        "the organization."
    )

    try:
        model, metadata = get_model()
    except FileNotFoundError as error:
        st.error(f"**Model files are missing.** {error}")
        st.stop()
    except ModelLoadError as error:
        st.error(f"**The model could not be loaded.** {error}")
        st.stop()

    render_sidebar(metadata)

    with st.form("employee_form"):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age", value=35, step=1, help=range_help("Age"))
            department = st.selectbox("Department", VALID_DEPARTMENTS, index=1)
            income = st.number_input(
                "Monthly income ($)", value=5000, step=100,
                help=range_help("MonthlyIncome"),
            )
            years = st.number_input(
                "Years at company", value=5, step=1, help=range_help("YearsAtCompany")
            )
            distance = st.number_input(
                "Distance from home", value=10, step=1,
                help=range_help("DistanceFromHome") + " Units as in the dataset.",
            )
        with right:
            satisfaction = ordinal_select("JobSatisfaction", default=3)
            balance = ordinal_select("WorkLifeBalance", default=3)
            performance = ordinal_select("PerformanceRating", default=3)
            overtime = st.radio("Works overtime?", VALID_OVERTIME, horizontal=True)

        submitted = st.form_submit_button(
            "Predict", type="primary", use_container_width=True
        )

    if not submitted:
        return

    employee = {
        "Age": age,
        "Department": department,
        "MonthlyIncome": income,
        "YearsAtCompany": years,
        "JobSatisfaction": satisfaction,
        "WorkLifeBalance": balance,
        "PerformanceRating": performance,
        "OverTime": overtime,
        "DistanceFromHome": distance,
    }
    try:
        result = predict_attrition(employee, model, metadata)
    except InvalidInputError as error:
        st.error(
            "**Please fix the following before predicting:**\n\n"
            + "\n".join(f"- {message}" for message in error.errors)
        )
        return
    except Exception as error:  # should not happen; never show a raw traceback
        st.error(f"**Prediction failed unexpectedly:** {error}")
        return

    render_result(result, metadata)


main()
