"""Exploratory data analysis: summary tables and charts saved to visuals/.

Every plotting function returns the matplotlib Figure, so the notebook can
display it, and saves a PNG so the README can show it.

Run this file to regenerate every EDA chart:
    python -m src.eda

Note: EDA describes the whole cleaned dataset. That is safe here because
nothing is *learned* from it: no scaler, encoder or model sees these numbers,
and no model setting is chosen by looking at the test rows.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter

from src.preprocessing import clean_data, load_raw_data
from src.utils import ORDINAL_CHOICES, TARGET, VISUALS_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chart style: one colour per meaning, used the same way in every chart
# ---------------------------------------------------------------------------
STAYED_COLOR = "#257de0"  # blue  = employees who stayed
LEFT_COLOR = "#f47230"  # orange = employees who left (attrition)
TEXT_COLOR = "#191919"
SECONDARY_TEXT = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"

# Diverging colormap for correlations: blue (negative) - grey (0) - red (positive)
CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f4a0a0", "#c62f30"]
)
NEGATIVE_COLOR = "#2370cd"
POSITIVE_COLOR = "#dc3c3d"


def set_chart_style():
    """Apply a clean, consistent look to every chart."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.edgecolor": AXIS_COLOR,
        "axes.labelcolor": SECONDARY_TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_COLOR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID_COLOR,
        "xtick.color": SECONDARY_TEXT,
        "ytick.color": SECONDARY_TEXT,
        "text.color": TEXT_COLOR,
    })


def save_figure(fig, filename):
    """Save a figure as PNG inside visuals/ and return its path."""
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    path = VISUALS_DIR / filename
    fig.savefig(path)
    logger.info("Saved %s", path.relative_to(VISUALS_DIR.parent))
    return path


def load_eda_data():
    """Cleaned data plus a numeric 0/1 target column for correlations."""
    df = clean_data(load_raw_data())
    df["AttritionFlag"] = (df[TARGET] == "Yes").astype(int)
    return df


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------
def attrition_rate_table(df, column):
    """Employees, leavers and attrition rate (%) for each value of a column."""
    table = df.groupby(column, observed=True).agg(
        employees=("AttritionFlag", "size"),
        leavers=("AttritionFlag", "sum"),
    )
    table["attrition_rate_pct"] = (table["leavers"] / table["employees"] * 100)
    return table.round(1)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_attrition_distribution(df):
    """Bar chart of how many employees stayed vs left."""
    counts = df[TARGET].value_counts().reindex(["No", "Yes"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(
        ["Stayed (No)", "Left (Yes)"], counts.values,
        color=[STAYED_COLOR, LEFT_COLOR], width=0.55,
    )
    for bar, count in zip(bars, counts.values):
        ax.annotate(
            f"{count:,}  ({count / counts.sum():.1%})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", xytext=(0, 4), textcoords="offset points",
            fontsize=11, color=TEXT_COLOR,
        )
    ax.set_title("Overall employee attrition")
    ax.set_ylabel("Number of employees")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="x", visible=False)
    save_figure(fig, "01_attrition_distribution.png")
    return fig


def plot_attrition_rate_by(df, column, filename, title, labels=None):
    """Bar chart of attrition rate (%) per category, with the overall rate.

    labels: optional dict mapping raw values to readable names
            (for example 1 -> "1 - Low").
    """
    table = attrition_rate_table(df, column)
    names = [
        f"{value} - {labels[value]}" if labels else str(value)
        for value in table.index
    ]
    overall_rate = df["AttritionFlag"].mean() * 100

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(names, table["attrition_rate_pct"], color=LEFT_COLOR, width=0.55)
    for bar, (_, row) in zip(bars, table.iterrows()):
        ax.annotate(
            f"{row['attrition_rate_pct']:.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", xytext=(0, 4), textcoords="offset points",
            fontsize=11, color=TEXT_COLOR,
            # white backing keeps the label readable if the dashed line crosses it
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
        ax.annotate(
            f"n = {int(row['employees']):,}",
            (bar.get_x() + bar.get_width() / 2, 0),
            ha="center", va="bottom", xytext=(0, 5), textcoords="offset points",
            fontsize=9, color="white",
        )
    ax.axhline(overall_rate, color=SECONDARY_TEXT, linestyle="--", linewidth=1)
    # Title on the figure, explanation of the dashed line as a subtitle, so the
    # label never collides with a bar.
    fig.suptitle(title, fontsize=13, fontweight="bold", color=TEXT_COLOR)
    ax.set_title(
        f"Dashed line = overall attrition rate ({overall_rate:.1f}%)",
        fontsize=10, fontweight="normal", color=SECONDARY_TEXT,
    )
    ax.set_xlabel(column)
    ax.set_ylabel("Attrition rate (%)")
    ax.set_ylim(0, table["attrition_rate_pct"].max() * 1.2)
    ax.grid(axis="x", visible=False)
    save_figure(fig, filename)
    return fig


def plot_income_by_attrition(df):
    """Box plot of monthly income for employees who stayed vs left."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(
        data=df, x=TARGET, y="MonthlyIncome", order=["No", "Yes"],
        hue=TARGET, hue_order=["No", "Yes"],
        palette={"No": STAYED_COLOR, "Yes": LEFT_COLOR},
        width=0.5, linewidth=1.2, fliersize=3, saturation=1, legend=False,
        ax=ax,
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    medians = df.groupby(TARGET)["MonthlyIncome"].median()
    for position, group in enumerate(["No", "Yes"]):
        ax.annotate(
            f"median ${medians[group]:,.0f}", (position + 0.3, medians[group]),
            va="center", fontsize=10, color=TEXT_COLOR,
        )
    ax.set_xticks([0, 1], ["Stayed (No)", "Left (Yes)"])
    ax.set_title("Monthly income by attrition")
    ax.set_xlabel("")
    ax.set_ylabel("Monthly income ($)")
    ax.set_xlim(-0.5, 1.9)
    save_figure(fig, "06_monthly_income_by_attrition.png")
    return fig


def plot_correlation_heatmap(df):
    """Lower-triangle heatmap of correlations between numeric columns."""
    corr = df.select_dtypes("number").corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))  # hide the mirrored half
    # The first row and last column of the lower triangle are always empty.
    corr, mask = corr.iloc[1:, :-1], mask[1:, :-1]

    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr, mask=mask, cmap=CORRELATION_CMAP, vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.5,
        linecolor="white", square=True, cbar_kws={"shrink": 0.6}, ax=ax,
    )
    ax.set_title("Correlation between numeric features (AttritionFlag: 1 = left)")
    ax.grid(False)
    save_figure(fig, "07_correlation_heatmap.png")
    return fig


def plot_numeric_correlation_with_attrition(df):
    """Horizontal bars: how each numeric feature correlates with leaving."""
    numeric = df.select_dtypes("number").drop(columns="AttritionFlag")
    corr = numeric.corrwith(df["AttritionFlag"]).sort_values()
    colors = [POSITIVE_COLOR if value > 0 else NEGATIVE_COLOR for value in corr]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(corr.index, corr.values, color=colors, height=0.6)
    for y_position, value in enumerate(corr.values):
        ax.annotate(
            f"{value:+.2f}", (value, y_position), va="center",
            ha="left" if value > 0 else "right",
            xytext=(4 if value > 0 else -4, 0), textcoords="offset points",
            fontsize=8, color=TEXT_COLOR,
        )
    ax.axvline(0, color=AXIS_COLOR, linewidth=1)
    limit = corr.abs().max() * 1.3
    ax.set_xlim(-limit, limit)
    ax.set_title("Correlation of numeric features with attrition")
    ax.set_xlabel("Correlation with leaving  (red = more likely to leave)")
    ax.grid(axis="y", visible=False)
    save_figure(fig, "08_numeric_correlation_with_attrition.png")
    return fig


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def run_eda():
    """Generate every EDA chart and return the summary tables."""
    set_chart_style()
    df = load_eda_data()

    figures = [
        plot_attrition_distribution(df),
        plot_attrition_rate_by(
            df, "Department", "02_attrition_by_department.png",
            "Attrition rate by department",
        ),
        plot_attrition_rate_by(
            df, "OverTime", "03_attrition_by_overtime.png",
            "Attrition rate by overtime",
        ),
        plot_attrition_rate_by(
            df, "JobSatisfaction", "04_attrition_by_job_satisfaction.png",
            "Attrition rate by job satisfaction",
            labels=ORDINAL_CHOICES["JobSatisfaction"],
        ),
        plot_attrition_rate_by(
            df, "WorkLifeBalance", "05_attrition_by_work_life_balance.png",
            "Attrition rate by work-life balance",
            labels=ORDINAL_CHOICES["WorkLifeBalance"],
        ),
        plot_income_by_attrition(df),
        plot_correlation_heatmap(df),
        plot_numeric_correlation_with_attrition(df),
    ]
    for fig in figures:
        plt.close(fig)  # free memory; the PNGs are already saved

    tables = {
        column: attrition_rate_table(df, column)
        for column in ["Department", "OverTime", "JobSatisfaction", "WorkLifeBalance"]
    }
    tables["MonthlyIncome"] = df.groupby(TARGET)["MonthlyIncome"].describe().round(0)
    return tables


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    pd.set_option("display.width", 120)
    for name, table in run_eda().items():
        print(f"\n=== {name} ===\n{table}")
