"""Phase 1 exploratory data analysis, on the TRAINING set only.

    python src/eda.py

Why train only: if EDA is done on the full data, what you see in the test rows can quietly
steer your cleaning and modelling choices (a mild form of leakage). This script reads
train.csv directly and never opens test.csv.

Writes figures to figures/ and tables to outputs/ (used in report Section 2).
Colors: blue = no default, orange = default (validated palette, colorblind-safe).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    AGE_LABELS, BILL_COLS, EDUCATION_LABELS, FEATURES, FIGURES_DIR, ID_COL, MARRIAGE_LABELS,
    NUMERIC, OUTPUTS_DIR, PAY_COLS, PAYAMT_COLS, TARGET, TRAIN_CSV,
)
from data_prep import audit_groups  # noqa: E402

# ------------------------------------------------------------------ style (light surface)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"   # blue = no default, orange = default
NEUTRAL = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, NEUTRAL, RED])


def set_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False,
    })


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figures/{name}")


# ------------------------------------------------------------------ helpers
def rate_table(y: pd.Series, groups: pd.Series, order) -> pd.DataFrame:
    return y.groupby(groups).agg(rate="mean", n="size").reindex(order)


def rate_bars(ax, tbl: pd.DataFrame, overall: float, title: str, xlabel: str, ymax: float | None = None) -> None:
    x = np.arange(len(tbl))
    ax.bar(x, tbl["rate"] * 100, width=0.62, color=BLUE)
    ax.axhline(overall * 100, color=MUTED, lw=1.3, ls=(0, (4, 3)), zorder=2)
    for xi, r in zip(x, tbl["rate"]):
        # surface-colored box keeps the label readable where the dashed line passes behind it
        ax.text(xi, r * 100 + 0.8, f"{r * 100:.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=5,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n(n={int(n):,})" for i, n in zip(tbl.index, tbl["n"])], fontsize=8.5)
    ax.set_ylim(0, ymax if ymax is not None else max(tbl["rate"].max() * 100 * 1.22, overall * 100 * 1.3))
    ax.set_ylabel("Default rate (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)


OVERALL_HANDLE = Line2D([0], [0], color=MUTED, lw=1.3, ls=(0, (4, 3)), label="Overall default rate")


# ------------------------------------------------------------------ figures
def fig_class_balance(y: pd.Series) -> None:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar([0, 1], counts.values, width=0.55, color=[BLUE, ORANGE])
    for xi, c in zip([0, 1], counts.values):
        ax.text(xi, c + counts.max() * 0.015, f"{c:,}\n({c / len(y):.1%})", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No default", "Default"])
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("Clients (training set)")
    ax.set_xlabel("Outcome next month")
    ax.set_title("Class balance: about 1 default for every 3.5 non-defaults")
    save(fig, "eda_class_balance.png")


def fig_rate_by_group(X: pd.DataFrame, y: pd.Series, overall: float) -> pd.DataFrame:
    g = audit_groups(X)
    panels = [
        ("SEX", ["male", "female"], "Sex"),
        ("EDUCATION", list(EDUCATION_LABELS.values()), "Education"),
        ("MARRIAGE", list(MARRIAGE_LABELS.values()), "Marital status"),
        ("AGE_GROUP", AGE_LABELS, "Age group (years)"),
    ]
    tables = [rate_table(y, g[col], order) for col, order, _ in panels]
    ymax = max(t["rate"].max() for t in tables) * 100 * 1.2     # one shared y-scale across the four panels
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    rows = []
    for ax, (col, order, label), tbl in zip(axes.ravel(), panels, tables):
        rate_bars(ax, tbl, overall, f"Default rate by {label.lower().split(' (')[0]}", label, ymax=ymax)
        rows += [{"attribute": col, "group": k, "n": int(r.n), "default_rate": round(float(r.rate), 4)}
                 for k, r in tbl.iterrows()]
    fig.legend(handles=[OVERALL_HANDLE], loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "eda_default_rate_by_group.png")
    return pd.DataFrame(rows)


def fig_rate_by_pay0(X: pd.DataFrame, y: pd.Series, overall: float) -> pd.DataFrame:
    levels = sorted(X["PAY_0"].unique())
    tbl = rate_table(y, X["PAY_0"], levels)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    rate_bars(ax, tbl, overall, "Default rate by most recent repayment status (PAY_0)",
              "PAY_0 value: -1 = paid duly, k = payment k months late (-2 and 0 are undocumented codes)")
    ax.legend(handles=[OVERALL_HANDLE], loc="upper left")
    fig.text(0.01, -0.07, "Levels with fewer than 50 clients (PAY_0 >= 4) are too small for reliable rates; "
             "read them as 'high', not as exact values.", fontsize=8.5, color=INK2)
    save(fig, "eda_default_rate_by_pay0.png")
    out = tbl.reset_index()
    out.columns = ["PAY_0", "default_rate", "n"]
    return out


def fig_distributions(X: pd.DataFrame, y: pd.Series) -> None:
    feats = [("LIMIT_BAL", "Credit limit (NT$)"), ("AGE", "Age (years)"),
             ("BILL_AMT1", "September bill amount (NT$)"), ("PAY_AMT1", "September payment (NT$)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, label) in zip(axes.ravel(), feats):
        lo, hi = X[col].quantile([0.01, 0.99])
        if col == "AGE":                       # integer ages: one bin per year avoids empty-bin artifacts
            bins = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5, 1.0)
        elif col == "LIMIT_BAL":               # limits are multiples of 10,000: one bin per step
            bins = np.arange(np.floor(lo / 1e4) * 1e4 - 5e3, hi + 1.5e4, 1e4)
        else:
            bins = np.linspace(lo, hi, 41)
        for cls, color in ((0, BLUE), (1, ORANGE)):
            vals = X.loc[y == cls, col].clip(lo, hi)
            ax.hist(vals, bins=bins, weights=np.full(len(vals), 1 / len(vals)), histtype="step", lw=2, color=color)
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _, c=col: f"{v:.0f}" if c == "AGE" else f"{v / 1000:.0f}k"))   # c=col binds this panel's column
        ax.set_xlabel(label)
        ax.set_ylabel("Share of clients in the class")
        ax.set_title(col)
    fig.legend(handles=[Line2D([0], [0], color=BLUE, lw=2, label="No default"),
                        Line2D([0], [0], color=ORANGE, lw=2, label="Default")],
               loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.text(0.01, -0.01, "Distributions are right-skewed; x-axes are clipped to the 1st-99th percentile for readability "
             "(no values were removed from the data).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "eda_distributions.png")


def fig_correlation(X: pd.DataFrame) -> pd.DataFrame:
    corr = X[NUMERIC].corr()
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(NUMERIC)))
    ax.set_yticks(range(len(NUMERIC)))
    ax.set_xticklabels(NUMERIC, rotation=90, fontsize=8)
    ax.set_yticklabels(NUMERIC, fontsize=8)
    for b in (2, 2 + len(PAY_COLS), 2 + len(PAY_COLS) + len(BILL_COLS)):   # group boundaries
        ax.axhline(b - 0.5, color=SURFACE, lw=2.5)
        ax.axvline(b - 0.5, color=SURFACE, lw=2.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson correlation", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Correlation between numeric features (training set)")
    save(fig, "eda_correlation.png")
    return corr


# ------------------------------------------------------------------ main
def main() -> None:
    set_style()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_CSV, index_col=ID_COL)   # the test set is deliberately not opened
    X, y = train[FEATURES], train[TARGET]
    overall = float(y.mean())
    print(f"EDA on {len(X):,} training rows (default rate {overall:.4f})")

    fig_class_balance(y)
    group_tbl = fig_rate_by_group(X, y, overall)
    pay_tbl = fig_rate_by_pay0(X, y, overall)
    fig_distributions(X, y)
    corr = fig_correlation(X)

    # --- tables for the report
    group_tbl.to_csv(OUTPUTS_DIR / "eda_default_rate_by_group.csv", index=False)
    pay_tbl.to_csv(OUTPUTS_DIR / "eda_default_rate_by_pay0.csv", index=False)

    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
             .rename("pearson_r").reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
    high = pairs[pairs["pearson_r"].abs() >= 0.70].sort_values("pearson_r", key=abs, ascending=False)
    high.round(3).to_csv(OUTPUTS_DIR / "eda_high_correlations.csv", index=False)

    target_assoc = pd.DataFrame({
        "pearson_r": X[NUMERIC].corrwith(y),
        "spearman_r": X[NUMERIC].corrwith(y, method="spearman"),
    }).sort_values("spearman_r", key=abs, ascending=False)
    target_assoc.round(3).to_csv(OUTPUTS_DIR / "eda_target_correlation.csv", index_label="feature")

    summary = {
        "n_train": int(len(X)),
        "default_rate": round(overall, 4),
        "majority_to_minority_ratio": round((1 - overall) / overall, 2),
        "skewness": {c: round(float(X[c].skew()), 2) for c in ["LIMIT_BAL"] + BILL_COLS[:1] + PAYAMT_COLS[:1]},
        "share_zero_payment_sept": round(float((X["PAY_AMT1"] == 0).mean()), 3),
        "share_rows_negative_bill": round(float((X[BILL_COLS] < 0).any(axis=1).mean()), 3),
        "n_feature_pairs_abs_corr_ge_0.70": int(len(high)),
        "bill_amt_mean_pairwise_corr": round(float(X[BILL_COLS].corr().where(
            np.triu(np.ones((6, 6), dtype=bool), k=1)).stack().mean()), 3),
        "pay_status_mean_pairwise_corr": round(float(X[PAY_COLS].corr().where(
            np.triu(np.ones((6, 6), dtype=bool), k=1)).stack().mean()), 3),
        "top_5_features_by_abs_spearman_with_target": target_assoc.head(5)["spearman_r"].round(3).to_dict(),
    }
    (OUTPUTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nKey numbers:")
    print(json.dumps(summary, indent=2))
    print(f"\nHighly correlated pairs (|r| >= 0.70): {len(high)}")


if __name__ == "__main__":
    main()
