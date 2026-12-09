"""Phase 3, partial dependence (PDP) and individual conditional expectation (ICE) for all six models.

    python src/explain_pdp.py

For a feature x_j and a value v, PD(v) = average over reference clients of P(default) after setting
x_j = v for every one of them (all other columns unchanged). ICE keeps one curve per client.
Reference clients: 1,000 TRAIN rows (fixed seed). Features: PAY_0 (strongest signal), LIMIT_BAL,
PAY_AMT1 and AGE (sensitive; does the model use it, and how?).

Outputs: outputs/explain/pdp/pdp.csv (raw and centered PD), pdp_summary.csv (shape checks used by
the domain-sanity step), ice.npz; figures xai_pdp.png and xai_ice.png.

How to read them
* Curves are CENTERED at the lowest grid value, because the models' probability levels differ
  (the SVM is calibrated, the others are class-weighted). Compare SHAPES, not heights.
* Grids stay inside the data (PAY_0 from -2 to 4, other features between their 2nd and 95th or 98th
  percentile), so the curves do not describe clients that do not exist.
* PDP assumes the feature can change while the others stay fixed. With correlated inputs
  (BILL_AMT*, PAY_* across months) this creates unrealistic clients, and averaging can hide
  opposite effects in sub-groups. ICE shows whether the average hides such heterogeneity.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SEED  # noqa: E402
from eda import INK, INK2, MUTED, set_style  # noqa: E402
from explain_common import (MODEL_COLORS, N_PDP_REFERENCE, background, label, load_data, make_predict,  # noqa: E402
                            model_linestyle, out_dir, save_fig)
from models import MAIN_MODELS  # noqa: E402

N_ICE_SHOWN = 100


def grids() -> dict[str, np.ndarray]:
    X = load_data()[0]
    q = lambda c, lo, hi, n=20: np.unique(np.round(X[c].quantile(np.linspace(lo, hi, n)).to_numpy(), 0))  # noqa: E731
    return {
        "PAY_0": np.arange(-2, 5, dtype=float),          # each value has >= 62 training clients
        "LIMIT_BAL": q("LIMIT_BAL", 0.02, 0.98),
        "PAY_AMT1": q("PAY_AMT1", 0.02, 0.95),
        "AGE": np.arange(22, 58, 2, dtype=float),
    }


def compute() -> tuple[pd.DataFrame, dict]:
    ref = background(N_PDP_REFERENCE, seed=SEED + 1)
    rows, ice = [], {}
    for m in MAIN_MODELS:
        f = make_predict(m)
        for feat, grid in grids().items():
            curves = np.empty((len(ref), len(grid)))
            for j, v in enumerate(grid):
                Xv = ref.copy()
                Xv[feat] = v
                curves[:, j] = f(Xv)
            ice[f"{m}|{feat}"] = curves
            pd_vals = curves.mean(0)
            for v, p in zip(grid, pd_vals):
                rows.append({"model": m, "feature": feat, "value": v, "pd": p, "pd_centered": p - pd_vals[0]})
        print(f"PDP/ICE done: {label(m)}")
    return pd.DataFrame(rows), ice


def summary(pdp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, feat), g in pdp.groupby(["model", "feature"], sort=False):
        rho = spearmanr(g["value"], g["pd"]).statistic if g["pd"].nunique() > 1 else 0.0
        r = {"model": m, "feature": feat, "spearman_value_vs_pd": round(float(rho), 3),
             "pd_range": round(float(g["pd"].max() - g["pd"].min()), 4)}
        if feat == "PAY_0":
            p = g.set_index("value")["pd"]
            r["pay0_jump_-2_to_0"] = round(float(p[0] - p[-2]), 4)
            r["pay0_jump_0_to_2"] = round(float(p[2] - p[0]), 4)
            r["pay0_dip_-1_to_0"] = round(float(p[0] - p[-1]), 4)   # EDA: default rate DROPS from -1 to 0
        rows.append(r)
    return pd.DataFrame(rows)


def _money(x, _):
    return f"{x / 1000:,.0f}k"


def pdp_figure(pdp: pd.DataFrame) -> None:
    X = load_data()[0]
    titles = {"PAY_0": "PAY_0 (repayment status, Sept.)", "LIMIT_BAL": "LIMIT_BAL (credit limit, NT$)",
              "PAY_AMT1": "PAY_AMT1 (amount paid in Sept., NT$)", "AGE": "AGE (years)"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    for ax, feat in zip(axes.ravel(), titles):
        for m in MAIN_MODELS:
            g = pdp[(pdp.model == m) & (pdp.feature == feat)]
            ax.plot(g["value"], g["pd_centered"], color=MODEL_COLORS[m], ls=model_linestyle(m), lw=2,
                    marker="o" if feat == "PAY_0" else None, markersize=4)
        ax.axhline(0, color=MUTED, lw=1)
        deciles = X[feat].quantile(np.linspace(0.1, 0.9, 9))
        lo = ax.get_ylim()[0]
        ax.plot(deciles, np.full(9, lo), "|", color=MUTED, markersize=9, clip_on=False)
        ax.set_title(titles[feat])
        ax.set_ylabel("Change in P(default) vs lowest value")
        if feat in ("LIMIT_BAL", "PAY_AMT1"):
            ax.xaxis.set_major_formatter(FuncFormatter(_money))
    handles = [Line2D([0], [0], color=MODEL_COLORS[m], ls=model_linestyle(m), lw=2, label=label(m)) for m in MAIN_MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    fig.text(0.01, -0.02, "Partial dependence on 1,000 training clients, centered at the lowest grid value "
             "(solid = interpretable, dashed = black-box).\nLogistic Regression and LDA overlap almost exactly. "
             "Ticks on the x-axis: training deciles.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, "xai_pdp.png")


def ice_figure(ice: dict) -> None:
    g = grids()
    rng = np.random.default_rng(SEED)
    show = rng.choice(N_PDP_REFERENCE, N_ICE_SHOWN, replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey="row")
    for r, feat in enumerate(["PAY_0", "LIMIT_BAL"]):
        for c, m in enumerate(["logreg", "rf"]):
            ax = axes[r, c]
            curves = ice[f"{m}|{feat}"]
            centered = curves - curves[:, [0]]
            for row in centered[show]:
                ax.plot(g[feat], row, color=MODEL_COLORS[m], alpha=0.18, lw=0.8)
            ax.plot(g[feat], centered.mean(0), color=INK, lw=2.4, label="average (PDP)")
            ax.axhline(0, color=MUTED, lw=1)
            ax.set_title(f"{label(m)}: {feat}")
            if feat == "LIMIT_BAL":
                ax.xaxis.set_major_formatter(FuncFormatter(_money))
            if c == 0:
                ax.set_ylabel("Change in P(default) vs lowest value")
            ax.legend(loc="upper left" if feat == "PAY_0" else "lower left", fontsize=8.5)
    fig.text(0.01, -0.02, f"{N_ICE_SHOWN} random training clients, one line each (centered ICE). Parallel lines = "
             "the feature acts the same way for everyone; crossing or diverging lines = interactions.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save_fig(fig, "xai_ice.png")


def main() -> None:
    set_style()
    d = out_dir("pdp")
    pdp, ice = compute()
    pdp.to_csv(d / "pdp.csv", index=False)
    np.savez_compressed(d / "ice.npz", **{k.replace("|", "__"): v for k, v in ice.items()})
    s = summary(pdp)
    s.to_csv(d / "pdp_summary.csv", index=False)
    pdp_figure(pdp)
    ice_figure(ice)
    print("\n" + s.to_string(index=False))


if __name__ == "__main__":
    main()
