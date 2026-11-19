"""Figure: cross-validated performance of the six models (training set only).

    python src/plot_cv.py                 # variant "full"
    python src/plot_cv.py --variant unaware

Reads outputs/modeling/<variant>/cv_summary.csv (written by train.py) and saves
figures/cv_model_comparison_<variant>.png. Dots = mean over the 5 folds, whiskers = ±1 std.
Same visual style as eda.py. Blue = interpretable, green = black-box (circle vs diamond
markers repeat the family, so it is never carried by color alone).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES_DIR, MODELING_DIR  # noqa: E402
from eda import INK, INK2, SURFACE, set_style  # noqa: E402

FAMILY = {"interpretable": ("#2a78d6", "o"), "black-box": ("#008300", "D")}
PANELS = [("cv_roc_auc", "ROC AUC (threshold-free)"), ("cv_f1", "F1 at the CV-tuned threshold")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    args = ap.parse_args()

    s = pd.read_csv(MODELING_DIR / args.variant / "cv_summary.csv")
    s = s[s["family"] != "baseline"].sort_values("cv_roc_auc").reset_index(drop=True)
    set_style()
    plt.rcParams["axes.grid.axis"] = "x"

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (col, title) in zip(axes, PANELS):
        mean, std = s[col], s[f"{col}_std"]
        lo, hi = (mean - std).min(), (mean + std).max()
        pad = (hi - lo) * 0.12
        for i, r in s.iterrows():
            color, marker = FAMILY[r["family"]]
            ax.plot([r[col] - r[f"{col}_std"], r[col] + r[f"{col}_std"]], [i, i], color=color, lw=2,
                    solid_capstyle="round", zorder=2)
            ax.scatter(r[col], i, s=64, marker=marker, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
            ax.text(r[col] + r[f"{col}_std"] + pad * 0.25, i, f"{r[col]:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(lo - pad, hi + pad * 2.2)
        ax.set_title(title)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s["label"], color=INK)
    axes[0].set_xlabel("Mean of 5 stratified CV folds (±1 std)")
    axes[1].set_xlabel("Mean of 5 stratified CV folds (±1 std)")
    handles = [Line2D([0], [0], color=c, marker=m, lw=0, markersize=8, label=f.capitalize())
               for f, (c, m) in FAMILY.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 1.02), ncol=2)
    fig.text(0.01, -0.04, f"Training set only ({args.variant} variant); the test set has not been used. "
             "Majority baseline: AUC 0.500, F1 0.000 (not shown).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"cv_model_comparison_{args.variant}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
