"""Figures for the test evaluation (reads what evaluate.py saved; never re-scores anything).

    python src/plot_eval.py              # after  evaluate.py --confirm
    python src/plot_eval.py --dry-run    # after  evaluate.py --dry-run  (files prefixed dryrun_)

Saves to figures/:
  test_model_comparison.png  test AUC and F1 with 95% bootstrap CI (filled) next to the CV mean (hollow)
  test_roc_pr.png            ROC and precision-recall curves, interpretable vs black-box panels
  test_confusion.png         confusion matrices at each model's frozen CV threshold
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES_DIR, OUTPUTS_DIR  # noqa: E402
from eda import INK, INK2, MUTED, SURFACE, set_style  # noqa: E402
from models import MAIN_MODELS  # noqa: E402

FAMILY = {"interpretable": ("#2a78d6", "o"), "black-box": ("#008300", "D")}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # categorical slots 1-3 (validated all-pairs)
BLUES = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#2a78d6"])


def comparison(m: pd.DataFrame, prefix: str, note: str) -> None:
    m = m.sort_values("roc_auc").reset_index(drop=True)
    plt.rcParams["axes.grid.axis"] = "x"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (col, title) in zip(axes, [("roc_auc", "ROC AUC"), ("f1", "F1 at the frozen CV threshold")]):
        lo_all = min(m[f"{col}_ci_low"].min(), m[f"cv_{col}"].min())
        hi_all = max(m[f"{col}_ci_high"].max(), m[f"cv_{col}"].max())
        pad = (hi_all - lo_all) * 0.1
        for i, r in m.iterrows():
            color, marker = FAMILY[r["family"]]
            ax.plot([r[f"{col}_ci_low"], r[f"{col}_ci_high"]], [i, i], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(r[f"cv_{col}"], i, s=52, marker=marker, facecolor=SURFACE, edgecolor=color, linewidth=1.6, zorder=3)
            ax.scatter(r[col], i, s=64, marker=marker, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
            right = max(r[f"{col}_ci_high"], r[f"cv_{col}"])     # keep the label clear of the CV marker
            ax.text(right + pad * 0.35, i, f"{r[col]:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(lo_all - pad, hi_all + pad * 2.4)
        ax.set_title(title)
        ax.set_yticks(range(len(m)))
        ax.set_yticklabels(m["label"], color=INK)
        ax.set_xlabel("Test value with 95% bootstrap CI")
    handles = [Line2D([0], [0], color=c, marker=mk, lw=0, markersize=8, label=f.capitalize()) for f, (c, mk) in FAMILY.items()]
    handles.append(Line2D([0], [0], color=MUTED, marker="o", lw=0, markersize=7, markerfacecolor=SURFACE, label="CV mean"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 1.02), ncol=3)
    fig.text(0.01, -0.04, note, fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, prefix + "test_model_comparison.png")


def curves(pred: pd.DataFrame, m: pd.DataFrame, prefix: str, note: str) -> None:
    plt.rcParams["axes.grid.axis"] = "both"
    y = pred["y"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for col, fam in enumerate(["interpretable", "black-box"]):
        sub = m[m["family"] == fam].set_index("model").reindex([x for x in MAIN_MODELS if x in m.loc[m["family"] == fam, "model"].values])
        ax_roc, ax_pr = axes[0, col], axes[1, col]
        ax_roc.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)))
        ax_pr.axhline(y.mean(), color=MUTED, lw=1, ls=(0, (4, 3)))
        for color, (model, r) in zip(SERIES, sub.iterrows()):
            p = pred[f"proba_{model}"].to_numpy()
            fpr, tpr, _ = roc_curve(y, p)
            prec, rec, _ = precision_recall_curve(y, p)
            ax_roc.plot(fpr, tpr, color=color, lw=2, label=f"{r['label']}  AUC {r['roc_auc']:.3f}")
            ax_pr.plot(rec, prec, color=color, lw=2, label=f"{r['label']}  AP {r['pr_auc']:.3f}")
        ax_roc.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate (recall)")
        ax_pr.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
        ax_roc.set_title(f"ROC: {fam} models")
        ax_pr.set_title(f"Precision-recall: {fam} models")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_pr.legend(loc="upper right", fontsize=8.5)
    fig.text(0.01, -0.01, note + " Dashed: chance (ROC) and the default rate (PR).", fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, prefix + "test_roc_pr.png")


def confusion(m: pd.DataFrame, prefix: str, note: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    for ax, model in zip(axes.ravel(), MAIN_MODELS):
        r = m.set_index("model").loc[model]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=float)
        share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{int(v):,}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color=SURFACE if share[i, j] > 0.75 else INK)
        ax.set_xticks([0, 1], ["No default", "Default"], fontsize=8.5)
        ax.set_yticks([0, 1], ["No default", "Default"], fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=8.5)
        ax.set_ylabel("Actual", fontsize=8.5)
        ax.set_title(f"{r['label']} (t = {r['threshold']:.2f})", fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.01, -0.01, note + " Percentages are per actual class (row): recall is the bottom-right cell.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, prefix + "test_confusion.png")


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src = OUTPUTS_DIR / ("evaluation_dryrun" if args.dry_run else "evaluation")
    prefix = "dryrun_" if args.dry_run else ""
    note = ("DRY RUN on training rows: numbers are optimistic and must not be reported." if args.dry_run
            else "Test set (5,993 clients), evaluated once with thresholds frozen on cross-validation.")
    set_style()
    m = pd.read_csv(src / "test_metrics.csv")
    m = m[(m["rows"] == "full") & (m["variant"] == "full") & (m["model"].isin(MAIN_MODELS))]
    pred = pd.read_csv(src / "predictions_full.csv")
    comparison(m, prefix, note)
    curves(pred, m, prefix, note)
    confusion(m, prefix, note)


if __name__ == "__main__":
    main()
