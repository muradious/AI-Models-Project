"""Phase 2: tune, threshold and fit every model on the TRAINING set only.

    python src/train.py                               # the six models + baseline, all 23 features
    python src/train.py --models logreg tree          # only some models
    python src/train.py --variant unaware             # fairness extension: SEX and AGE hidden
    python src/train.py --variant full_nodoc          # sensitivity: rows with undocumented codes dropped

For each model:
  1. GridSearchCV over the grid in models.py, 5-fold stratified CV (make_cv), scored by ROC AUC.
  2. Out-of-fold (OOF) P(default) for every training row with the best settings, same 5 folds.
  3. Decision threshold = the one that maximizes F1, averaged over the 5 validation folds.
     Class weights push probabilities up, so 0.5 is not a meaningful default. The threshold is
     chosen here, on training folds, and then frozen: it is never tuned on the test set.
  4. CV metrics per fold at that threshold (and at 0.5, for reference).
  5. Refit on ALL training rows, save the bundle {pipeline, threshold, params, ...}.

The test set is not read by this script: load_split() returns it, and it is discarded on the
same line. evaluate.py is the single place where the frozen models meet the test set.

Note: the CV metrics at the tuned threshold are slightly optimistic (the threshold was picked
on the same folds). AUC and PR-AUC do not depend on the threshold and are unaffected.
"""
import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MANIFEST_JSON, MODELING_DIR, MODELS_DIR, SEED  # noqa: E402
from data_prep import load_split  # noqa: E402
from models import MAIN_MODELS, SPECS, VARIANTS  # noqa: E402
from preprocessing import build_pipeline, make_cv  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_accuracy"]


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def score_all(y, p, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
    }


def f1_curve(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """F1 at every candidate threshold (vectorized)."""
    pred = p[None, :] >= THRESHOLDS[:, None]
    tp = (pred & (y == 1)).sum(1)
    fp = (pred & (y == 0)).sum(1)
    fn = ((~pred) & (y == 1)).sum(1)
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def train_one(spec, X, y, variant: str, drop, n_jobs: int) -> dict:
    out_dir = MODELING_DIR / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = build_pipeline(spec.make(), scale=spec.scale, drop=drop)
    cv = make_cv()
    row = {"model": spec.name, "label": spec.label, "family": spec.family, "variant": variant}

    # ---------------------------------------------------------------- 1. tune (train folds only)
    t0 = time.time()
    if spec.grid:
        Xt, yt = X, y
        if spec.tune_on and spec.tune_on < len(X):
            idx, _ = train_test_split(np.arange(len(X)), train_size=spec.tune_on, stratify=y, random_state=SEED)
            Xt, yt = X.iloc[idx], y.iloc[idx]
        fit_params = {"clf__sample_weight": compute_sample_weight("balanced", yt)} if spec.sample_weight else {}
        gs = GridSearchCV(pipe, spec.grid, cv=cv, scoring="roc_auc", n_jobs=n_jobs,
                          refit=False, return_train_score=True)
        gs.fit(Xt, yt, **fit_params)
        res = pd.DataFrame(gs.cv_results_)
        keep = ["params", "mean_test_score", "std_test_score", "mean_train_score", "rank_test_score", "mean_fit_time"]
        res = res[keep].assign(params=res["params"].map(lambda d: json.dumps(d, default=str)))
        res.sort_values("rank_test_score").to_csv(out_dir / f"grid_{spec.name}.csv", index=False)
        best = gs.best_params_
        b = gs.best_index_
        row.update(tuned_on_rows=len(Xt), grid_size=len(res),
                   grid_best_auc=round(float(gs.best_score_), 4),
                   grid_train_auc=round(float(gs.cv_results_["mean_train_score"][b]), 4))
    else:
        best = {}
        row.update(tuned_on_rows=0, grid_size=0)
    row["best_params"] = json.dumps({k.replace("clf__", ""): v for k, v in best.items()}, default=str)
    row["tune_s"] = round(time.time() - t0, 1)
    log(f"  tuned    {row['best_params']}  ({row['tune_s']}s)")

    # ---------------------------------------------------------------- 2. OOF probabilities, all train rows
    t0 = time.time()
    model = clone(pipe).set_params(**best)
    if spec.wrap is not None:
        model.steps[-1] = ("clf", spec.wrap(model.named_steps["clf"]))
    fit_params = {"clf__sample_weight": compute_sample_weight("balanced", y)} if spec.sample_weight else {}
    folds = list(cv.split(X, y))
    oof = cross_val_predict(model, X, y, cv=folds, method="predict_proba", n_jobs=n_jobs, params=fit_params)[:, 1]
    fold_id = np.empty(len(X), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    pd.DataFrame({"ID": X.index, "y": y.to_numpy(), "proba": oof, "fold": fold_id}).to_csv(
        out_dir / f"oof_{spec.name}.csv", index=False)
    row["oof_s"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- 3. threshold from validation folds
    yv = y.to_numpy()
    if spec.family == "baseline":
        threshold = 0.5
    else:
        curve = np.mean([f1_curve(yv[va], oof[va]) for _, va in folds], axis=0)
        threshold = float(THRESHOLDS[int(np.argmax(curve))])
    row["threshold"] = threshold

    # ---------------------------------------------------------------- 4. CV metrics per fold
    per_fold = pd.DataFrame([score_all(yv[va], oof[va], threshold) for _, va in folds])
    at_half = pd.DataFrame([score_all(yv[va], oof[va], 0.5) for _, va in folds])
    for m in METRICS:
        row[f"cv_{m}"] = round(float(per_fold[m].mean()), 4)
        row[f"cv_{m}_std"] = round(float(per_fold[m].std(ddof=1)), 4)
    for m in ("precision", "recall", "f1"):
        row[f"cv_{m}_at_0.5"] = round(float(at_half[m].mean()), 4)
    log(f"  CV       AUC {row['cv_roc_auc']:.4f} ± {row['cv_roc_auc_std']:.4f} | "
        f"F1 {row['cv_f1']:.4f} @ t={threshold:.2f} | recall {row['cv_recall']:.4f} | precision {row['cv_precision']:.4f}")

    # ---------------------------------------------------------------- 5. final fit on all TRAIN rows
    t0 = time.time()
    model.fit(X, y, **fit_params)
    row["final_fit_s"] = round(time.time() - t0, 1)
    MODELS_DIR.joinpath(variant).mkdir(parents=True, exist_ok=True)
    bundle = {
        "name": spec.name, "label": spec.label, "family": spec.family, "variant": variant,
        "drop": list(drop), "pipeline": model, "threshold": threshold,
        "best_params": best, "features_seen": list(model[:-1].get_feature_names_out()),
        "cv_metrics": {m: row[f"cv_{m}"] for m in METRICS},
        "train_rows": len(X), "train_ids_sha256": json.loads(MANIFEST_JSON.read_text())["train_ids_sha256"],
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, MODELS_DIR / variant / f"{spec.name}.joblib", compress=3)
    log(f"  saved    models/{variant}/{spec.name}.joblib  (final fit {row['final_fit_s']}s)")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MAIN_MODELS + ["dummy"], choices=list(SPECS))
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    cfg = VARIANTS[args.variant]
    X_train, _, y_train, _ = load_split(exclude_undocumented=cfg["exclude_undocumented"])  # test discarded
    log(f"variant={args.variant}  drop={cfg['drop'] or 'none'}  train rows={len(X_train):,}  "
        f"default rate={y_train.mean():.4f}")

    rows = []
    for name in args.models:
        log(f"{SPECS[name].label}")
        rows.append(train_one(SPECS[name], X_train, y_train, args.variant, cfg["drop"], args.n_jobs))

    # merge into the variant's summary table (re-running one model replaces only its row)
    path = MODELING_DIR / args.variant / "cv_summary.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    order = {m: i for i, m in enumerate(MAIN_MODELS + ["dummy"])}
    new = new.sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)
    new.to_csv(path, index=False)

    cols = ["label", "family", "threshold", "cv_roc_auc", "cv_pr_auc", "cv_f1", "cv_recall", "cv_precision",
            "cv_accuracy", "cv_f1_at_0.5"]
    print("\nCross-validation summary (training set, 5 folds, mean):")
    print(new[cols].to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
