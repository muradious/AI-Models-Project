"""Phase 2, last step: score every frozen model on the TEST set, once.

    python src/evaluate.py --dry-run    # rehearsal on 20% of TRAINING rows; test.csv is never opened
    python src/evaluate.py --confirm    # the real, single test evaluation of all pre-registered variants

Rules this script enforces
--------------------------
* It runs only when EVERY pre-registered variant in models.VARIANTS has all six bundles, so no
  variant can be added "after looking" at test results.
* Nothing is tuned here: each model uses its own frozen CV threshold from train.py.
* The real run writes outputs/evaluation/evaluation_lock.json with the SHA-256 of every bundle.
  Re-running with the same bundles reproduces identical numbers and is allowed. Re-running after
  any bundle changed is refused: it would mean a model was changed after seeing test results.
* The dry run uses a stratified 20% sample of TRAINING rows (which the models were fitted on, so its
  numbers are optimistic and meaningless). It only proves the code runs end to end before the real,
  single run. Its outputs go to outputs/evaluation_dryrun/ and are never reported.

Outputs (outputs/evaluation/):
  test_metrics.csv          one row per (variant, model): metrics, 95% bootstrap CIs, confusion counts, CV values
  pairwise_full.csv         paired bootstrap differences between every two models (full variant)
  unaware_vs_full.csv       same model with vs without SEX/AGE, same test rows (fairness extension)
  nodoc_vs_full.csv         same model trained with vs without undocumented-code rows, same test rows
  predictions_<variant>.csv P(default) and 0/1 decision per test client (input for fairness + explainability)
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, FLAG_COL, ID_COL, MANIFEST_JSON, MODELING_DIR, MODELS_DIR, OUTPUTS_DIR, SEED, TARGET, TRAIN_CSV  # noqa: E402
from data_prep import _ids_hash, load_split  # noqa: E402
from models import MAIN_MODELS, VARIANTS, load_bundle, predict_proba  # noqa: E402
from train import score_all  # noqa: E402

N_BOOT = 1000
BOOT_METRICS = ["roc_auc", "pr_auc", "f1", "recall", "precision", "accuracy"]
ALL_MODELS = MAIN_MODELS + ["dummy"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ data
def eval_rows(exclude_undocumented: bool, dry_run: bool):
    """(X, y) the models are scored on. Real run: the saved test set. Dry run: 20% of TRAIN."""
    if dry_run:
        train = pd.read_csv(TRAIN_CSV, index_col=ID_COL)          # test.csv is not opened
        if exclude_undocumented:
            train = train[~train[FLAG_COL]]
        _, idx = train_test_split(train.index, test_size=0.2, stratify=train[TARGET], random_state=SEED)
        d = train.loc[sorted(idx)]
        return d[FEATURES], d[TARGET]
    _, X_test, _, y_test = load_split(exclude_undocumented=exclude_undocumented)
    return X_test, y_test


# ------------------------------------------------------------------ bootstrap
def boot(y: np.ndarray, p: np.ndarray, t: float, idx: np.ndarray) -> np.ndarray:
    """(N_BOOT, len(BOOT_METRICS)) metric values on resampled rows. Same idx => paired comparisons."""
    out = np.empty((len(idx), len(BOOT_METRICS)))
    for b, ib in enumerate(idx):
        s = score_all(y[ib], p[ib], t)
        out[b] = [s[m] for m in BOOT_METRICS]
    return out


def ci(a: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def diff_table(boots: dict, pairs, rowset: str) -> pd.DataFrame:
    """Paired differences (a - b) with 95% CI; 'clear' = the CI excludes 0."""
    rows = []
    for a, b, label in pairs:
        d = boots[a] - boots[b]
        for j, m in enumerate(BOOT_METRICS[:5]):
            lo, hi = ci(d[:, j])
            rows.append({"rows": rowset, "comparison": label, "metric": m, "diff": round(float(np.median(d[:, j])), 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4), "clear_difference": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="rehearse on training rows; never opens test.csv")
    mode.add_argument("--confirm", action="store_true", help="run THE test evaluation")
    args = ap.parse_args()

    out = OUTPUTS_DIR / ("evaluation_dryrun" if args.dry_run else "evaluation")
    out.mkdir(parents=True, exist_ok=True)

    # every pre-registered variant must be complete before anything is scored
    paths = {(v, m): MODELS_DIR / v / f"{m}.joblib" for v in VARIANTS for m in ALL_MODELS}
    missing = [f"{v}/{m}" for (v, m), p in paths.items() if not p.exists()]
    if missing:
        raise SystemExit(f"Not every pre-registered variant is trained yet, missing: {missing}\n"
                         "Train them with src/train.py --variant <name> first.")
    hashes = {f"{v}/{m}": sha256(p) for (v, m), p in paths.items()}

    lock_path = out / "evaluation_lock.json"
    if args.confirm and lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock["bundle_sha256"] != hashes:
            changed = sorted(k for k in hashes if lock["bundle_sha256"].get(k) != hashes[k])
            raise SystemExit("REFUSED: the test set was already used on " + lock["evaluated_at"] +
                             f" and these bundles changed since then: {changed}.\n"
                             "Changing models after seeing test results turns the test set into a validation set. "
                             "Report the original results (or document the change explicitly in the report).")
        print(f"Re-running the evaluation of {lock['evaluated_at']} with identical bundles (reproduction only).")

    bundles = {k: load_bundle(p) for k, p in paths.items()}
    cv = {v: pd.read_csv(MODELING_DIR / v / "cv_summary.csv").set_index("model") for v in VARIANTS}

    rowsets = {  # name of the row set -> exclude_undocumented
        "full": VARIANTS["full"]["exclude_undocumented"],
        "nodoc_rows": True,
    }
    data = {name: eval_rows(flag, args.dry_run) for name, flag in rowsets.items()}
    # which bundles are scored on which rows
    plan = [("full", v, m) for v in VARIANTS if not VARIANTS[v]["exclude_undocumented"] for m in ALL_MODELS]
    plan += [("nodoc_rows", v, m) for v in ("full", "full_nodoc") for m in ALL_MODELS]

    rng = np.random.default_rng(SEED)
    idx = {name: rng.integers(0, len(y), size=(N_BOOT, len(y))) for name, (_, y) in data.items()}

    metric_rows, boots, preds = [], {}, {}
    for rowset, variant, model in plan:
        X, y = data[rowset]
        b = bundles[(variant, model)]
        p = predict_proba(b, X)
        t = b["threshold"]
        yv = y.to_numpy()
        pred = (p >= t).astype(int)
        boots[(rowset, variant, model)] = bt = boot(yv, p, t, idx[rowset])
        s = score_all(yv, p, t)
        row = {"rows": rowset, "variant": variant, "model": model, "label": b["label"], "family": b["family"],
               "threshold": t, "n": len(yv), "positives": int(yv.sum()),
               **{m: round(v, 4) for m, v in s.items()},
               "tn": int(((pred == 0) & (yv == 0)).sum()), "fp": int(((pred == 1) & (yv == 0)).sum()),
               "fn": int(((pred == 0) & (yv == 1)).sum()), "tp": int(((pred == 1) & (yv == 1)).sum())}
        for j, m in enumerate(BOOT_METRICS):
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = (round(c, 4) for c in ci(bt[:, j]))
        for m in ("roc_auc", "pr_auc", "f1", "recall", "precision", "accuracy"):
            row[f"cv_{m}"] = cv[variant].loc[model, f"cv_{m}"]
        metric_rows.append(row)
        if rowset == "full" or variant == "full_nodoc":
            preds.setdefault(variant, pd.DataFrame({ID_COL: X.index, "y": yv}))
            preds[variant][f"proba_{model}"] = p
            preds[variant][f"pred_{model}"] = pred

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    for v, df in preds.items():
        df.to_csv(out / f"predictions_{v}.csv", index=False)

    label = {m: bundles[("full", m)]["label"] for m in ALL_MODELS}
    diff_table(boots, [(("full", "full", a), ("full", "full", b), f"{label[a]} - {label[b]}")
                       for a, b in combinations(MAIN_MODELS, 2)], "full").to_csv(out / "pairwise_full.csv", index=False)
    diff_table(boots, [(("full", "unaware", m), ("full", "full", m), f"{label[m]}: unaware - full")
                       for m in MAIN_MODELS], "full").to_csv(out / "unaware_vs_full.csv", index=False)
    diff_table(boots, [(("nodoc_rows", "full_nodoc", m), ("nodoc_rows", "full", m), f"{label[m]}: nodoc - full")
                       for m in MAIN_MODELS], "nodoc_rows").to_csv(out / "nodoc_vs_full.csv", index=False)

    if args.confirm and not lock_path.exists():
        lock_path.write_text(json.dumps({
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "test_ids_sha256": json.loads(MANIFEST_JSON.read_text())["test_ids_sha256"],
            "test_ids_sha256_check": _ids_hash(data["full"][0].index),
            "n_boot": N_BOOT, "seed": SEED, "variants": list(VARIANTS), "bundle_sha256": hashes,
        }, indent=2))

    tag = "DRY RUN on training rows (numbers are optimistic and must NOT be reported)" if args.dry_run else "TEST SET"
    show = metrics[(metrics["rows"] == "full")]
    cols = ["variant", "label", "threshold", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "f1",
            "recall", "precision", "accuracy", "cv_roc_auc", "cv_f1"]
    print(f"\n=== {tag} ===")
    print(show[cols].to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
