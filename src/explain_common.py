"""Shared setup for Phase 3 (explainability). Every explain_*.py script imports from here.

Anything that must be IDENTICAL across methods and models lives in this file: the frozen models,
the reference data, the explained rows, the local cases, feature groups, colors.

Rules
-----
* Models are the frozen Phase 2 bundles (models/full/*.joblib). Nothing here changes them. The only
  refits in Phase 3 are the LR/LDA bootstrap in explain_intrinsic.py, which refits on resamples of
  the TRAINING set to measure coefficient stability; those refits are never saved as models.
* Reference ("background") data for SHAP, LIME and PDP comes from TRAIN only.
* Explained rows and local cases come from TEST. That is allowed now: the test evaluation is
  finished and locked, and explaining a model does not change it.
* Every post-hoc method (SHAP, LIME, PDP, permutation importance) explains P(default) of the full
  pipeline in the ORIGINAL 23-feature space. Explanations are therefore comparable across all six
  models and readable in NT$, months and category codes, not in scaled or one-hot columns.
* Probability scales differ between models: the SVM is calibrated (mean P ~0.22) while the
  class-weighted models are pushed up (mean P ~0.45). Compare SHAP magnitudes WITHIN a model, and
  compare models through rankings or shares of total attribution, never raw values.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BILL_COLS, EDUCATION_LABELS, FEATURES, FIGURES_DIR, ID_COL, MARRIAGE_LABELS,  # noqa: E402
                    MODELS_DIR, OUTPUTS_DIR, PAY_COLS, PAYAMT_COLS, SEED, SEX_LABELS, TARGET)
from data_prep import load_split  # noqa: E402
from models import MAIN_MODELS, load_bundle  # noqa: E402

EXPLAIN_DIR = OUTPUTS_DIR / "explain"
PRED_CSV = OUTPUTS_DIR / "evaluation" / "predictions_full.csv"

# ------------------------------------------------------------------ sizes (cost is driven by the SVM)
N_BACKGROUND = 50            # SHAP masker rows, sampled from TRAIN
N_PDP_REFERENCE = 1000       # PDP / ICE reference rows, sampled from TRAIN
N_EXPLAIN = 200              # TEST rows explained with SHAP (stratified sample)
N_LIME = 100                 # the first 100 of those rows are also explained with LIME
SHAP_PERMUTATIONS = 10       # antithetic permutation passes per row (global SHAP)
SHAP_PERMUTATIONS_LOCAL = 50 # more passes for the six local cases (lower estimator noise)
LIME_SAMPLES = 5000          # LIME default
TOP_K = 5                    # "top features" used in agreement / stability summaries

# ------------------------------------------------------------------ features
GROUPS = {
    "Repayment status": PAY_COLS,
    "Bill amounts": BILL_COLS,
    "Payment amounts": PAYAMT_COLS,
    "Credit limit": ["LIMIT_BAL"],
    "Sex and age": ["SEX", "AGE"],
    "Education and marriage": ["EDUCATION", "MARRIAGE"],
}
FEATURE_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}
CATEGORICAL_LABELS = {"SEX": SEX_LABELS, "EDUCATION": EDUCATION_LABELS, "MARRIAGE": MARRIAGE_LABELS}
SENSITIVE_FEATURES = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]

# Domain expectation used by the sanity check: +1 = higher value should raise P(default),
# -1 = should lower it, 0 = no clear prior (or a U-shape), None = categorical.
EXPECTED_DIRECTION = {
    **{c: +1 for c in PAY_COLS},          # later payment -> more risk
    "LIMIT_BAL": -1,                      # banks give larger limits to safer clients
    **{c: -1 for c in PAYAMT_COLS},       # paying more -> less risk
    **{c: 0 for c in BILL_COLS},          # a high bill can mean high usage or a high limit
    "AGE": 0,                             # U-shaped default rate in the EDA
    "SEX": None, "EDUCATION": None, "MARRIAGE": None,
}

# ------------------------------------------------------------------ styling (same system as eda.py)
MODEL_COLORS = dict(zip(MAIN_MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))


def model_linestyle(name: str) -> str:
    return "-" if name in ("logreg", "tree", "lda") else (0, (5, 2))   # dashed = black-box


# ------------------------------------------------------------------ models and predictions
@lru_cache(maxsize=None)
def bundle(name: str, variant: str = "full") -> dict:
    return load_bundle(MODELS_DIR / variant / f"{name}.joblib")


def label(name: str) -> str:
    return bundle(name)["label"]


def as_frame(X) -> pd.DataFrame:
    """Rows in the original 23-column layout, whatever the caller passes (DataFrame or array)."""
    if isinstance(X, pd.DataFrame):
        return X[FEATURES]
    return pd.DataFrame(np.asarray(X, dtype=float).reshape(-1, len(FEATURES)), columns=FEATURES)


def make_predict(name: str, variant: str = "full"):
    """f(X) -> P(default), the exact frozen model, in the original 23-feature space.

    The SVM has 15,251 support vectors and libsvm scores only ~1,400 rows/s, which makes SHAP and
    LIME impractical. For it, f() recomputes the SAME calibrated RBF model with vectorized numpy
    (kernel -> dual coefficients -> Platt sigmoid). It is checked against the pipeline below and
    matches it to ~1e-10, at ~4x the speed. Every other model calls its pipeline directly.
    """
    b = bundle(name, variant)
    pipe = b["pipeline"]
    if name != "svm":
        def f(X):
            return pipe.predict_proba(as_frame(X))[:, 1]
        return f

    cal = pipe[-1].calibrated_classifiers_[0]
    svc, sigmoid = cal.estimator, cal.calibrators[0]
    sv, coef, b0, gamma = svc.support_vectors_, svc.dual_coef_.ravel(), svc.intercept_[0], svc._gamma
    sv_sq = (sv ** 2).sum(1)
    prep = pipe[:-1]

    def f(X):
        Xt = prep.transform(as_frame(X)).to_numpy(dtype=float)
        out = np.empty(len(Xt))
        for s in range(0, len(Xt), 2048):
            A = Xt[s:s + 2048]
            d2 = (A ** 2).sum(1)[:, None] + sv_sq[None, :] - 2.0 * A @ sv.T
            out[s:s + 2048] = np.exp(-gamma * np.maximum(d2, 0.0)) @ coef + b0
        return sigmoid.predict(out)

    X_check = load_data()[1].iloc[:500]
    err = np.abs(f(X_check) - pipe.predict_proba(X_check)[:, 1]).max()
    if err > 1e-8:
        raise RuntimeError(f"fast SVM predictor differs from the pipeline (max error {err:.2e})")
    return f


# ------------------------------------------------------------------ data
@lru_cache(maxsize=None)
def load_data():
    """(X_train, X_test, y_train, y_test) from the shared split."""
    return load_split()


def background(n: int = N_BACKGROUND, seed: int = SEED) -> pd.DataFrame:
    """Reference rows from TRAIN (random sample, fixed seed)."""
    return load_data()[0].sample(n, random_state=seed)


@lru_cache(maxsize=None)
def explained_rows() -> tuple[pd.DataFrame, pd.Series]:
    """The N_EXPLAIN test rows explained globally (stratified by the actual outcome, fixed seed)."""
    _, X_test, _, y_test = load_data()
    _, idx = train_test_split(X_test.index, test_size=N_EXPLAIN, stratify=y_test, random_state=SEED)
    idx = sorted(idx)
    return X_test.loc[idx], y_test.loc[idx]


# ------------------------------------------------------------------ local cases (chosen by a fixed rule)
CASE_RULES = {
    "TP": "defaulted; all six models flagged it (typical member of that group)",
    "TN": "did not default; no model flagged it (typical member)",
    "FN": "defaulted; all six models missed it (typical member)",
    "FP": "did not default; all six models flagged it (typical member)",
    "DISAGREE": "the three interpretable models and the three black-box models predict opposite labels (typical member)",
    "BORDERLINE": "every model is close to its own threshold (smallest mean distance in percentile terms)",
}


@lru_cache(maxsize=None)
def local_cases() -> pd.DataFrame:
    """Six test clients, picked by rules fixed BEFORE looking at any explanation.

    Groups are defined by consensus across all six models, so each case means the same thing for
    every model. Within a group we take the 'typical' member: the client whose average percentile
    rank of P(default) across models is closest to the group's median (not the most extreme one,
    which avoids cherry-picking odd rows).
    """
    _, X_test, _, y_test = load_data()
    pred = pd.read_csv(PRED_CSV).set_index(ID_COL)
    ranks = pd.DataFrame({m: pred[f"proba_{m}"].rank(pct=True) for m in MAIN_MODELS})
    labels = pd.DataFrame({m: pred[f"pred_{m}"] for m in MAIN_MODELS})
    n_pos = labels.sum(axis=1)
    mean_rank = ranks.mean(axis=1)
    y = pred["y"]

    def typical(mask: pd.Series, score: pd.Series) -> tuple[int, int]:
        s = score[mask]
        return int((s - s.median()).abs().sort_values(kind="stable").index[0]), int(mask.sum())

    interp = labels[["logreg", "tree", "lda"]].sum(axis=1)
    black = labels[["rf", "svm", "mlp"]].sum(axis=1)
    disagree = ((interp == 3) & (black == 0)) | ((interp == 0) & (black == 3))
    gap = (ranks[["rf", "svm", "mlp"]].mean(axis=1) - ranks[["logreg", "tree", "lda"]].mean(axis=1)).abs()
    thr_pct = {m: (pred[f"proba_{m}"] < bundle(m)["threshold"]).mean() for m in MAIN_MODELS}
    dist = pd.DataFrame({m: (ranks[m] - thr_pct[m]).abs() for m in MAIN_MODELS}).mean(axis=1)

    picks = {
        "TP": typical((y == 1) & (n_pos == 6), mean_rank),
        "TN": typical((y == 0) & (n_pos == 0), mean_rank),
        "FN": typical((y == 1) & (n_pos == 0), mean_rank),
        "FP": typical((y == 0) & (n_pos == 6), mean_rank),
        "DISAGREE": typical(disagree, gap),
        "BORDERLINE": (int(dist.sort_values(kind="stable").index[0]), 1),
    }
    rows = []
    for case, (cid, size) in picks.items():
        row = {"case": case, ID_COL: cid, "group_size": size, "rule": CASE_RULES[case], TARGET: int(y[cid])}
        for m in MAIN_MODELS:
            row[f"proba_{m}"] = round(float(pred.loc[cid, f"proba_{m}"]), 4)
            row[f"pred_{m}"] = int(labels.loc[cid, m])
        row.update(X_test.loc[cid, FEATURES].to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ small helpers
def describe_value(feature: str, value) -> str:
    """'EDUCATION = university', 'PAY_0 = 2', 'LIMIT_BAL = 50,000' (for figure labels)."""
    if feature in CATEGORICAL_LABELS:
        return f"{feature} = {CATEGORICAL_LABELS[feature].get(int(value), value)}"
    v = float(value)
    return f"{feature} = {v:,.0f}" if abs(v) >= 1000 else f"{feature} = {v:g}"


def save_fig(fig, name: str) -> Path:
    import matplotlib.pyplot as plt
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")
    return path


def out_dir(sub: str) -> Path:
    d = EXPLAIN_DIR / sub
    d.mkdir(parents=True, exist_ok=True)
    return d
