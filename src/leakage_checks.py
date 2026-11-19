"""Automated leakage and consistency checks. Run after data_prep.py and after any change to it.

    python src/leakage_checks.py

Exits with a non-zero status if any check fails, so it can also run in CI or before a commit.
Put the printed table in the report's "Data & Preprocessing" section as evidence of a leak-free setup.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CATEGORICAL, CATEGORY_LEVELS, FEATURES, MANIFEST_JSON, NUMERIC, SEED, TARGET  # noqa: E402
from data_prep import load_split  # noqa: E402
from preprocessing import build_pipeline, build_preprocessor, make_cv  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    manifest = json.loads(MANIFEST_JSON.read_text())
    X_train, X_test, y_train, y_test = load_split()  # also verifies the ID hashes
    check("Saved split matches split_manifest.json", True, f"{len(X_train):,} train / {len(X_test):,} test")

    # 1. The two sets must not share any client
    overlap = X_train.index.intersection(X_test.index)
    check("No client ID appears in both train and test", len(overlap) == 0, f"{len(overlap)} shared")
    check("Train + test = all clean rows", len(X_train) + len(X_test) == manifest["cleaning"]["rows_clean"])

    # 2. Identical rows on both sides would inflate test scores
    tr = X_train.assign(**{TARGET: y_train}).drop_duplicates()
    te = X_test.assign(**{TARGET: y_test}).drop_duplicates()
    exact = tr.merge(te, on=FEATURES + [TARGET], how="inner")
    check("No identical (features + target) row in both train and test", len(exact) == 0, f"{len(exact)} shared")
    same_features = X_train.drop_duplicates().merge(X_test.drop_duplicates(), on=FEATURES, how="inner")
    print(f"       info: {len(same_features)} feature-vectors appear in both sets (different outcomes; ambiguous, not removable)")

    # 3. Stratification
    gap = abs(y_train.mean() - y_test.mean())
    check("Class balance preserved by the stratified split", gap < 0.002,
          f"train {y_train.mean():.4f} vs test {y_test.mean():.4f}")

    # 4. Cleaning left only documented levels, no missing values
    levels_ok = all(set(X[c].unique()) <= set(CATEGORY_LEVELS[c]) for X in (X_train, X_test) for c in CATEGORICAL)
    check("Only documented EDUCATION / MARRIAGE / SEX levels remain", levels_ok)
    check("No missing values in features or target",
          int(X_train.isna().sum().sum() + X_test.isna().sum().sum() + y_train.isna().sum() + y_test.isna().sum()) == 0)
    check("Feature columns are the 23 expected, in order", list(X_train.columns) == FEATURES and len(FEATURES) == 23)

    # 5. The preprocessor learns from TRAIN only
    prep = build_preprocessor(scale=True).fit(X_train)
    scaler = prep.named_transformers_["num"]
    train_means = X_train[NUMERIC].mean().to_numpy()
    all_means = pd.concat([X_train, X_test])[NUMERIC].mean().to_numpy()
    check("Scaler statistics equal the TRAIN means", np.allclose(scaler.mean_, train_means))
    check("Scaler statistics differ from the train+test means (test data not used)",
          not np.allclose(scaler.mean_, all_means, rtol=0, atol=1e-9))
    Xt = prep.transform(X_test)
    check("Test set transforms without errors or NaNs", Xt.shape[0] == len(X_test) and not Xt.isna().any().any(),
          f"{Xt.shape[1]} columns after encoding")

    # 6. Cross-validation refits preprocessing on each fold's training part
    fold_train, _ = next(iter(make_cv().split(X_train, y_train)))
    pipe = build_pipeline(LogisticRegression(max_iter=500), scale=True)
    fitted = clone(pipe).fit(X_train.iloc[fold_train], y_train.iloc[fold_train])
    fold_scaler = fitted.named_steps["prep"].named_transformers_["num"]
    check("A pipeline fitted on a CV fold uses that fold's statistics, not the whole training set's",
          np.allclose(fold_scaler.mean_, X_train.iloc[fold_train][NUMERIC].mean().to_numpy())
          and not np.allclose(fold_scaler.mean_, train_means, rtol=0, atol=1e-9))

    # 7. Every pipeline variant runs end to end on a small subsample, test set untouched
    sub_idx, _ = train_test_split(np.arange(len(X_train)), train_size=5000, stratify=y_train, random_state=SEED)
    Xs, ys = X_train.iloc[sub_idx], y_train.iloc[sub_idx]
    for resample in (None, "undersample", "oversample", "smote"):
        p = build_pipeline(LogisticRegression(max_iter=500), scale=True, resample=resample).fit(Xs, ys)
        proba = p.predict_proba(X_test)[:, 1]
        check(f"Pipeline resample={resample!s:<11} fits on train and predicts the full, un-resampled test set",
              len(proba) == len(X_test) and np.isfinite(proba).all())
    unscaled = build_pipeline(LogisticRegression(max_iter=500), scale=False).fit(Xs, ys)
    check("Pipeline scale=False (for trees) runs", len(unscaled.predict(X_test)) == len(X_test))

    # 7b. Fairness-through-unawareness pipelines must really ignore SEX and AGE
    unaware = build_pipeline(LogisticRegression(max_iter=500), scale=True, drop=("SEX", "AGE")).fit(Xs, ys)
    seen = list(unaware.named_steps["prep"].get_feature_names_out())
    X_flip = X_test.assign(SEX=3 - X_test["SEX"], AGE=X_test["AGE"].sample(frac=1, random_state=SEED).to_numpy())
    check("Unaware pipeline (drop SEX, AGE) never sees them and ignores changes to them",
          not any(c == "AGE" or c.startswith("SEX") for c in seen)
          and np.allclose(unaware.predict_proba(X_test), unaware.predict_proba(X_flip)),
          f"{len(seen)} columns after encoding")

    # 8. SMOTE must keep the category codes valid and balance the classes (training fold only)
    smote_pipe = build_pipeline(LogisticRegression(max_iter=500), scale=True, resample="smote")
    res = ImbPipeline(smote_pipe.steps[:2])  # scaler/codes stage + SMOTENC
    Xr, yr = res.fit_resample(Xs, ys)
    codes_ok = all(set(np.unique(Xr[c].astype(float))) <= set(map(float, CATEGORY_LEVELS[c])) for c in CATEGORICAL)
    check("SMOTE keeps SEX / EDUCATION / MARRIAGE codes valid (no impossible dummy mixes)", codes_ok)
    check("SMOTE balances the classes in the training fold", abs(yr.mean() - 0.5) < 0.01, f"default share {yr.mean():.3f}")

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
