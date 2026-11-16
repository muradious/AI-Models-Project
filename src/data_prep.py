"""Phase 1: load the raw file, clean it with FIXED rules, make ONE stratified split, save it.

Run once, by the Data Lead (from the Code/ folder):
    python src/data_prep.py

Everyone else loads the saved split with load_split() and never re-splits.

Leakage rules followed here
---------------------------
* Every cleaning step is a fixed rule (recode a code, drop an exact duplicate row). None of
  them learns a statistic (mean, median, mode...) from the data, so doing them before the
  split cannot leak information from test rows into training.
* Anything that DOES learn from data (scaling, encoding, imputing, resampling) lives in
  preprocessing.py inside a Pipeline and is fitted on training folds only.
* The split is created once, saved, and verified against a manifest on every load.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    AGE_BINS, AGE_LABELS, CATEGORY_LEVELS, EDUCATION_LABELS, EDUCATION_OTHER,
    EDUCATION_UNDOCUMENTED, FEATURES, FLAG_COL, ID_COL, MANIFEST_JSON, MARRIAGE_LABELS,
    MARRIAGE_OTHER, MARRIAGE_UNDOCUMENTED, PROCESSED_DIR, RAW_TARGET, RAW_XLS, SEED,
    SEX_LABELS, TARGET, TEST_CSV, TEST_SIZE, TRAIN_CSV,
)


# ------------------------------------------------------------------ loading
def load_raw(path: Path = RAW_XLS) -> pd.DataFrame:
    """Read the UCI .xls. Row 0 holds generic X1..X23 labels, so the real header is row 1."""
    df = pd.read_excel(path, header=1)
    expected = [ID_COL] + FEATURES + [RAW_TARGET]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns in {path}:\n{list(df.columns)}")
    return df


# ------------------------------------------------------------------ cleaning
def clean(raw: pd.DataFrame):
    """Apply the fixed cleaning rules. Returns (clean_df indexed by ID, log dict for the report)."""
    df = raw.rename(columns={RAW_TARGET: TARGET}).set_index(ID_COL).copy()
    log = {"rows_raw": int(len(df)), "missing_values": int(df.isna().sum().sum())}

    # Hidden missing values: zeros that cannot be real. Zero bills / zero payments are valid
    # (no spending, no payment), but a zero credit limit or a zero age would not be.
    log["min_LIMIT_BAL"] = int(df["LIMIT_BAL"].min())
    log["min_AGE"] = int(df["AGE"].min())
    log["invalid_zero_limit_or_age"] = int(((df["LIMIT_BAL"] <= 0) | (df["AGE"] <= 0)).sum())

    # Negative bill amounts are credit balances (overpayment), not errors: kept as they are.
    bill_cols = [c for c in df.columns if c.startswith("BILL_AMT")]
    log["rows_with_negative_bill"] = int((df[bill_cols] < 0).any(axis=1).sum())

    # Undocumented category codes -> merged into the documented "other" level.
    edu_bad = df["EDUCATION"].isin(EDUCATION_UNDOCUMENTED)
    mar_bad = df["MARRIAGE"].isin(MARRIAGE_UNDOCUMENTED)
    df[FLAG_COL] = edu_bad | mar_bad
    log["undocumented_codes"] = {
        **{f"EDUCATION_{c}": int((df["EDUCATION"] == c).sum()) for c in EDUCATION_UNDOCUMENTED},
        **{f"MARRIAGE_{c}": int((df["MARRIAGE"] == c).sum()) for c in MARRIAGE_UNDOCUMENTED},
        "rows_affected": int(df[FLAG_COL].sum()),
    }
    df.loc[edu_bad, "EDUCATION"] = EDUCATION_OTHER
    df.loc[mar_bad, "MARRIAGE"] = MARRIAGE_OTHER

    # Exact duplicates (same 23 features AND same target). Each has its own ID, but identical
    # copies can end up on both sides of the split and inflate test scores, so we keep the first.
    dup = df.duplicated(subset=FEATURES + [TARGET], keep="first")
    log["exact_duplicates_removed"] = int(dup.sum())
    df = df[~dup]

    # Same features but different outcome: genuinely ambiguous rows. Kept, only counted.
    n_outcomes = df.groupby(FEATURES)[TARGET].nunique()
    log["feature_groups_with_conflicting_target"] = int((n_outcomes > 1).sum())

    # Final validation: only documented levels remain.
    for col, levels in CATEGORY_LEVELS.items():
        bad = sorted(set(df[col].unique()) - set(levels))
        if bad:
            raise ValueError(f"{col} still has unexpected values: {bad}")

    log["rows_clean"] = int(len(df))
    log["default_rate"] = round(float(df[TARGET].mean()), 4)
    return df[FEATURES + [TARGET, FLAG_COL]], log


# ------------------------------------------------------------------ splitting
def make_split(df: pd.DataFrame):
    """ONE stratified split, fixed seed. Returns (train_df, test_df), both sorted by ID."""
    train_ids, test_ids = train_test_split(
        df.index, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    return df.loc[train_ids].sort_index(), df.loc[test_ids].sort_index()


def _ids_hash(index) -> str:
    return hashlib.sha256(",".join(map(str, sorted(index))).encode()).hexdigest()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ the shared entry point
def load_split(exclude_undocumented: bool = False, verify: bool = True):
    """Load the saved split. Use this in every notebook; never call train_test_split yourself.

    Returns X_train, X_test, y_train, y_test (index = client ID, X has the 23 model features).
    exclude_undocumented=True drops the rows that had an undocumented EDUCATION/MARRIAGE code
    from BOTH sets, for the sensitivity check (same split, fewer rows).
    """
    train = pd.read_csv(TRAIN_CSV, index_col=ID_COL)
    test = pd.read_csv(TEST_CSV, index_col=ID_COL)
    if verify:
        manifest = json.loads(MANIFEST_JSON.read_text())
        if _ids_hash(train.index) != manifest["train_ids_sha256"] or _ids_hash(test.index) != manifest["test_ids_sha256"]:
            raise RuntimeError("train.csv / test.csv do not match split_manifest.json. Re-pull the shared split.")
    if exclude_undocumented:
        train, test = train[~train[FLAG_COL]], test[~test[FLAG_COL]]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def audit_groups(X: pd.DataFrame) -> pd.DataFrame:
    """Readable sensitive-group labels for the fairness audit, aligned to X's index.

    These are for REPORTING groups only. Never feed them to a model.
    """
    return pd.DataFrame(
        {
            "SEX": X["SEX"].map(SEX_LABELS),
            "AGE_GROUP": pd.cut(X["AGE"], bins=AGE_BINS, labels=AGE_LABELS).astype(str),
            "EDUCATION": X["EDUCATION"].map(EDUCATION_LABELS),
            "MARRIAGE": X["MARRIAGE"].map(MARRIAGE_LABELS),
        },
        index=X.index,
    )


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing split (the group must then all pull the new files)")
    args = ap.parse_args()

    if MANIFEST_JSON.exists() and not args.overwrite:
        raise SystemExit(f"A split already exists in {PROCESSED_DIR}.\n"
                         "Everyone must use the same one. Use --overwrite only if you mean to replace it.")

    raw = load_raw()
    df, log = clean(raw)
    train, test = make_split(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cols = FEATURES + [TARGET, FLAG_COL]
    train[cols].to_csv(TRAIN_CSV, index_label=ID_COL)
    test[cols].to_csv(TEST_CSV, index_label=ID_COL)

    manifest = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "stratified_on": TARGET,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "default_rate_train": round(float(train[TARGET].mean()), 4),
        "default_rate_test": round(float(test[TARGET].mean()), 4),
        "train_ids_sha256": _ids_hash(train.index),
        "test_ids_sha256": _ids_hash(test.index),
        "raw_file_sha256": _file_hash(RAW_XLS),
        "versions": {"pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "cleaning": log,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))

    print("Cleaning log:")
    print(json.dumps(log, indent=2))
    print(f"\nTrain: {len(train):,} rows, default rate {manifest['default_rate_train']:.4f}")
    print(f"Test:  {len(test):,} rows, default rate {manifest['default_rate_test']:.4f}")
    print(f"Saved to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
