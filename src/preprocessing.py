"""Preprocessing pipelines shared by every model, so results stay comparable.

Everything that LEARNS from data (scaling, one-hot encoding, resampling) lives inside the
Pipeline. cross_val_score / GridSearchCV refit the whole Pipeline on each training fold, and
the test set is only ever passed through .predict(), so nothing leaks.

Typical use:
    from data_prep import load_split
    from preprocessing import build_pipeline, make_cv
    X_train, X_test, y_train, y_test = load_split()

    # models that need scaled inputs (LogReg, LDA, SVM, MLP):
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000), scale=True)
    # scale-invariant models (Decision Tree, Random Forest): rules/plots stay in original units
    tree = build_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), scale=False)

    GridSearchCV(pipe, param_grid, cv=make_cv(), scoring="roc_auc").fit(X_train, y_train)
"""
import sys
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CATEGORICAL, CATEGORY_LEVELS, N_SPLITS, NUMERIC, SEED  # noqa: E402


def _columns(drop=()) -> tuple[list[str], list[str]]:
    """Numeric and categorical columns the model may use, after removing `drop`."""
    drop = set(drop)
    unknown = drop - set(NUMERIC) - set(CATEGORICAL)
    if unknown:
        raise ValueError(f"Cannot drop unknown columns: {sorted(unknown)}")
    return [c for c in NUMERIC if c not in drop], [c for c in CATEGORICAL if c not in drop]


def _onehot(categorical=CATEGORICAL) -> OneHotEncoder:
    # Fixed levels (not learned from data). A binary column (SEX) becomes one column, SEX_2.
    return OneHotEncoder(
        categories=[CATEGORY_LEVELS[c] for c in categorical],
        drop="if_binary", handle_unknown="ignore", sparse_output=False,
    )


def build_preprocessor(scale: bool = True, drop=()) -> ColumnTransformer:
    """Scale numeric columns (optional) and one-hot encode SEX, EDUCATION, MARRIAGE.

    Output is a DataFrame with readable column names (needed by SHAP / LIME plots).
    scale=False leaves numeric columns in original units, which is what you want for trees.
    drop: columns the model must NOT see (e.g. ("SEX", "AGE") for the fairness-through-unawareness
          models). They are discarded by the ColumnTransformer, so the pipeline still accepts the
          full 23-column X and those columns have exactly zero effect on its predictions.
    """
    num, cat = _columns(drop)
    parts = [("num", StandardScaler() if scale else "passthrough", num)]
    if cat:
        parts.append(("cat", _onehot(cat), cat))
    pre = ColumnTransformer(parts, verbose_feature_names_out=False)  # remainder="drop"
    pre.set_output(transform="pandas")
    return pre


def build_pipeline(estimator, scale: bool = True, resample: str | None = None, drop=()):
    """Preprocessing + (optional resampling) + estimator, as ONE object.

    resample: None (recommended: use class_weight on the estimator instead),
              "undersample", "oversample" (random duplicates), or "smote" (synthetic points).
    Resampling happens only when fitting, and only on the rows of the current training fold.
    The validation fold and the test set are never resampled.
    drop: columns hidden from the model (see build_preprocessor).
    """
    if resample is None:
        return Pipeline([("prep", build_preprocessor(scale, drop)), ("clf", estimator)])

    if resample in ("undersample", "oversample"):
        sampler = (RandomUnderSampler if resample == "undersample" else RandomOverSampler)(random_state=SEED)
        return ImbPipeline([("prep", build_preprocessor(scale, drop)), ("resample", sampler), ("clf", estimator)])

    if resample == "smote":
        # SMOTE interpolates between rows. Doing that on one-hot columns would create invalid
        # mixes (e.g. two EDUCATION dummies = 1), so: scale numerics, keep raw category CODES,
        # run SMOTENC on those codes, and only then one-hot encode.
        num, cat = _columns(drop)
        if not cat:
            raise ValueError("SMOTENC needs at least one categorical column; use 'oversample' instead.")
        n_num = len(num)
        stage1 = ColumnTransformer(
            [("num", StandardScaler() if scale else "passthrough", num),
             ("cat", "passthrough", cat)],
            verbose_feature_names_out=False,
        )
        stage1.set_output(transform="pandas")
        smote = SMOTENC(categorical_features=list(range(n_num, n_num + len(cat))), random_state=SEED)
        stage2 = ColumnTransformer(
            [("num", "passthrough", num), ("cat", _onehot(cat), cat)],
            verbose_feature_names_out=False,
        )
        stage2.set_output(transform="pandas")
        return ImbPipeline([("prep1", stage1), ("smote", smote), ("prep2", stage2), ("clf", estimator)])

    raise ValueError("resample must be None, 'undersample', 'oversample' or 'smote'")


def make_cv() -> StratifiedKFold:
    """The shared CV splitter. Everyone uses this so fold results are comparable."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


# ------------------------------------------------------------------ helpers for the Explainability Lead
def original_feature(name: str) -> str:
    """Map a one-hot column ('EDUCATION_2') back to its original feature ('EDUCATION')."""
    for col in CATEGORICAL:
        if name.startswith(col + "_"):
            return col
    return name


def aggregate_to_original(values: pd.Series, how: str = "sum") -> pd.Series:
    """Collapse per-column importances (index = transformed feature names) to original features.

    Use this before comparing SHAP, permutation importance and logistic-regression coefficients,
    so every method ranks the same 23 features. Pick `how` carefully, because a feature with
    several one-hot columns (EDUCATION has 4) is inflated by a plain sum of absolute values:
      * SHAP: aggregate the signed per-row SHAP values FIRST (how="sum", they are additive),
        then take the mean absolute value per original feature.
      * Permutation importance: permute the original column (before encoding) if you can;
        otherwise how="max" over its one-hot columns is the safer summary.
      * Logistic-regression coefficients: use how="max" on absolute values (or a Wald-style
        grouped test); how="sum" would overstate EDUCATION and MARRIAGE.
    """
    grouped = values.groupby(values.index.map(original_feature))
    return getattr(grouped, how)()
