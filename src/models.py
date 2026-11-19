"""Model registry: the six AI 615 models plus a majority-class baseline.

One place defines, for every model: the estimator, whether it needs scaled inputs, how class
imbalance is handled, and the hyperparameter grid that train.py searches on the TRAINING set.
Change a grid here, never inside a notebook, so the whole group trains the same models.

Class imbalance (proposal: class weights, applied in training only)
-------------------------------------------------------------------
* LogisticRegression, DecisionTree, SVM: class_weight="balanced"
* RandomForest: class_weight="balanced_subsample" (re-balanced inside every bootstrap sample)
* MLP: MLPClassifier has no class_weight, but its fit() accepts sample_weight (scikit-learn >= 1.7),
  so train.py passes balanced per-row weights computed from the training labels.
* LDA: has no weights at all. priors=[0.5, 0.5] is the closest equivalent: it moves the decision
  boundary exactly as balancing the class proportions would. SMOTE stays available in
  preprocessing.build_pipeline(resample="smote") as a sensitivity check only.
Weights only change how the model is FITTED; predictions on validation folds and on the test
set are never weighted or resampled.

Interpretability constraint
---------------------------
The Decision Tree is one of our three "interpretable" models, so its depth is capped at 5
(at most 32 leaves). A deeper tree may score slightly better but its rules stop being readable.
"""
from dataclasses import dataclass, field
from typing import Callable

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED


@dataclass(frozen=True)
class ModelSpec:
    name: str                       # short key used in file names
    label: str                      # name used in tables and figures
    family: str                     # "interpretable" | "black-box" | "baseline"
    make: Callable                  # returns a fresh, unfitted estimator
    scale: bool                     # standardize numeric inputs? (trees: no)
    grid: dict = field(default_factory=dict)          # GridSearchCV grid (Pipeline step "clf")
    sample_weight: bool = False     # pass balanced sample_weight to fit()
    tune_on: int | None = None      # tune on a stratified subsample of this many TRAIN rows (cost only)
    wrap: Callable | None = None    # applied to the tuned estimator before OOF + final fit


SPECS: dict[str, ModelSpec] = {
    # ------------------------------------------------------------------ interpretable
    "logreg": ModelSpec(
        "logreg", "Logistic Regression", "interpretable",
        lambda: LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED),
        scale=True,
        grid={"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]},          # L2 strength (smaller C = stronger)
    ),
    "tree": ModelSpec(
        "tree", "Decision Tree", "interpretable",
        lambda: DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        scale=False,                                               # rules stay in NT$ / months
        grid={"clf__max_depth": [2, 3, 4, 5], "clf__min_samples_leaf": [50, 100, 200, 400, 800]},
    ),
    "lda": ModelSpec(
        "lda", "LDA", "interpretable",
        lambda: LinearDiscriminantAnalysis(solver="lsqr", priors=[0.5, 0.5]),
        scale=True,
        grid={"clf__shrinkage": [None, "auto", 0.01, 0.1, 0.3]},   # helps with the collinear BILL_AMT*
    ),
    # ------------------------------------------------------------------ black-box
    "rf": ModelSpec(
        "rf", "Random Forest", "black-box",
        lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                       max_features="sqrt", n_jobs=1, random_state=SEED),
        scale=False,
        grid={"clf__max_depth": [12, 16, 24, None], "clf__min_samples_leaf": [10, 20, 50, 100]},
    ),
    "svm": ModelSpec(
        "svm", "SVM (RBF)", "black-box",
        lambda: SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        scale=True,
        grid={"clf__C": [1, 3, 10, 30, 100], "clf__gamma": [0.003, 0.01, 0.03]},
        # SVC training grows roughly quadratically with rows: tune C/gamma on 8,000 training rows
        # (scored with decision_function, which is enough for AUC), then refit on all of TRAIN.
        tune_on=8000,
        # Platt (sigmoid) calibration so SHAP/LIME/threshold work on probabilities like every other
        # model. SVC(probability=True) is deprecated since scikit-learn 1.9; this is its replacement
        # (one SVC on all rows, sigmoid fitted on internal 5-fold CV of the same training rows).
        wrap=lambda svc: CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False),
    ),
    "mlp": ModelSpec(
        "mlp", "MLP (deep NN)", "black-box",
        lambda: MLPClassifier(early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                              max_iter=500, random_state=SEED),
        scale=True,
        grid={"clf__hidden_layer_sizes": [(64, 32), (128, 64), (64, 32, 16), (128, 64, 32)],
              "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1]},
        sample_weight=True,
    ),
    # ------------------------------------------------------------------ reference only
    "dummy": ModelSpec(
        "dummy", "Majority baseline", "baseline",
        lambda: DummyClassifier(strategy="prior"),
        scale=False,
    ),
}

MAIN_MODELS = ["logreg", "tree", "lda", "rf", "svm", "mlp"]

# Variants pre-registered for the final (single) test evaluation. Each is trained by train.py
# with the same grids and CV, so they differ ONLY in what the model is allowed to see.
VARIANTS = {
    "full": {"drop": (), "exclude_undocumented": False},
    "unaware": {"drop": ("SEX", "AGE"), "exclude_undocumented": False},   # fairness through unawareness
    "full_nodoc": {"drop": (), "exclude_undocumented": True},             # undocumented-code sensitivity
}


# ------------------------------------------------------------------ using a trained model
def load_bundle(path):
    """Load what train.py saved: a dict with 'pipeline', 'threshold', 'best_params', ..."""
    return joblib.load(path)


def predict_proba(bundle, X) -> np.ndarray:
    """P(default) for each row of X (X = the original 23 columns, as returned by load_split)."""
    return bundle["pipeline"].predict_proba(X)[:, 1]


def predict_label(bundle, X) -> np.ndarray:
    """0/1 predictions using the decision threshold chosen on cross-validation (not 0.5)."""
    return (predict_proba(bundle, X) >= bundle["threshold"]).astype(int)
