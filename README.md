# AI 615 project: data preparation (Phase 1)

Dataset: **Default of Credit Card Clients (Taiwan)**, UCI Machine Learning Repository, id 350.
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
30,000 clients, 23 features, target = default next month.

## Run order (from this `Code/` folder)

```
pip install -r requirements.txt
python src/download_data.py      # downloads + extracts into data/raw/uci_350/
python src/data_prep.py          # cleans, makes ONE stratified split -> data/processed/   (Data Lead runs this once)
python src/leakage_checks.py     # 20 automated checks, must all pass
python src/eda.py                # figures/ and outputs/ (training set only)
```

`data_prep.py` refuses to overwrite an existing split unless you pass `--overwrite`.
**Commit `data/processed/` to Git** so all three of us use byte-identical train/test files.

## Phase 2: modelling (training set only)

```
python src/train.py                      # 6 models + majority baseline, 5-fold CV, ~20 min on 2 cores
python src/plot_cv.py                    # figures/cv_model_comparison_full.png
python src/train.py --variant unaware    # fairness extension: SEX and AGE hidden from the model
python src/train.py --variant full_nodoc # sensitivity: rows with undocumented codes dropped

python src/evaluate.py --dry-run         # rehearsal on 20% of TRAIN rows; never opens test.csv
python src/evaluate.py --confirm         # THE single test evaluation of every variant (writes a lock file)
python src/plot_eval.py                  # test figures from the saved results
```

`evaluate.py --confirm` refuses to run until every variant in `models.VARIANTS` is trained, and refuses
to run again if any bundle changed after the first run (that would reuse the test set for model choice).
It writes per-model test metrics with 95% bootstrap CIs, paired differences (model vs model, unaware vs
full, nodoc vs full) and per-client test predictions to `outputs/evaluation/` for the fairness and
explainability steps.

`src/models.py` holds every estimator and grid. `train.py` does, per model: GridSearchCV (ROC AUC) on
train folds, out-of-fold probabilities, an F1-maximizing decision threshold averaged over the 5
validation folds, then a refit on all training rows. Bundles go to `models/<variant>/<model>.joblib`,
tables to `outputs/modeling/<variant>/`. **Commit both** (~16 MB): the Modelling Lead trains once and
everyone else explains and evaluates the same frozen models, exactly as with the shared split.
Load a bundle with `models.load_bundle()` and predict with `models.predict_label()` (uses the frozen
threshold, not 0.5). The test set is only used by the final evaluation script, once, after every
variant above is trained.

Imbalance handling (as in the proposal: weights, training only): `class_weight="balanced"` for
LogReg, Decision Tree and SVM; `"balanced_subsample"` for Random Forest; balanced `sample_weight`
for the MLP; `priors=[0.5, 0.5]` for LDA (it has no weights). SMOTE is kept for a sensitivity check.
The Decision Tree is capped at depth 5 so its rules stay readable. The SVM is tuned on 8,000 training
rows (cost), then refit on all of them inside `CalibratedClassifierCV(method="sigmoid", ensemble=False)`
(the replacement for the deprecated `SVC(probability=True)`). Its probabilities are therefore
calibrated, while the class-weighted models' are pushed up, so its threshold (0.27) is lower than theirs
(about 0.55). Compare models by AUC, PR-AUC and rankings of explanations, not raw probability levels.

scikit-learn is pinned to 1.9.1 in `requirements.txt`: the committed bundles are pickles.

## Phase 3: explainability (frozen models, nothing is retrained)

```
python src/explain_intrinsic.py                                           # LR/LDA coefficients + tree rules (~1 min)
python src/explain_pdp.py                                                 # PDP + ICE, six models (~20 s)
python src/explain_posthoc.py --models logreg tree lda rf mlp --reference # SHAP, permutation importance, LIME (~5 min)
python src/explain_posthoc.py --models svm                                # same for the SVM (~25 min, run in parallel)
python src/explain_posthoc.py --summarize                                 # tables + figures

# part B: critical evaluation (agreement, stability, faithfulness, domain sanity)
python src/explain_evaluate.py --models logreg tree lda rf mlp             # re-runs (~4 min)
python src/explain_evaluate.py --models svm                                # (~12 min, run in parallel)
python src/explain_evaluate.py --large-background logreg tree lda rf mlp   # 200-row SHAP reference (~3 min)
python src/explain_evaluate.py --summarize                                 # scorecard + figures xai_eval_*.png
```

`src/explain_common.py` fixes everything the methods share: the frozen `models/full` bundles, a
50-row TRAIN background, 200 stratified TEST rows explained globally (100 of them with LIME), and six
local cases chosen by a fixed consensus rule (TP, TN, FN, FP, interpretable-vs-black-box disagreement,
borderline). All post-hoc methods explain P(default) of the full pipeline in the original 23-feature
space, so they are comparable across models. The SVM is explained through an exact vectorized copy of
the same calibrated model (checked to 1e-10; libsvm alone is too slow for SHAP). Compare models by
rankings or shares of attribution, not raw values: their probability scales differ.
Tables go to `outputs/explain/` (commit them), figures to `figures/xai_*.png`. Part B's one-page summary is
`outputs/explain/evaluation/scorecard.md`; every flag in `domain_sanity.csv` states the rule and the numbers behind it.

## Phase 4: fairness (Fairlearn), fairness through unawareness, proxies

```
python src/fairness.py                  # ~6 min: audit, bootstrap gaps, proxy models, figures fair_*.png
python src/fairness.py --figures-only   # re-plot from outputs/fairness/
```

Reads the frozen test predictions (`outputs/evaluation/predictions_{full,unaware}.csv`); nothing is tuned on
the test set, and the proxy models are cross-validated on TRAIN only. Groups come from `audit_groups()`.
A group is compared only if it has >= 100 test clients, >= 30 defaults and >= 30 non-defaults (fixed before
the audit), against the largest group of its attribute, with 1,000 paired bootstrap resamples.
`outputs/fairness/fairlearn_summary.csv` puts each model's demographic-parity ratio next to the ratio of the
actual default rates, because a perfect model would reproduce the base-rate gap.

## How everyone loads the data (notebooks)

```python
import sys; sys.path.append("src")
from config import SEED
from data_prep import load_split, audit_groups
from preprocessing import build_pipeline, make_cv

X_train, X_test, y_train, y_test = load_split()      # never call train_test_split yourself
cv = make_cv()                                       # shared 5-fold stratified CV, fixed seed

# models that need scaled inputs: LogisticRegression, LDA, SVM, MLP
pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000), scale=True)
# scale-invariant models: DecisionTree, RandomForest (tree rules stay in original units)
tree = build_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), scale=False)

GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc").fit(X_train, y_train)   # tune on TRAIN only
# test set: only .predict / .predict_proba / permutation importance / SHAP / LIME, after the model is final
```

Imbalance (22% defaults): use `class_weight="balanced"` where supported. For LDA and the MLP use
`build_pipeline(..., resample="smote")` (or `"undersample"`); resampling happens only inside training folds.

## Cleaning decisions (all fixed rules, applied before the split, nothing learned from data)

| Issue | Rows | Decision |
|---|---|---|
| Missing values | 0 | none to handle |
| Hidden zeros (limit or age = 0) | 0 | none found (min limit 10,000, min age 21). Zero bills/payments are valid |
| Undocumented EDUCATION 0, 5, 6 and MARRIAGE 0 | 399 | merged into the documented "other" level (EDUCATION 4, MARRIAGE 3). Rows are flagged in `had_undocumented_code` for a sensitivity check |
| Exact duplicate rows (all features + target, different IDs) | 35 | dropped (keep first), so copies cannot sit on both sides of the split |
| Negative bill amounts | 1,930 rows | kept: credit balances, not errors |
| Outliers / skew (PAY_AMT1 skew 15.6) | - | kept, not clipped; real values, and trees/rank-based checks are robust to them |
| PAY_0 ... PAY_6 values -2 and 0 (undocumented) | many | kept as ordinal numbers, not one-hot |

Result: 29,965 clean rows, split 23,972 train / 5,993 test (80/20, stratified, seed 42, default rate 22.13% in both).

Sensitivity check for the report: `load_split(exclude_undocumented=True)` drops the 399 flagged rows from both
sets (same split, fewer rows). Rerun the best model on it and report whether the metrics move.

## Files

| File | Purpose |
|---|---|
| `src/config.py` | seed, paths, column groups, fairness group labels (change values here only) |
| `src/download_data.py` | reproducible download + SHA-256 |
| `src/data_prep.py` | cleaning, split, manifest, `load_split()`, `audit_groups()` |
| `src/preprocessing.py` | `build_pipeline()`, `make_cv()`, helpers to map one-hot columns back to original features |
| `src/leakage_checks.py` | automated leakage / consistency checks |
| `src/eda.py` | EDA figures and tables, training set only |
| `data/processed/split_manifest.json` | seed, row counts, ID hashes, cleaning log (numbers for the report) |

## Notes for teammates

- **Explainability Lead:** `preprocessing.aggregate_to_original(series)` sums one-hot columns back to the original
  feature, so SHAP, permutation importance and logistic-regression coefficients can be ranked on the same 23 features.
  Pipeline outputs are DataFrames with readable column names (`SEX_2`, `EDUCATION_1`, ...).
- **Fairness extension:** `audit_groups(X_test)` returns SEX, AGE_GROUP (<30, 30-44, 45+), EDUCATION and MARRIAGE labels
  aligned to the test index. Use them to report groups only, never as model inputs.
- The dataset has no PAY_1 column: repayment columns are `PAY_0` (September, most recent), `PAY_2` ... `PAY_6` (April).
