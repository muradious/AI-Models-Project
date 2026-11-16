# AI 615 project: data preparation (Phase 1)

Dataset: **Default of Credit Card Clients (Taiwan)**, UCI Machine Learning Repository, id 350.
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
30,000 clients, 23 features, target = default next month.

## Run order (from this `Code/` folder)

```
pip install -r requirements.txt
python src/download_data.py      # downloads + extracts into data/raw/uci_350/
python src/data_prep.py          # cleans, makes ONE stratified split -> data/processed/   (Data Lead runs this once)
python src/leakage_checks.py     # 19 automated checks, must all pass
python src/eda.py                # figures/ and outputs/ (training set only)
```

`data_prep.py` refuses to overwrite an existing split unless you pass `--overwrite`.
**Commit `data/processed/` to Git** so all three of us use byte-identical train/test files.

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
