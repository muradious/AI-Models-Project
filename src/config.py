"""Shared constants for the AI 615 credit-default project.

Every script imports from here, so the whole group uses the same paths, random seed,
column definitions and sensitive-attribute groupings. Change a value here, not in a notebook.
"""
from pathlib import Path

# ---------------------------------------------------------------- reproducibility
SEED = 42          # used for the split, CV folds, samplers and models
TEST_SIZE = 0.20   # stratified 80/20 split
N_SPLITS = 5       # stratified CV folds on the TRAINING set

# ---------------------------------------------------------------- paths
CODE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CODE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
UCI_DIR = RAW_DIR / "uci_350"
RAW_XLS = UCI_DIR / "default of credit card clients.xls"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
MANIFEST_JSON = PROCESSED_DIR / "split_manifest.json"
FIGURES_DIR = CODE_DIR / "figures"
OUTPUTS_DIR = CODE_DIR / "outputs"
MODELS_DIR = CODE_DIR / "models"                 # fitted model bundles (train.py), one folder per variant
MODELING_DIR = OUTPUTS_DIR / "modeling"          # CV tables and out-of-fold predictions (train.py)

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

# ---------------------------------------------------------------- columns
ID_COL = "ID"
RAW_TARGET = "default payment next month"
TARGET = "default"                    # 1 = client defaults next month
FLAG_COL = "had_undocumented_code"    # saved with the data, never a model feature

# PAY_0 is the most recent month (September 2005) and PAY_6 the oldest (April 2005).
# The dataset has no PAY_1 column: it goes PAY_0, PAY_2, ... PAY_6. We keep the original names.
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
# PAY_* are kept as ORDINAL numbers (higher = later payment), not one-hot encoded.
NUMERIC = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS
FEATURES = ["LIMIT_BAL"] + CATEGORICAL + ["AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS  # raw column order

# Fixed category levels after cleaning (so the encoder never depends on what the data contains).
CATEGORY_LEVELS = {"SEX": [1, 2], "EDUCATION": [1, 2, 3, 4], "MARRIAGE": [1, 2, 3]}

# ---------------------------------------------------------------- undocumented codes
# Documented: EDUCATION 1-4, MARRIAGE 1-3. We merge the undocumented codes into "other".
EDUCATION_UNDOCUMENTED = [0, 5, 6]   # -> 4 (other)
MARRIAGE_UNDOCUMENTED = [0]          # -> 3 (other)
EDUCATION_OTHER = 4
MARRIAGE_OTHER = 3

# ---------------------------------------------------------------- fairness audit groups
SENSITIVE = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]
AGE_BINS = [0, 29, 44, 200]                 # (0,29], (29,44], (44,200]
AGE_LABELS = ["<30", "30-44", "45+"]
SEX_LABELS = {1: "male", 2: "female"}
EDUCATION_LABELS = {1: "graduate school", 2: "university", 3: "high school", 4: "other"}
MARRIAGE_LABELS = {1: "married", 2: "single", 3: "other"}
