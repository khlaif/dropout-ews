"""Shared settings for the whole project. Every script imports from here."""
from pathlib import Path

SEED = 42                     # one fixed seed everywhere -> reproducible results
TEST_SIZE = 0.20              # 20% held-out test set, created once and never touched

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

RAW_CSV = RAW_DIR / "students_dropout_raw.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

UCI_ID = 697                  # Predict Students' Dropout and Academic Success
TARGET = "Target"             # original 3-class column
BINARY_TARGET = "dropout"     # 1 = Dropout, 0 = Graduate/Enrolled

# ---------------------------------------------------------------------------
# Feature groups (decided in EDA). Integers below are CODES, not quantities.
# ---------------------------------------------------------------------------
CATEGORICAL = [               # nominal codes -> one-hot encoding later
    "Marital Status", "Application mode", "Course", "Previous qualification",
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
BINARY = [                    # already 0/1
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
NUMERIC = [                   # real quantities (or a meaningful order)
    "Application order", "Previous qualification (grade)", "Admission grade",
    "Age at enrollment", "Unemployment rate", "Inflation rate", "GDP",
]
_SEM = ["credited", "enrolled", "evaluations", "approved", "grade",
        "without evaluations"]
SEM1 = [f"Curricular units 1st sem ({s})" for s in _SEM]
SEM2 = [f"Curricular units 2nd sem ({s})" for s in _SEM]

# Dropped after EDA: "Nacionality" (97.6% one value; same info as "International")
DROPPED = ["Nacionality"]

# Ambiguous timing (may be recorded after enrollment) -> tested in an ablation
SUSPECT = ["Tuition fees up to date", "Debtor"]

# Decision is made AT ENROLLMENT -> semester results are not known yet (leakage)
ENROLLMENT_FEATURES = CATEGORICAL + BINARY + NUMERIC        # 23 features
AFTER_SEM1_FEATURES = ENROLLMENT_FEATURES + SEM1            # extra experiment