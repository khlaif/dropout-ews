from pathlib import Path

SEED = 42
TEST_SIZE = 0.20

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

RAW_CSV = RAW_DIR / "students_dropout_raw.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

UCI_ID = 697
TARGET = "Target"
BINARY_TARGET = "dropout"

CATEGORICAL = [
    "Marital Status", "Application mode", "Course", "Previous qualification",
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
BINARY = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
NUMERIC = [
    "Application order", "Previous qualification (grade)", "Admission grade",
    "Age at enrollment", "Unemployment rate", "Inflation rate", "GDP",
]
_SEM = ["credited", "enrolled", "evaluations", "approved", "grade",
        "without evaluations"]
SEM1 = [f"Curricular units 1st sem ({s})" for s in _SEM]
SEM2 = [f"Curricular units 2nd sem ({s})" for s in _SEM]

DROPPED = ["Nacionality"]

SUSPECT = ["Tuition fees up to date", "Debtor"]

ENROLLMENT_FEATURES = CATEGORICAL + BINARY + NUMERIC
AFTER_SEM1_FEATURES = ENROLLMENT_FEATURES + SEM1
