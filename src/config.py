from pathlib import Path

# Project information
PROJECT_NAME = "FraudShield AI"
RANDOM_STATE = 42
MIN_DATASET_SIZE = 5000
TARGET_COLUMN = "Is_Fraud"

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"