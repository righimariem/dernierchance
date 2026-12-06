"""Central configuration for the BankPredict API.

Every path can be overridden through environment variables (see .env.example),
so the final tuned model can be plugged in without touching the code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent  # bank_marketing_ml/

# Load backend/.env when present (never required, never committed).
load_dotenv(BACKEND_DIR / ".env")


def _resolve(env_name: str, default: Path) -> Path:
    raw = os.getenv(env_name)
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (BACKEND_DIR / candidate)
    return candidate.resolve()


# ---------------------------------------------------------------- data -----

DATASET_PATH = _resolve(
    "BANK_DATASET_PATH",
    PROJECT_ROOT / "data" / "bank_marketing_clean.csv",
)
RAW_DATASET_PATH = _resolve(
    "BANK_RAW_DATASET_PATH",
    PROJECT_ROOT / "data" / "bank-additional-full.csv",
)
DATASET_SEPARATOR = os.getenv("BANK_DATASET_SEPARATOR", ";")

Y_TRAIN_PATH = _resolve(
    "BANK_Y_TRAIN_PATH", PROJECT_ROOT / "data" / "processed" / "y_train.csv"
)
Y_TEST_PATH = _resolve(
    "BANK_Y_TEST_PATH", PROJECT_ROOT / "data" / "processed" / "y_test.csv"
)

# --------------------------------------------------------------- models ----

PREPROCESSOR_PATH = _resolve(
    "BANK_PREPROCESSOR_PATH",
    PROJECT_ROOT / "models" / "preprocessor.joblib",
)
# The tuned classifier is not produced by this backend: drop the file here.
MODEL_PATH = _resolve(
    "BANK_MODEL_PATH",
    PROJECT_ROOT / "models" / "best_model.joblib",
)
# Optional sidecar written next to the model: {"name": "...", "version": "..."}
MODEL_METADATA_PATH = _resolve(
    "BANK_MODEL_METADATA_PATH",
    PROJECT_ROOT / "models" / "best_model_metadata.json",
)
MODEL_NAME_OVERRIDE = os.getenv("BANK_MODEL_NAME") or None

MODEL_COMPARISON_PATH = _resolve(
    "BANK_MODEL_COMPARISON_PATH",
    PROJECT_ROOT / "reports" / "model_comparison.csv",
)
EVALUATION_PATH = _resolve(
    "BANK_EVALUATION_PATH",
    BACKEND_DIR / "evaluation" / "model_evaluation.json",
)

# ------------------------------------------------------------- storage -----

DB_PATH = _resolve("BANK_DB_PATH", BACKEND_DIR / "storage" / "predictions.db")

# ---------------------------------------------------------------- api ------

API_PREFIX = "/api"

_default_origins = "http://localhost:5173,http://127.0.0.1:5173"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("BANK_CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

ANALYTICS_CACHE_TTL_SECONDS = int(os.getenv("BANK_ANALYTICS_CACHE_TTL", "300"))

# ------------------------------------------------------------ features -----

# Exact column order produced by src/prepare_data.py and consumed by
# src/preprocessing.py. `duration` and `campaign` are intentionally absent
# (leakage / not known before the call).
FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "previously_contacted",
]

FORBIDDEN_FEATURES = ("duration", "campaign")

TARGET_COLUMN = "y"
