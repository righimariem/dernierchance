"""Shared steps for every model script in modeling/.

Every script in this folder needs the same steps:

* find the project folders (paths)
* load the processed matrices and labels (load_processed)
* compute classification metrics (classification_metrics, metrics_of, metrics_at)
* print the detailed report of one model (evaluate_model)
* save the comparison CSV (save_comparison)
* read and write the JSON reports (read_json, write_json)
* refuse to overwrite an existing artifact (refuse_existing)

Each step is defined once here and imported by the scripts.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# --------------------------------------------------------------------------- #
# Project paths (relative to this file, so the scripts work from any folder)
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]        # bank_marketing_ml/
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"                     # X_train_processed.joblib ...
MODELS_DIR = PROJECT_ROOT / "models"                       # saved models
REPORTS_DIR = PROJECT_ROOT / "reports"                     # model_comparison.csv, figures/
FIGURES_DIR = REPORTS_DIR / "figures"
EVALUATION_PATH = PROJECT_ROOT / "backend" / "evaluation" / "model_evaluation.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

SEED = 42                                                  # same random seed everywhere


# --------------------------------------------------------------------------- #
# Logging and time
# --------------------------------------------------------------------------- #

def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def version_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_processed():
    """Load the processed matrices and labels produced by src/preprocessing.py.

    Returns (X_train, y_train, X_test, y_test).
    """
    x_train = joblib.load(PROCESSED_DIR / "X_train_processed.joblib")
    y_train = np.asarray(joblib.load(PROCESSED_DIR / "y_train_processed.joblib")).ravel()
    x_test = joblib.load(PROCESSED_DIR / "X_test_processed.joblib")
    y_test = np.asarray(joblib.load(PROCESSED_DIR / "y_test_processed.joblib")).ravel()
    return x_train, y_train, x_test, y_test


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def classification_metrics(y_true, predictions):
    """Accuracy, precision, recall, F1 and the 4 confusion-matrix cells."""
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "tn": int(matrix[0][0]),
        "fp": int(matrix[0][1]),
        "fn": int(matrix[1][0]),
        "tp": int(matrix[1][1]),
    }


def metrics_of(estimator, x, y):
    """Metrics of an estimator at its default predict() cut-off."""
    return classification_metrics(y, estimator.predict(x))


def metrics_at(y_true, scores, threshold):
    """Metrics when a customer is flagged YES as soon as score >= threshold."""
    predictions = (np.asarray(scores) >= threshold).astype(int)
    return classification_metrics(y_true, predictions)


def compute_metrics(y_true, y_pred):
    """Same metrics with the column names used in model_comparison.csv."""
    metrics = classification_metrics(y_true, y_pred)
    return {
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1-score": metrics["f1"],
    }


def rounded(entry, keys=("accuracy", "precision", "recall", "f1")):
    return {key: round(entry[key], 6) for key in keys}


def evaluate_model(name, y_true, y_pred):
    """Print the full report of one model (scores, confusion matrix, report)."""
    print("\n======================================")
    print("Evaluation du modele :", name)
    print("======================================")

    metrics = compute_metrics(y_true, y_pred)
    print("Accuracy :", round(metrics["Accuracy"], 4))
    print("Precision:", round(metrics["Precision"], 4))
    print("Recall   :", round(metrics["Recall"], 4))
    print("F1-score :", round(metrics["F1-score"], 4))

    print("\nMatrice de confusion :")
    print(confusion_matrix(y_true, y_pred))

    print("\nRapport de classification :")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["No", "Yes"],
        zero_division=0,  # avoids a warning when a class is never predicted
    ))


# --------------------------------------------------------------------------- #
# Reports and artifacts
# --------------------------------------------------------------------------- #

def save_comparison(results_df):
    """Save the model comparison table in reports/model_comparison.csv."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    results_df.to_csv(COMPARISON_PATH, index=False)
    return COMPARISON_PATH


def read_json(path, default=None):
    path = Path(path)
    fallback = {} if default is None else default
    if not path.is_file():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def refuse_existing(path):
    """Return True when the artifact exists, so the script does not overwrite it."""
    if Path(path).exists():
        print(f"Refusing to overwrite existing artifact: {path}", file=sys.stderr)
        return True
    return False
