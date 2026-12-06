"""Optional helper — export a classifier artifact for the API.

This script is NOT part of the training pipeline and is never invoked by the
backend. The backend only *loads* an existing artifact from BANK_MODEL_PATH.

Use it only when you need a saved classifier to demo the API and the tuned
artifact is not ready yet. It reuses the exact preprocessing pipeline and the
already-processed train/test matrices, with the same estimator settings as
src/modeling.py (initial, untuned configurations).

    python scripts/export_model.py --model logistic_regression
    python scripts/export_model.py --model svm --with-probability

The output defaults to ../models/best_model.joblib and is never overwritten
unless --force is passed.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

BUILDERS = {
    "logistic_regression": (
        "Logistic Regression",
        lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    ),
    "decision_tree": (
        "Decision Tree",
        lambda: DecisionTreeClassifier(class_weight="balanced", random_state=42),
    ),
    "random_forest": (
        "Random Forest",
        lambda: RandomForestClassifier(
            class_weight="balanced", n_estimators=100, random_state=42, n_jobs=-1
        ),
    ),
    "gradient_boosting": (
        "Gradient Boosting",
        lambda: GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
    ),
    "knn": (
        "KNN",
        lambda: KNeighborsClassifier(n_neighbors=5, weights="distance"),
    ),
    "svm": (
        "SVM",
        lambda probability: SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=probability,
            random_state=42,
        ),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(BUILDERS), default="svm")
    parser.add_argument(
        "--output",
        type=Path,
        default=MODELS_DIR / "best_model.joblib",
        help="Where to save the classifier (joblib).",
    )
    parser.add_argument(
        "--with-probability",
        action="store_true",
        help="Only for SVM: enable Platt scaling (probability=True). Slower to fit.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite the output file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing artifact: {output}", file=sys.stderr)
        return 1

    x_train = joblib.load(PROCESSED_DIR / "X_train_processed.joblib")
    x_test = joblib.load(PROCESSED_DIR / "X_test_processed.joblib")
    y_train = joblib.load(PROCESSED_DIR / "y_train_processed.joblib")
    y_test = joblib.load(PROCESSED_DIR / "y_test_processed.joblib")

    name, build = BUILDERS[args.model]
    if args.model == "svm":
        model = build(args.with_probability)
    else:
        model = build()

    fit_kwargs = {}
    if args.model == "gradient_boosting":
        if sparse.issparse(x_train):
            x_train = x_train.toarray()
            x_test = x_test.toarray()
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y=y_train)

    print(f"Fitting {name} on {x_train.shape[0]:,} rows ...")
    model.fit(x_train, y_train, **fit_kwargs)

    predictions = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }
    matrix = confusion_matrix(y_test, predictions)
    print("Test metrics:", json.dumps({k: round(v, 4) for k, v in metrics.items()}))
    print("Confusion matrix [[tn, fp], [fn, tp]]:", np.asarray(matrix).tolist())

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    metadata = {
        "name": name,
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "configuration": args.model,
        "probability": bool(getattr(model, "probability", False)) or args.model != "svm",
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "note": "Initial (untuned) configuration — for local demo purposes.",
    }
    metadata_path = output.with_name(f"{output.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved model     -> {output}")
    print(f"Saved metadata  -> {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
