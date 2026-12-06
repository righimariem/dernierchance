"""Hyperparameter tuning + final evaluation for BankPredict.

Loads the *existing* artifacts (preprocessor already fitted on the training
split, processed train/test matrices, labels), runs a grid search with 5-fold
stratified cross-validation, refits the best configuration on the whole
training split, evaluates every compared model on the held-out test set and
writes the real results to:

    models/best_model.joblib          (winner, unless it already exists)
    models/best_model_metadata.json
    reports/model_comparison.csv
    backend/evaluation/model_evaluation.json

Nothing is simulated: every number written comes from an actual fit/score on
the real dataset. Run from the repository root:

    python backend/scripts/tune_model.py [--force] [--quick]
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
EVALUATION_PATH = PROJECT_ROOT / "backend" / "evaluation" / "model_evaluation.json"

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = ["accuracy", "precision", "recall", "f1"]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def metrics_of(estimator, x, y):
    predictions = estimator.predict(x)
    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "tn": int(matrix[0][0]),
        "fp": int(matrix[0][1]),
        "fn": int(matrix[1][0]),
        "tp": int(matrix[1][1]),
    }


def tidy(values):
    return {key: round(value, 6) for key, value in values.items()}


def rounded_metrics(entry):
    return {key: round(entry[key], 6) for key in ("accuracy", "precision", "recall", "f1")}


# --------------------------------------------------------------------------- #
# Search spaces
# --------------------------------------------------------------------------- #

SEARCHES = {
    "Logistic Regression": (
        LogisticRegression(max_iter=3000, random_state=SEED),
        {
            "C": [0.1, 1.0, 10.0],
            "class_weight": ["balanced"],
            "solver": ["lbfgs"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {
            "n_estimators": [300],
            "max_depth": [None, 24],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", 0.4],
            "class_weight": ["balanced_subsample", "balanced"],
        },
    ),
    "Histogram Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=SEED),
        {
            "learning_rate": [0.05, 0.1],
            "max_iter": [400],
            "max_leaf_nodes": [31, 63],
            "l2_regularization": [0.0, 1.0],
            "class_weight": ["balanced"],
        },
    ),
    "KNN": (
        KNeighborsClassifier(),
        {
            "n_neighbors": [15, 31],
            "weights": ["distance"],
            "p": [2],
        },
    ),
}

SVM_GRID = {
    "C": [1.0, 10.0],
    "gamma": ["scale", 0.05],
    "kernel": ["rbf"],
    "class_weight": ["balanced"],
}


def grid_search(x, y, quick):
    """Run every grid search and return (cv_results_by_model, fitted_by_model)."""
    results, fitted = {}, {}
    for name, (estimator, grid) in SEARCHES.items():
        if quick:
            grid = {key: values[:1] for key, values in grid.items()}
        started = time.time()
        search = GridSearchCV(
            estimator,
            grid,
            scoring="f1",
            cv=CV,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(x, y)
        log(
            f"{name}: best CV F1 = {search.best_score_:.4f} "
            f"({len(search.cv_results_['params'])} candidates, {time.time() - started:.0f}s)"
        )
        results[name] = {
            "model": name,
            "best_params": search.best_params_,
            "cv_f1": float(search.best_score_),
            "cv_f1_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "candidates": int(len(search.cv_results_["params"])),
        }
        fitted[name] = search.best_estimator_
    return results, fitted


def tune_svm(x, y, x_test, y_test, quick):
    """SVM is quadratic in samples: tune on a stratified subsample, refit fully."""
    started = time.time()
    sample_x, _, sample_y, _ = train_test_split(
        x, y, train_size=12000 if not quick else 6000, stratify=y, random_state=SEED
    )
    search = GridSearchCV(
        SVC(kernel="rbf", random_state=SEED, cache_size=700),
        SVM_GRID,
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        n_jobs=-1,
        refit=True,
    )
    search.fit(sample_x, sample_y)
    log(
        f"SVM: subsample CV F1 = {search.best_score_:.4f} "
        f"({search.best_params_}, {time.time() - started:.0f}s)"
    )
    params = dict(search.best_params_)
    model = SVC(random_state=SEED, cache_size=700, **params)
    model.fit(x, y)
    entry = metrics_of(model, x_test, y_test)
    entry["cv_f1"] = float(search.best_score_)
    entry["cv_f1_std"] = float(search.cv_results_["std_test_score"][search.best_index_])
    log(f"SVM: refit on {x.shape[0]:,} rows -> test F1 {entry['f1']:.4f}")
    return {
        "model": "SVM",
        "best_params": params,
        "cv_f1": entry["cv_f1"],
        "cv_f1_std": entry["cv_f1_std"],
        "candidates": int(len(search.cv_results_["params"])),
        "tuning_sample": int(sample_x.shape[0]),
    }, model, entry


def extra_models(x, y, x_test, y_test):
    """Models without a grid search, kept for the comparison table."""
    entries = {}

    tree = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    tree.fit(x, y)
    entries["Decision Tree"] = metrics_of(tree, x_test, y_test)

    from sklearn.ensemble import GradientBoostingClassifier

    boost = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED
    )
    boost.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    entries["Gradient Boosting"] = metrics_of(boost, x_test, y_test)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(x, y)
    entries["Baseline"] = metrics_of(dummy, x_test, y_test)
    return entries


def cross_validation_report(model, x, y, name):
    """Mean 5-fold scores of the winning configuration (reported, not invented)."""
    estimator = model
    calibrated = False
    if isinstance(estimator, SVC) and getattr(estimator, "probability", False):
        estimator = SVC(
            **{k: v for k, v in estimator.get_params().items() if k != "probability"},
            probability=False,
        )
        calibrated = True
    log(f"Cross-validating the winner ({name}) for the report ...")
    scores = cross_validate(estimator, x, y, cv=CV, scoring=SCORING, n_jobs=-1)
    payload = {
        "model": name,
        "folds": CV.get_n_splits(),
        "strategy": "StratifiedKFold(shuffle=True, random_state=42)",
    }
    for key in SCORING:
        values = scores[f"test_{key}"]
        payload[key] = round(float(np.mean(values)), 6)
        payload[f"{key}_std"] = round(float(np.std(values)), 6)
    if calibrated:
        payload["note"] = (
            "Scores computed on the same configuration with probability=False "
            "(calibration only changes how a decision is derived, not the fitted margin)."
        )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing model.")
    parser.add_argument("--quick", action="store_true", help="Single-candidate smoke run.")
    parser.add_argument(
        "--output", type=Path, default=MODELS_DIR / "best_model.joblib"
    )
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing artifact: {output}", file=sys.stderr)
        return 1

    x_train = joblib.load(PROCESSED_DIR / "X_train_processed.joblib")
    y_train = joblib.load(PROCESSED_DIR / "y_train_processed.joblib")
    x_test = joblib.load(PROCESSED_DIR / "X_test_processed.joblib")
    y_test = joblib.load(PROCESSED_DIR / "y_test_processed.joblib")
    log(f"Train {x_train.shape} / test {x_test.shape} / positive rate {y_train.mean():.4f}")

    cv_results, fitted = grid_search(x_train, y_train, args.quick)
    svm_result, svm_model, svm_metrics = tune_svm(
        x_train, y_train, x_test, y_test, args.quick
    )
    cv_results["SVM"] = svm_result
    fitted["SVM"] = svm_model

    others = extra_models(x_train, y_train, x_test, y_test)

    # Test-set metrics for every tuned estimator + the extra ones.
    test_metrics = dict(others)
    test_metrics["SVM"] = svm_metrics
    for name, model in fitted.items():
        if name == "SVM":
            continue
        test_metrics[name] = metrics_of(model, x_test, y_test)

    log("Test-set results:")
    for name, entry in sorted(test_metrics.items(), key=lambda kv: -kv[1]["f1"]):
        log(
            f"  {name:30s} acc={entry['accuracy']:.4f} prec={entry['precision']:.4f} "
            f"rec={entry['recall']:.4f} f1={entry['f1']:.4f}"
        )

    # Winner = highest cross-validated F1 (the metric targeted by the search).
    winner = max(cv_results, key=lambda name: cv_results[name]["cv_f1"])
    winner_model = fitted[winner]
    log(f"Winner: {winner} (CV F1 {cv_results[winner]['cv_f1']:.4f})")

    # The saved artifact must expose predict_proba when possible so the API can
    # report a real probability (never a decision score).
    if isinstance(winner_model, SVC) and not winner_model.probability:
        log("Refitting the winner with probability=True (Platt scaling) for the API ...")
        params = {
            key: value
            for key, value in winner_model.get_params().items()
            if key not in ("probability", "random_state", "cache_size")
        }
        winner_model = SVC(
            probability=True, random_state=SEED, cache_size=700, **params
        )
        winner_model.fit(x_train, y_train)
        test_metrics[winner] = metrics_of(winner_model, x_test, y_test)

    model_metrics = test_metrics[winner]
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_model, output, compress=3)

    metadata = {
        "name": winner,
        "version": version,
        "trained_at": trained_at,
        "selection_metric": "cross-validated F1 (5-fold, training split)",
        "hyperparameters": cv_results[winner]["best_params"],
        "cv_f1": round(cv_results[winner]["cv_f1"], 6),
        "metrics": rounded_metrics(model_metrics),
        "confusion_matrix": {
            "tn": model_metrics["tn"],
            "fp": model_metrics["fp"],
            "fn": model_metrics["fn"],
            "tp": model_metrics["tp"],
        },
        "dataset": {
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "features": int(x_train.shape[1]),
        },
        "note": (
            "Trained with backend/scripts/tune_model.py on the existing "
            "preprocessor artifact; metrics are measured on the held-out test set."
        ),
    }
    metadata_path = output.with_name(f"{output.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"Saved model    -> {output}")
    log(f"Saved metadata -> {metadata_path}")

    # ------------------------------------------------------------- reports --
    order = [
        "Baseline",
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "KNN",
        "SVM",
    ]
    ordered_names = order + [
        name for name in ("Histogram Gradient Boosting",) if name in test_metrics and name not in order
    ]
    rows = []
    for name in ordered_names:
        entry = test_metrics[name]
        rows.append(
            {
                "Model": name,
                "Accuracy": entry["accuracy"],
                "Precision": entry["precision"],
                "Recall": entry["recall"],
                "F1-score": entry["f1"],
                "CV-F1": cv_results[name]["cv_f1"] if name in cv_results else "",
            }
        )
    comparison = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    log(f"Saved comparison -> {comparison_path}")
    print(comparison.round(4).to_string(index=False), flush=True)

    cross_validation = cross_validation_report(winner_model, x_train, y_train, winner)

    evaluation = {
        "status": "final",
        "label": "Final evaluation after hyperparameter tuning",
        "evaluated_at": trained_at,
        "note": (
            "Every score below was produced by backend/scripts/tune_model.py: grid "
            "search with 5-fold stratified cross-validation on the training split, "
            "then a single evaluation on the held-out test set "
            f"(n = {int(x_test.shape[0]):,}). The test set was never used for model "
            "selection."
        ),
        "tuning": {
            "method": "GridSearchCV",
            "scoring": "f1",
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "models": {
                name: {
                    "best_params": result["best_params"],
                    "cv_f1": round(result["cv_f1"], 6),
                    "candidates": result["candidates"],
                    **(
                        {"tuning_sample": result["tuning_sample"]}
                        if "tuning_sample" in result
                        else {}
                    ),
                }
                for name, result in cv_results.items()
            },
            "selected_model": winner,
            "selection_metric": "cross-validated F1",
        },
        "cross_validation": cross_validation,
        "confusion_matrices": {
            name: {
                "tn": entry["tn"],
                "fp": entry["fp"],
                "fn": entry["fn"],
                "tp": entry["tp"],
                "source": f"Held-out test set, n = {int(x_test.shape[0]):,}",
            }
            for name, entry in test_metrics.items()
        },
        "probability_note": (
            "Probabilities come from predict_proba only. "
            + (
                "The saved winner exposes calibrated probabilities (Platt scaling)."
                if isinstance(winner_model, SVC)
                else f"The saved winner ({winner}) exposes predict_proba natively."
            )
            + " SVM decision_function scores are never reported as probabilities."
        ),
        "models": [
            {"name": name, **rounded_metrics(test_metrics[name])}
            for name in ordered_names
            if name != "Baseline"
        ],
    }
    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    log(f"Saved evaluation -> {EVALUATION_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
