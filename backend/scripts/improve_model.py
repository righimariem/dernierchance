"""Second optimisation pass for BankPredict (squeeze the F1-score further).

Why a second pass
-----------------
The first pass (``tune_model.py``) searched a small grid with ``predict()`` at the
default 0.5 cut-off. Two things were left on the table:

* the grid was scored with the F1 of a *fixed* 0.5 cut-off, so a configuration
  that ranks customers better but is less well calibrated at 0.5 could lose;
* with ``class_weight="balanced"`` on 11% positives, 0.5 is not the F1-optimal
  operating point.

This script
-----------
1. re-searches a small neighbourhood of the four best families, scoring each
   candidate by the best F1 reachable on its precision/recall curve (i.e. the
   ranking quality, which is what a tunable cut-off rewards);
2. computes **out-of-fold** probabilities for the best configuration of every
   family (5-fold, same split seed as the first pass) and picks the cut-off that
   maximises F1 on those out-of-fold predictions -- never on the test set;
3. refits the winner on the whole training split, evaluates the held-out test
   set once at the shipped cut-off, and rewrites the artifacts.

Nothing is simulated: every number printed or saved comes from a real fit.
The existing preprocessor / processed matrices are reused as-is.

    python backend/scripts/improve_model.py [--force]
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
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
EVALUATION_PATH = PROJECT_ROOT / "backend" / "evaluation" / "model_evaluation.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

SEED = 42
N_SPLITS = 5


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------- #
# Metrics helpers
# --------------------------------------------------------------------------- #


def best_f1_from_curve(y_true, scores):
    """Highest F1 reachable on the precision/recall curve of ``scores``."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.0, 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    index = int(np.nanargmax(f1[:-1]))  # the last point (recall 0) has no threshold
    return float(f1[index]), float(thresholds[index])


def curve_f1_scorer(estimator, x, y):
    """Scorer: best F1 on the validation fold, cut-off fitted on that same fold.

    Used only to *rank* candidates inside the grid search (the cut-off is a free
    parameter of the model we ship), with the same optimism for every candidate.
    """
    scores = estimator.predict_proba(x)[:, 1]
    return best_f1_from_curve(y, scores)[0]


def metrics_at(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)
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


def rounded(entry, keys=("accuracy", "precision", "recall", "f1")):
    return {key: round(entry[key], 6) for key in keys}


def take(x, indices):
    """Row-wise slicing that works for both DataFrames and sparse/dense arrays."""
    if hasattr(x, "iloc"):
        return x.iloc[indices]
    return x[indices]


# --------------------------------------------------------------------------- #
# Search spaces (neighbourhood of the first-pass winners)
# --------------------------------------------------------------------------- #

FAMILIES = {
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=1, n_estimators=400),
        {
            "min_samples_leaf": [3, 6],
            "max_features": ["sqrt"],
            "class_weight": ["balanced_subsample", None],
        },
        [
            {"min_samples_leaf": 3, "max_features": 0.3, "class_weight": "balanced_subsample"},
            {"min_samples_leaf": 6, "max_features": 0.3, "class_weight": "balanced_subsample"},
        ],
    ),
    "Extra Trees": (
        ExtraTreesClassifier(random_state=SEED, n_jobs=1, n_estimators=400),
        {
            "min_samples_leaf": [1, 4],
            "max_features": ["sqrt"],
            "class_weight": ["balanced_subsample", None],
        },
        [],
    ),
    "Histogram Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=SEED, max_iter=500),
        {
            "learning_rate": [0.05, 0.08],
            "max_leaf_nodes": [31, 63],
            "l2_regularization": [1.0],
            "class_weight": ["balanced"],
        },
        [],
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=3000, random_state=SEED),
        {"C": [10.0, 100.0], "class_weight": ["balanced"], "solver": ["lbfgs"]},
        [],
    ),
}

# Not re-searched: kept from the first pass so the comparison table stays complete.
KEPT_MODELS = ["Baseline", "Decision Tree", "Gradient Boosting", "KNN", "SVM"]


def search_family(name, estimator, grid, extra_params, x, y, folds):
    candidates = _candidates(grid)
    candidates.extend({key: [value] for key, value in extra.items()} for extra in extra_params)
    log(f"{name}: {len(candidates)} candidates x {len(folds)} folds ...")
    started = time.time()
    search = GridSearchCV(
        estimator,
        candidates,
        scoring=curve_f1_scorer,
        cv=folds,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    search.fit(x, y)
    log(
        f"{name}: best curve F1 = {search.best_score_:.4f} "
        f"{search.best_params_} ({time.time() - started:.0f}s)"
    )
    return search


def _candidates(grid):
    """Expand a {param: [values]} grid into sklearn param dicts (lists of values)."""
    combos = [{}]
    for key, options in grid.items():
        combos = [{**combo, key: [option]} for combo in combos for option in options]
    return combos


def out_of_fold_scores(estimator, x, y, folds):
    scores = np.zeros(len(y), dtype=float)
    fold_ids = np.zeros(len(y), dtype=int)
    for index, (train_idx, valid_idx) in enumerate(folds):
        model = clone(estimator)
        model.fit(take(x, train_idx), np.asarray(y)[train_idx])
        scores[valid_idx] = model.predict_proba(take(x, valid_idx))[:, 1]
        fold_ids[valid_idx] = index
    return scores, fold_ids


def per_fold_metrics(y, scores, fold_ids, threshold):
    rows = []
    for index in sorted(set(fold_ids.tolist())):
        mask = fold_ids == index
        rows.append(metrics_at(np.asarray(y)[mask], scores[mask], threshold))
    summary = {"folds": len(rows)}
    for key in ("accuracy", "precision", "recall", "f1"):
        values = np.array([row[key] for row in rows])
        summary[key] = round(float(values.mean()), 6)
        summary[f"{key}_std"] = round(float(values.std()), 6)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite the shipped model.")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "best_model.joblib")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing artifact: {output}", file=sys.stderr)
        return 1

    x_train = joblib.load(PROCESSED_DIR / "X_train_processed.joblib")
    y_train = np.asarray(joblib.load(PROCESSED_DIR / "y_train_processed.joblib")).ravel()
    x_test = joblib.load(PROCESSED_DIR / "X_test_processed.joblib")
    y_test = np.asarray(joblib.load(PROCESSED_DIR / "y_test_processed.joblib")).ravel()
    log(
        f"Train {x_train.shape} / test {x_test.shape} / "
        f"positive rate {y_train.mean():.4f} / type {type(x_train).__name__}"
    )

    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(x_train, y_train))

    searched, oof = {}, {}
    for name, (estimator, grid, extra) in FAMILIES.items():
        search = search_family(name, estimator, grid, extra, x_train, y_train, folds)
        searched[name] = search

        log(f"{name}: out-of-fold probabilities ({len(folds)} fits) ...")
        scores, fold_ids = out_of_fold_scores(search.best_estimator_, x_train, y_train, folds)
        oof_f1, threshold = best_f1_from_curve(y_train, scores)
        oof[name] = {
            "scores": scores,
            "fold_ids": fold_ids,
            "threshold": threshold,
            "f1": oof_f1,
            "cv": per_fold_metrics(y_train, scores, fold_ids, threshold),
        }
        log(
            f"{name}: out-of-fold F1 {oof_f1:.4f} at cut-off {threshold:.3f} "
            f"(5-fold mean F1 {oof[name]['cv']['f1']:.4f})"
        )

    winner = max(oof, key=lambda key: oof[key]["f1"])
    log(f"Winner by out-of-fold F1: {winner} ({oof[winner]['f1']:.4f})")

    # Full-train refit + the single evaluation on the held-out test set.
    final_model = clone(searched[winner].best_estimator_)
    final_model.fit(x_train, y_train)
    test_scores = final_model.predict_proba(x_test)[:, 1]
    threshold = oof[winner]["threshold"]
    test_at_threshold = metrics_at(y_test, test_scores, threshold)
    test_at_half = metrics_at(y_test, test_scores, 0.5)
    log(
        f"Test @ {threshold:.3f}: acc={test_at_threshold['accuracy']:.4f} "
        f"prec={test_at_threshold['precision']:.4f} rec={test_at_threshold['recall']:.4f} "
        f"f1={test_at_threshold['f1']:.4f}"
    )
    log(
        f"Test @ 0.500: acc={test_at_half['accuracy']:.4f} prec={test_at_half['precision']:.4f} "
        f"rec={test_at_half['recall']:.4f} f1={test_at_half['f1']:.4f}"
    )

    # Per-family test metrics, each at its own out-of-fold cut-off.
    family_rows = {}
    for name, search in searched.items():
        model = search.best_estimator_
        scores = model.predict_proba(x_test)[:, 1]
        family_rows[name] = {
            "threshold": oof[name]["threshold"],
            "metrics": metrics_at(y_test, scores, oof[name]["threshold"]),
        }
        log(
            f"{name:30s} test F1 {family_rows[name]['metrics']['f1']:.4f} "
            f"@ {family_rows[name]['threshold']:.3f}"
        )

    # ------------------------------------------------------------- artifacts --
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, output, compress=3)

    metadata = {
        "name": winner,
        "version": version,
        "trained_at": trained_at,
        "selection_metric": "out-of-fold F1 at the tuned decision threshold (training split)",
        "hyperparameters": {key: value for key, value in searched[winner].best_params_.items()},
        "decision_threshold": round(threshold, 6),
        "threshold_source": (
            "Cut-off maximising F1 on 5-fold out-of-fold predictions of the training "
            "split; the test set was never used to choose it."
        ),
        "metrics": rounded(test_at_threshold),
        "metrics_at_default_threshold": {
            "threshold": 0.5,
            **rounded(test_at_half),
        },
        "cv_f1": round(oof[winner]["cv"]["f1"], 6),
        "confusion_matrix": {
            "tn": test_at_threshold["tn"],
            "fp": test_at_threshold["fp"],
            "fn": test_at_threshold["fn"],
            "tp": test_at_threshold["tp"],
        },
        "dataset": {
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "features": int(x_train.shape[1]),
        },
        "note": (
            "Trained with backend/scripts/improve_model.py on the existing preprocessor "
            "artifact; predictions use `probability >= decision_threshold`. Metrics are "
            "measured on the held-out test set."
        ),
    }
    metadata_path = output.with_name(f"{output.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"Saved model    -> {output}")
    log(f"Saved metadata -> {metadata_path}")

    # --------------------------------------------------------------- reports --
    existing = pd.read_csv(COMPARISON_PATH) if COMPARISON_PATH.is_file() else pd.DataFrame()
    rows = []
    if not existing.empty:
        for record in existing.to_dict("records"):
            name = str(record.get("Model", "")).strip()
            if name in family_rows:
                continue  # replaced by the re-evaluated numbers below
            rows.append(
                {
                    "Model": name,
                    "Accuracy": record.get("Accuracy"),
                    "Precision": record.get("Precision"),
                    "Recall": record.get("Recall"),
                    "F1-score": record.get("F1-score"),
                    "CV-F1": record.get("CV-F1"),
                    "Threshold": "" if name == "Baseline" else 0.5,
                }
            )
    for name, payload in family_rows.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": payload["metrics"]["accuracy"],
                "Precision": payload["metrics"]["precision"],
                "Recall": payload["metrics"]["recall"],
                "F1-score": payload["metrics"]["f1"],
                "CV-F1": round(oof[name]["cv"]["f1"], 6),
                "Threshold": round(payload["threshold"], 3),
            }
        )

    order = ["Baseline", "Logistic Regression", "Decision Tree", "Random Forest",
             "Gradient Boosting", "Extra Trees", "KNN", "SVM", "Histogram Gradient Boosting"]
    rows.sort(key=lambda row: (order.index(row["Model"]) if row["Model"] in order else len(order)))
    comparison = pd.DataFrame(rows)
    comparison["CV-F1"] = comparison["CV-F1"].fillna("")  # models without a CV pass
    comparison.to_csv(COMPARISON_PATH, index=False)
    log(f"Saved comparison -> {COMPARISON_PATH}")
    print(comparison.round(4).to_string(index=False), flush=True)

    previous_evaluation = {}
    if EVALUATION_PATH.is_file():
        try:
            previous_evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_evaluation = {}

    confusion = dict(previous_evaluation.get("confusion_matrices") or {})
    for name, payload in family_rows.items():
        matrix = payload["metrics"]
        confusion[name] = {
            "tn": matrix["tn"],
            "fp": matrix["fp"],
            "fn": matrix["fn"],
            "tp": matrix["tp"],
            "threshold": round(payload["threshold"], 3),
            "source": f"Held-out test set, n = {int(x_test.shape[0]):,}",
        }

    models_payload = [
        {"name": row["Model"], **{key: row[key] for key in ("Accuracy", "Precision", "Recall", "F1-score")}}
        for row in rows
        if row["Model"] != "Baseline"
    ]
    models_payload = [
        {
            "name": entry["name"],
            "accuracy": round(float(entry["Accuracy"]), 6),
            "precision": round(float(entry["Precision"]), 6),
            "recall": round(float(entry["Recall"]), 6),
            "f1": round(float(entry["F1-score"]), 6),
            "threshold": next(row["Threshold"] for row in rows if row["Model"] == entry["name"]),
        }
        for entry in models_payload
    ]

    evaluation = {
        "status": "final",
        "label": "Final evaluation after hyperparameter tuning and cut-off optimisation",
        "evaluated_at": trained_at,
        "note": (
            "Every score below was produced by backend/scripts/improve_model.py (second "
            "pass): targeted grid search on the training split, decision cut-off chosen "
            "on out-of-fold predictions, then a single evaluation on the held-out test "
            f"set (n = {int(x_test.shape[0]):,}). The shipped model ({winner}) predicts "
            f"yes when probability >= {threshold:.3f}; rows whose threshold is 0.5 keep "
            "the default sklearn cut-off."
        ),
        "tuning": {
            "method": "GridSearchCV, scored by the best F1 on each candidate's precision/recall curve",
            "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
            "threshold_selection": (
                "argmax F1 over the out-of-fold precision/recall curve of the training split"
            ),
            "models": {
                name: {
                    "best_params": search.best_params_,
                    "curve_f1": round(float(search.best_score_), 6),
                    "out_of_fold_f1": round(oof[name]["f1"], 6),
                    "decision_threshold": round(oof[name]["threshold"], 4),
                }
                for name, search in searched.items()
            },
            "selected_model": winner,
            "selection_metric": "out-of-fold F1 at the tuned cut-off",
            "previous_pass": (previous_evaluation.get("tuning") or {}),
        },
        "cross_validation": {
            "model": winner,
            "folds": N_SPLITS,
            "strategy": f"StratifiedKFold(shuffle=True, random_state={SEED})",
            "decision_threshold": round(threshold, 4),
            **oof[winner]["cv"],
        },
        "confusion_matrices": confusion,
        "probability_note": (
            "Probabilities come from predict_proba only (out-of-fold for the cut-off, "
            "in-sample-free for the test metrics). SVM decision_function scores are never "
            "reported as probabilities."
        ),
        "models": models_payload,
    }
    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    log(f"Saved evaluation -> {EVALUATION_PATH}")

    summary = {
        "winner": winner,
        "threshold": round(threshold, 4),
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "test_f1": round(test_at_threshold["f1"], 6),
        "test_f1_at_0.5": round(test_at_half["f1"], 6),
        "out_of_fold_f1": round(oof[winner]["f1"], 6),
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
