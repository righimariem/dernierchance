"""Train the 4 models exposed by the API and measure them on the test set.

Models
------
1. Random Forest      -> models/best_model.joblib (already tuned, reused as-is)
2. Logistic Regression -> models/logistic_regression.joblib (trained here)
3. SVM (binary, RBF)  -> models/svm_binary.joblib (trained here)
4. SVM One-Class      -> models/svm_oneclass.joblib (trained on the NO class only)

The existing pipeline is not modified: the saved preprocessor is reused and the
processed matrices are read as they are. The test set is used once, for metrics.

Model settings (thresholds, hyperparameters) are in modeling/models.py (SUITE_*).

Run:
    python modeling/train_model_suite.py            # skip if files exist
    python modeling/train_model_suite.py --force    # retrain everything
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.svm import SVC, OneClassSVM

from common import (
    EVALUATION_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    classification_metrics,
    load_processed,
    read_json,
    timestamp,
    write_json,
)
from models import (
    LR_THRESHOLD,
    RF_THRESHOLD,
    SUITE_LR_PARAMS,
    SUITE_ONECLASS_PARAMS,
    SUITE_SVM_PARAMS,
)


def load_matrices():
    X_train, y_train, X_test, y_test = load_processed()
    print(f"Train: {X_train.shape} (NO={int((y_train == 0).sum())}, "
          f"YES={int((y_train == 1).sum())})", flush=True)
    print(f"Test : {X_test.shape} (NO={int((y_test == 0).sum())}, "
          f"YES={int((y_test == 1).sum())})", flush=True)
    return X_train, X_test, y_train, y_test


def metrics_block(y_true, y_pred, score):
    block = classification_metrics(y_true, y_pred)
    matrix = {key: block.pop(key) for key in ("tn", "fp", "fn", "tp")}
    block["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    block["roc_auc"] = float(roc_auc_score(y_true, score))
    block["confusion_matrix"] = matrix
    return block


def evaluate_binary(model, X, y, threshold):
    if callable(getattr(model, "predict_proba", None)):
        score = model.predict_proba(X)[:, 1]
        y_pred = (score >= threshold).astype(int)
    else:
        score = model.decision_function(X)
        y_pred = np.asarray(model.predict(X)).ravel().astype(int)
    return metrics_block(y, y_pred, score)


def evaluate_oneclass(model, X, y):
    raw = np.asarray(model.predict(X)).ravel()
    y_pred = (raw == -1).astype(int)          # -1 = anomaly = YES
    score = model.decision_function(X)        # higher = more anomalous
    return metrics_block(y, y_pred, score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="retrain even when the artifacts already exist")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    lr_path = MODELS_DIR / "logistic_regression.joblib"
    svm_path = MODELS_DIR / "svm_binary.joblib"
    oneclass_path = MODELS_DIR / "svm_oneclass.joblib"
    rf_path = MODELS_DIR / "best_model.joblib"

    if not args.force and lr_path.exists() and svm_path.exists() and oneclass_path.exists():
        print("Artifacts already exist. Use --force to retrain.", flush=True)
        return

    X_train, X_test, y_train, y_test = load_matrices()

    # ---------------------------------------------------------------- RF ----
    rf = joblib.load(rf_path)
    print("\nRandom Forest: loaded from models/best_model.joblib", flush=True)

    # ---------------------------------------------------------------- LR ----
    print("\nTraining Logistic Regression ...", flush=True)
    started = time.time()
    lr = LogisticRegression(**SUITE_LR_PARAMS)
    lr.fit(X_train, y_train)
    joblib.dump(lr, lr_path, compress=3)
    print(f"  done in {time.time() - started:.1f}s", flush=True)

    # --------------------------------------------------------------- SVM ----
    print("\nTraining SVM (binary, RBF) ...", flush=True)
    started = time.time()
    svm = SVC(**SUITE_SVM_PARAMS)
    svm.fit(X_train, y_train)
    joblib.dump(svm, svm_path, compress=3)
    print(f"  done in {time.time() - started:.1f}s", flush=True)

    # ---------------------------------------------------------- One-Class ---
    X_no = X_train[y_train == 0]
    print(f"\nTraining SVM One-Class on the NO class only ({X_no.shape[0]} rows) ...",
          flush=True)
    started = time.time()
    oneclass = OneClassSVM(**SUITE_ONECLASS_PARAMS)
    oneclass.fit(X_no)
    joblib.dump(oneclass, oneclass_path, compress=3)
    print(f"  done in {time.time() - started:.1f}s", flush=True)

    # ---------------------------------------------------------- evaluation --
    results = {
        "Random Forest": (evaluate_binary(rf, X_test, y_test, RF_THRESHOLD), RF_THRESHOLD),
        "Logistic Regression": (evaluate_binary(lr, X_test, y_test, LR_THRESHOLD), LR_THRESHOLD),
        "SVM (binary)": (evaluate_binary(svm, X_test, y_test, LR_THRESHOLD), "sign"),
        "SVM One-Class (trained on NO)": (evaluate_oneclass(oneclass, X_test, y_test), "sign"),
    }

    rows = []
    for name, (block, threshold) in results.items():
        rows.append({
            "Model": name,
            "Accuracy": round(block["accuracy"], 6),
            "Precision": round(block["precision"], 6),
            "Recall": round(block["recall"], 6),
            "F1-score": round(block["f1"], 6),
            "CV-F1": "",
            "Threshold": threshold,
        })
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n" + table.to_string(index=False), flush=True)

    # ------------------------------------------------------ evaluation JSON --
    previous = read_json(EVALUATION_PATH)

    payload = {
        "status": "final",
        "label": "Final evaluation of the 4 models exposed by the API",
        "evaluated_at": timestamp(),
        "note": (
            "Produced by modeling/train_model_suite.py on the held-out test set "
            "(n = 8,236). Random Forest is the tuned artifact (cut-off 0.221); Logistic "
            "Regression and the binary SVM use the default 0.5 cut-off; the One-Class SVM "
            "is trained on the NO class only and flags a customer as YES when it falls "
            "outside the learned boundary."
        ),
        "metrics_scope": "Held-out test set",
        "test_set": {
            "observations": int(len(y_test)),
            "positives": int((y_test == 1).sum()),
            "negatives": int((y_test == 0).sum()),
        },
        "confusion_matrices": {
            name: {**block["confusion_matrix"],
                   "source": "Held-out test set, n = 8,236"}
            for name, (block, _) in results.items()
        },
        "models": [
            {"name": name, "accuracy": round(block["accuracy"], 6),
             "precision": round(block["precision"], 6),
             "recall": round(block["recall"], 6), "f1": round(block["f1"], 6),
             "threshold": threshold}
            for name, (block, threshold) in results.items()
        ],
        "cross_validation": previous.get("cross_validation"),
        "probability_note": (
            "Probabilities come from predict_proba only. The binary SVM and the One-Class "
            "SVM expose decision_function scores, never probabilities."
        ),
    }
    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json(EVALUATION_PATH, payload)
    print(f"\nWritten: {REPORTS_DIR / 'model_comparison.csv'}", flush=True)
    print(f"Written: {EVALUATION_PATH}", flush=True)


if __name__ == "__main__":
    main()
