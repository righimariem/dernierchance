"""Train, evaluate and compare all the models with their initial settings.

Steps
-----
1. load the processed data            -> load_processed()   (common.py)
2. build the models                   -> build_models()     (models.py)
3. train the models                   -> train_models()
4. predict on the test set            -> predict_models()
5. evaluate each model                -> evaluate_model()   (common.py)
6. compare and save the results       -> compare_models()

Run from the repository root:
    python modeling/compare_models.py

Writes: reports/model_comparison.csv
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.class_weight import compute_sample_weight

from common import (
    compute_metrics,
    evaluate_model,
    load_processed,
    save_comparison,
)
from models import build_models


# =====================================================
# STEP 3. TRAIN THE MODELS
# =====================================================

def _as_dense(matrix):
    """Gradient Boosting needs dense data; other models accept sparse data."""
    return matrix.toarray() if sparse.issparse(matrix) else matrix


def train_models(models, X_train, y_train):
    """Fit every model. Special cases: Gradient Boosting and SVM One-Class."""
    X_train_dense = _as_dense(X_train)
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    # The One-Class SVM learns only the profile of customers who do not subscribe.
    X_train_no = X_train[np.asarray(y_train) == 0]

    for name, model in models.items():
        if name == "Gradient Boosting":
            model.fit(X_train_dense, y_train, sample_weight=sample_weights)
        elif name == "SVM One-Class":
            model.fit(X_train_no)
        else:
            model.fit(X_train, y_train)

    print("Les modeles ont ete entraines avec succes.")


# =====================================================
# STEP 4. PREDICT ON THE TEST SET
# =====================================================

def predict_models(models, X_test):
    """Return {model name: predictions on X_test}."""
    X_test_dense = _as_dense(X_test)
    predictions = {}

    for name, model in models.items():
        if name == "Gradient Boosting":
            predictions[name] = model.predict(X_test_dense)
        elif name == "SVM One-Class":
            # -1 = anomaly = YES (1), +1 = normal = NO (0)
            predictions[name] = (model.predict(X_test) == -1).astype(int)
        else:
            predictions[name] = model.predict(X_test)

    print("Les predictions ont ete effectuees avec succes.")
    return predictions


# =====================================================
# STEP 6. COMPARE AND SAVE THE RESULTS
# =====================================================

def compare_models(predictions, y_test):
    """Build the comparison table, print it and save it as CSV."""
    rows = [
        {"Model": name, **compute_metrics(y_test, y_pred)}
        for name, y_pred in predictions.items()
    ]
    results_df = pd.DataFrame(rows)

    print("\nCOMPARAISON DES MODELES")
    print(results_df.round(4))

    save_comparison(results_df)
    print("\nLes resultats ont ete sauvegardes avec succes.")
    return results_df


# =====================================================
# MAIN : RUN ALL THE STEPS
# =====================================================

def main():
    # STEP 1. LOAD THE PROCESSED DATA
    X_train, y_train, X_test, y_test = load_processed()

    print("TRAINING DATA")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("\nTEST DATA")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    # STEP 2. BUILD THE MODELS (see modeling/models.py)
    models = build_models()

    # STEP 3. TRAIN THE MODELS
    train_models(models, X_train, y_train)

    # STEP 4. PREDICT ON THE TEST SET
    predictions = predict_models(models, X_test)

    # STEP 5. EVALUATE EACH MODEL
    for name, y_pred in predictions.items():
        evaluate_model(name, y_test, y_pred)

    # STEP 6. COMPARE AND SAVE THE RESULTS
    compare_models(predictions, y_test)


if __name__ == "__main__":
    main()
