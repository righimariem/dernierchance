"""Inference: request -> DataFrame -> saved preprocessor -> saved classifier."""

import logging

import numpy as np
import pandas as pd
from scipy import sparse

from services.model_service import ModelNotReadyError, get_state

logger = logging.getLogger("bankpredict.prediction")

# Request field name -> dataset column name (only the dotted names differ).
FIELD_TO_COLUMN = {
    "age": "age",
    "job": "job",
    "marital": "marital",
    "education": "education",
    "default": "default",
    "housing": "housing",
    "loan": "loan",
    "contact": "contact",
    "month": "month",
    "day_of_week": "day_of_week",
    "pdays": "pdays",
    "previous": "previous",
    "poutcome": "poutcome",
    "emp_var_rate": "emp.var.rate",
    "cons_price_idx": "cons.price.idx",
    "cons_conf_idx": "cons.conf.idx",
    "euribor3m": "euribor3m",
    "nr_employed": "nr.employed",
    "previously_contacted": "previously_contacted",
}


def build_dataframe(payload) -> pd.DataFrame:
    """One-row DataFrame with the exact columns/order of the training matrix."""
    state = get_state()
    values = payload.model_dump()  # python field names -> values
    row = {FIELD_TO_COLUMN[name]: values[name] for name in FIELD_TO_COLUMN}
    columns = state.feature_columns or list(row.keys())
    missing = [col for col in columns if col not in row]
    if missing:
        raise ValueError(f"Missing features for the saved pipeline: {missing}")
    return pd.DataFrame([[row[column] for column in columns]], columns=columns)


def _predict_compatible(model, matrix):
    """Some estimators cannot consume sparse input; densify only if required."""
    try:
        return model.predict(matrix), matrix
    except (TypeError, ValueError):
        if sparse.issparse(matrix):
            dense = matrix.toarray()
            return model.predict(dense), dense
        raise


def predict(payload) -> dict:
    state = get_state()
    if not state.ready:
        raise ModelNotReadyError(state.model_error or state.preprocessor_error or "Model not ready")

    frame = build_dataframe(payload)
    matrix = state.preprocessor.transform(frame)
    if sparse.issparse(matrix):
        matrix = matrix.tocsr()

    raw_prediction, matrix = _predict_compatible(state.model, matrix)
    prediction = int(np.asarray(raw_prediction).ravel()[0])
    if prediction not in (0, 1):
        raise ValueError(f"Unexpected class returned by the model: {prediction}")

    probability = None
    probability_source = None
    if state.supports_probability:
        try:
            proba = state.model.predict_proba(matrix)
            classes = list(getattr(state.model, "classes_", [0, 1]))
            positive_index = classes.index(1) if 1 in classes else len(classes) - 1
            probability = float(proba[0][positive_index])
            probability_source = state.probability_method
        except Exception:  # noqa: BLE001 - never fake a probability
            logger.exception("predict_proba failed; returning prediction without probability")
            probability = None
            probability_source = None

    # The tuned cut-off is the operating point stored with the model: a customer
    # is contacted when the predicted probability reaches it.
    threshold = state.decision_threshold
    if threshold is not None and probability is not None:
        thresholded = int(probability >= threshold)
        if thresholded != prediction:
            logger.info(
                "Decision threshold %.3f overrides predict(): p=%.4f -> %s",
                threshold,
                probability,
                "yes" if thresholded else "no",
            )
        prediction = thresholded

    result = {
        "prediction": prediction,
        "predicted_label": "yes" if prediction == 1 else "no",
        "model_name": state.model_name or "unknown",
        "probability": probability,
        "probability_source": probability_source,
        "decision_threshold": threshold,
        "input": frame.iloc[0].to_dict(),
    }
    logger.info(
        "Prediction: label=%s model=%s probability=%s",
        result["predicted_label"],
        result["model_name"],
        probability,
    )
    return result
