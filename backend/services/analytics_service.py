"""Dataset analytics and model-evaluation reporting, computed from real files."""

import csv
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import (
    ANALYTICS_CACHE_TTL_SECONDS,
    DATASET_PATH,
    DATASET_SEPARATOR,
    EVALUATION_PATH,
    FEATURE_COLUMNS,
    MODEL_COMPARISON_PATH,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
    Y_TEST_PATH,
    Y_TRAIN_PATH,
)

logger = logging.getLogger("bankpredict.analytics")

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-score"]
METRIC_KEYS = ["accuracy", "precision", "recall", "f1"]


class AnalyticsUnavailableError(RuntimeError):
    """Raised when the dataset or the evaluation files cannot be read."""


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


class _Cache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl = max(0, ttl_seconds)
        self._value = None
        self._computed_at = None
        self._lock = threading.Lock()

    def get(self, force_refresh: bool = False):
        with self._lock:
            fresh = (
                self._value is not None
                and self._computed_at is not None
                and (datetime.now(timezone.utc) - self._computed_at).total_seconds()
                < self.ttl
            )
            if fresh and not force_refresh:
                return self._value, False
            value = build_overview()
            self._value = value
            self._computed_at = datetime.now(timezone.utc)
            return value, True


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.is_file():
        raise AnalyticsUnavailableError(f"Cleaned dataset not found: {DATASET_PATH}")
    try:
        frame = pd.read_csv(DATASET_PATH, sep=DATASET_SEPARATOR)
    except Exception as exc:  # noqa: BLE001
        raise AnalyticsUnavailableError(f"Could not read dataset: {exc}") from exc
    if TARGET_COLUMN not in frame.columns:
        raise AnalyticsUnavailableError(
            f"Dataset {DATASET_PATH} has no '{TARGET_COLUMN}' column."
        )
    return frame


def _rate_block(frame: pd.DataFrame, column: str, order=None) -> list:
    if column not in frame.columns:
        return []
    target = frame[TARGET_COLUMN].astype(str).str.strip().str.lower()
    grouped = (
        pd.DataFrame({"group": frame[column].astype(str), "target": target})
        .assign(positive=lambda df: (df["target"] == "yes").astype(int))
        .groupby("group", observed=True)
        .agg(total=("positive", "size"), yes=("positive", "sum"))
        .reset_index()
    )
    grouped["no"] = grouped["total"] - grouped["yes"]
    grouped["rate"] = grouped["yes"] / grouped["total"]
    if order:
        lookup = {label: index for index, label in enumerate(order)}
        grouped["_order"] = grouped["group"].map(lookup).fillna(len(lookup))
        grouped = grouped.sort_values(["_order", "group"])
    else:
        grouped = grouped.sort_values(["rate", "total"], ascending=[False, False])
    return [
        {
            "label": str(row.group),
            "total": int(row.total),
            "yes": int(row.yes),
            "no": int(row.no),
            "rate": round(float(row.rate), 6),
        }
        for row in grouped.itertuples()
    ]


def _numeric_summary(frame: pd.DataFrame) -> list:
    # pdays keeps the 999 sentinel in the cleaned CSV, so it is not summarised as
    # a continuous feature here (the pipeline itself replaces 999 with NaN).
    features = [
        column
        for column in FEATURE_COLUMNS
        if column != "pdays"
        and column in frame.columns
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    summary = []
    for column in features:
        series = frame[column].dropna()
        if series.empty:
            continue
        summary.append(
            {
                "feature": column,
                "mean": round(float(series.mean()), 3),
                "median": round(float(series.median()), 3),
                "min": round(float(series.min()), 3),
                "max": round(float(series.max()), 3),
                "std": round(float(series.std()), 3),
            }
        )
    return summary


def _age_distribution(frame: pd.DataFrame) -> list:
    if "age" not in frame.columns:
        return []
    bins = [16, 25, 35, 45, 55, 65, 120]
    labels = ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    buckets = pd.cut(frame["age"], bins=bins, labels=labels, right=False)
    counts = buckets.value_counts().reindex(labels).fillna(0)
    target = frame[TARGET_COLUMN].astype(str).str.lower()
    positives = (
        pd.DataFrame({"bucket": buckets, "target": target})
        .assign(positive=lambda df: (df["target"] == "yes").astype(int))
        .groupby("bucket", observed=True)["positive"]
        .sum()
        .reindex(labels)
        .fillna(0)
    )
    return [
        {
            "label": label,
            "total": int(counts[label]),
            "yes": int(positives[label]),
            "rate": round(float(positives[label] / counts[label]), 6) if counts[label] else 0.0,
        }
        for label in labels
    ]


def _unknown_values(frame: pd.DataFrame) -> list:
    rows = []
    for column in frame.select_dtypes(include="object").columns:
        if column == TARGET_COLUMN:
            continue
        count = int((frame[column].astype(str).str.strip().str.lower() == "unknown").sum())
        if count:
            rows.append(
                {
                    "feature": column,
                    "count": count,
                    "percentage": round(count / len(frame) * 100, 2),
                }
            )
    rows.sort(key=lambda item: item["count"], reverse=True)
    return rows


def build_overview() -> dict:
    frame = _load_dataset()
    total = int(len(frame))
    target = frame[TARGET_COLUMN].astype(str).str.strip().str.lower()
    yes = int((target == "yes").sum())
    no = int((target == "no").sum())
    unknown_total = int(target.isin(["yes", "no"]).eq(False).sum())

    raw_observations = _count_lines(RAW_DATASET_PATH)
    duplicates_removed = (
        raw_observations - total if raw_observations and raw_observations >= total else None
    )

    previous_block = None
    if "pdays" in frame.columns:
        contacted = frame["pdays"] != 999
        contacted_count = int(contacted.sum())
        not_contacted_count = total - contacted_count
        previous_block = {
            "contacted": contacted_count,
            "not_contacted": not_contacted_count,
            "rate_contacted": round(
                float((target[contacted] == "yes").sum() / contacted_count), 6
            )
            if contacted_count
            else None,
            "rate_not_contacted": round(
                float((target[~contacted] == "yes").sum() / not_contacted_count), 6
            )
            if not_contacted_count
            else None,
        }

    overview = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_file": str(DATASET_PATH),
            "source_file_relative": str(
                Path(DATASET_PATH).resolve().relative_to(PROJECT_ROOT.resolve())
            )
            if str(DATASET_PATH).startswith(str(PROJECT_ROOT))
            else DATASET_PATH.name,
            "cache_ttl_seconds": ANALYTICS_CACHE_TTL_SECONDS,
        },
        "dataset": {
            "total_observations": total,
            "input_features": len(FEATURE_COLUMNS),
            "target_column": TARGET_COLUMN,
            "source_observations": raw_observations or None,
            "duplicate_rows_removed": duplicates_removed,
            "missing_values": int(frame.isnull().sum().sum()),
            "unlabelled_observations": unknown_total,
            "train_observations": _count_lines(Y_TRAIN_PATH) or None,
            "test_observations": _count_lines(Y_TEST_PATH) or None,
            "unknown_value_features": _unknown_values(frame),
        },
        "target": {
            "yes": yes,
            "no": no,
            "total": total,
            "subscription_rate": round(yes / total, 6) if total else 0.0,
            "distribution": [
                {"label": "no", "count": no, "rate": round(no / total, 6) if total else 0.0},
                {"label": "yes", "count": yes, "rate": round(yes / total, 6) if total else 0.0},
            ],
        },
        "subscription_rate_by_job": _rate_block(frame, "job"),
        "subscription_rate_by_poutcome": _rate_block(
            frame, "poutcome", order=["nonexistent", "failure", "success"]
        ),
        "subscription_rate_by_education": _rate_block(frame, "education"),
        "subscription_rate_by_contact": _rate_block(frame, "contact"),
        "subscription_rate_by_marital": _rate_block(frame, "marital"),
        "subscription_rate_by_month": _rate_block(frame, "month", order=MONTH_ORDER),
        "age_distribution": _age_distribution(frame),
        "numeric_summary": _numeric_summary(frame),
        "previous_contact": previous_block,
    }
    return overview


_cache = _Cache(ANALYTICS_CACHE_TTL_SECONDS)


def get_overview(force_refresh: bool = False) -> dict:
    payload, recomputed = _cache.get(force_refresh=force_refresh)
    payload = dict(payload)
    payload["meta"] = {**payload["meta"], "cached": not recomputed}
    return payload


# --------------------------------------------------------------------------- #
# Model performance
# --------------------------------------------------------------------------- #


def _read_comparison_csv() -> list:
    if not MODEL_COMPARISON_PATH.is_file():
        raise AnalyticsUnavailableError(
            f"Model comparison file not found: {MODEL_COMPARISON_PATH}"
        )
    rows = []
    with MODEL_COMPARISON_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            name = (raw.get("Model") or "").strip()
            if not name:
                continue
            entry = {"name": name}
            for column, key in zip(METRIC_COLUMNS, METRIC_KEYS):
                value = raw.get(column)
                try:
                    entry[key] = round(float(value), 6) if value not in (None, "") else None
                except (TypeError, ValueError):
                    entry[key] = None
            rows.append(entry)
    return rows


def _read_evaluation() -> dict:
    if not EVALUATION_PATH.is_file():
        return {}
    try:
        with EVALUATION_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read evaluation file: %s", exc)
        return {}


def _test_set_info() -> dict:
    if not Y_TEST_PATH.is_file():
        return {"observations": None, "positives": None, "negatives": None}
    try:
        series = pd.read_csv(Y_TEST_PATH).squeeze("columns")
        positives = int((series == 1).sum())
        return {
            "observations": int(len(series)),
            "positives": positives,
            "negatives": int(len(series) - positives),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read test labels: %s", exc)
        return {"observations": None, "positives": None, "negatives": None}


def get_model_performance() -> dict:
    evaluation = _read_evaluation()
    source = "reports/model_comparison.csv"
    try:
        models = _read_comparison_csv()
    except AnalyticsUnavailableError:
        models = list(evaluation.get("models") or [])
        source = "model_evaluation.json (snapshot)"

    baseline = next((m for m in models if m["name"].lower() == "baseline"), None)
    candidates = [m for m in models if m is not baseline]
    if not candidates:
        raise AnalyticsUnavailableError("No model metrics are available yet.")

    confusion = {k.lower(): v for k, v in (evaluation.get("confusion_matrices") or {}).items()}
    for entry in candidates:
        matrix = confusion.get(entry["name"].lower())
        entry["confusion_matrix"] = matrix
        if matrix:
            tn, fp = int(matrix["tn"]), int(matrix["fp"])
            fn, tp = int(matrix["fn"]), int(matrix["tp"])
            entry["confusion_derived_accuracy"] = round(
                (tn + tp) / max(tn + fp + fn + tp, 1), 6
            )

    def best(key):
        scored = [m for m in candidates if m.get(key) is not None]
        if not scored:
            return None
        top = max(scored, key=lambda m: m[key])
        return {"model": top["name"], "value": top[key]}

    status = (evaluation.get("status") or "initial").lower()
    payload = {
        "status": status,
        "is_final": status == "final",
        "status_label": evaluation.get("label")
        or ("Final evaluation" if status == "final" else "Initial evaluation (before tuning)"),
        "evaluated_at": evaluation.get("evaluated_at"),
        "note": evaluation.get("note"),
        "metrics_scope": "Held-out test set",
        "test_set": _test_set_info(),
        "metrics": [
            {"key": "accuracy", "label": "Accuracy"},
            {"key": "precision", "label": "Precision"},
            {"key": "recall", "label": "Recall"},
            {"key": "f1", "label": "F1-score"},
        ],
        "models": candidates,
        "baseline": baseline,
        "best": {
            "by_accuracy": best("accuracy"),
            "by_precision": best("precision"),
            "by_recall": best("recall"),
            "by_f1": best("f1"),
        },
        "cross_validation": evaluation.get("cross_validation"),
        "probability_note": evaluation.get("probability_note"),
        "source": source,
        "comparison_file": str(MODEL_COMPARISON_PATH),
    }
    return payload
