"""SQLite persistence for real, successful predictions."""

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from math import isnan
from pathlib import Path
from typing import Optional

from config import DB_PATH

logger = logging.getLogger("bankpredict.history")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    prediction INTEGER NOT NULL,
    predicted_label TEXT NOT NULL,
    model_name TEXT NOT NULL,
    probability REAL,
    input_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at DESC);
"""

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with _lock, _connect() as connection:
        connection.executescript(_SCHEMA)
    logger.info("Prediction history database ready at %s", DB_PATH)


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "prediction": int(row["prediction"]),
        "predicted_label": row["predicted_label"],
        "model_name": row["model_name"],
        "probability": row["probability"],
        "input": json.loads(row["input_json"]),
    }


def _json_safe(value):
    if value is None:
        return None
    if isinstance(value, float) and isnan(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return str(value)
    return value


def add_prediction(
    prediction: int,
    predicted_label: str,
    model_name: str,
    probability: Optional[float],
    features: dict,
) -> int:
    payload = {key: _json_safe(value) for key, value in features.items()}
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _lock, _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO predictions
                (created_at, prediction, predicted_label, model_name, probability, input_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                int(prediction),
                predicted_label,
                model_name,
                probability,
                json.dumps(payload, ensure_ascii=False),
            ),
        )
        return int(cursor.lastrowid)


def list_predictions(
    limit: int = 50,
    offset: int = 0,
    label: Optional[str] = None,
    model_name: Optional[str] = None,
    search: Optional[str] = None,
) -> tuple:
    clauses = []
    params: list = []
    if label in ("yes", "no"):
        clauses.append("predicted_label = ?")
        params.append(label)
    if model_name:
        clauses.append("model_name = ?")
        params.append(model_name)
    if search:
        clauses.append("(input_json LIKE ? OR model_name LIKE ? OR predicted_label LIKE ?)")
        wildcard = f"%{search}%"
        params.extend([wildcard, wildcard, wildcard])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with _lock, _connect() as connection:
        total = connection.execute(
            f"SELECT COUNT(*) AS total FROM predictions {where}", params
        ).fetchone()["total"]
        rows = connection.execute(
            f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
    return [_row_to_dict(row) for row in rows], int(total)


def get_prediction(prediction_id: int) -> Optional[dict]:
    with _lock, _connect() as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def delete_prediction(prediction_id: int) -> int:
    with _lock, _connect() as connection:
        cursor = connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
    return int(cursor.rowcount)


def delete_all() -> int:
    with _lock, _connect() as connection:
        cursor = connection.execute("DELETE FROM predictions")
    return int(cursor.rowcount)


def distinct_models() -> list:
    with _lock, _connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT model_name FROM predictions ORDER BY model_name"
        ).fetchall()
    return [row["model_name"] for row in rows]
