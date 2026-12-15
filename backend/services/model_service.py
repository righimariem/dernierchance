"""Loading and introspection of the persisted ML artifacts.

Four models are loaded once at application startup. When an artifact is missing
its state stays clearly "not ready": the API never falls back to a fake model or
to simulated predictions.
"""

import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from config import (
    DEFAULT_MODEL,
    FEATURE_COLUMNS,
    MODELS,
    MODEL_NAME_OVERRIDE,
    PREPROCESSOR_PATH,
)

logger = logging.getLogger("bankpredict.model")

_FRIENDLY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "DecisionTreeClassifier": "Decision Tree",
    "RandomForestClassifier": "Random Forest",
    "GradientBoostingClassifier": "Gradient Boosting",
    "HistGradientBoostingClassifier": "Histogram Gradient Boosting",
    "KNeighborsClassifier": "KNN",
    "SVC": "SVM",
    "LinearSVC": "SVM",
    "NuSVC": "SVM",
    "OneClassSVM": "SVM One-Class",
    "CalibratedClassifierCV": "Calibrated classifier",
    "XGBClassifier": "XGBoost",
    "LGBMClassifier": "LightGBM",
    "CatBoostClassifier": "CatBoost",
}


class ModelNotReadyError(RuntimeError):
    """Raised when a prediction is requested without a loaded model."""


class UnknownModelError(RuntimeError):
    """Raised when the requested model key is not in the registry."""


def _iso(mtime: Optional[float]) -> Optional[str]:
    if mtime is None:
        return None
    return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(timespec="seconds")


def _unwrap(model):
    """Return (estimator, is_calibrated) for calibrated or plain classifiers."""
    if isinstance(model, CalibratedClassifierCV):
        inner = getattr(model, "estimator", None)
        if inner is None:
            inner = getattr(model, "base_estimator", None)
        if isinstance(inner, Pipeline):
            inner = inner[-1]
        return inner, True
    if isinstance(model, Pipeline):
        return model[-1], False
    return model, False


def _friendly_name(model) -> str:
    estimator, calibrated = _unwrap(model)
    class_name = type(estimator).__name__
    name = _FRIENDLY_NAMES.get(class_name, class_name)
    if calibrated and estimator is not model:
        name = f"{name} (calibrated)"
    return name


def _read_metadata(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    try:
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict):
                return payload
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read model metadata %s: %s", path, exc)
    return {}


def _preprocessor_columns(preprocessor) -> list:
    columns: list = []
    transformers = getattr(preprocessor, "transformers_", None)
    if transformers is None:
        transformers = getattr(preprocessor, "transformers", [])
    for _, _, cols in transformers:
        if cols is None or isinstance(cols, str):
            if isinstance(cols, str):
                columns.append(cols)
            continue
        try:
            columns.extend(str(col) for col in cols)
        except TypeError:
            continue
    return columns


class ModelState:
    """In-memory holder for one model and the shared preprocessor."""

    def __init__(self, key: str, spec: dict) -> None:
        self.key = key
        self.label = spec["label"]
        self.kind = spec["kind"]
        self.model_path: Path = spec["path"]
        self.metadata_path: Optional[Path] = spec.get("metadata")
        self.default_threshold = spec.get("threshold")
        self.preprocessor_path: Path = PREPROCESSOR_PATH
        self.model = None
        self.preprocessor = None
        self.model_name: Optional[str] = None
        self.model_version: Optional[str] = None
        self.model_error: Optional[str] = None
        self.preprocessor_error: Optional[str] = None
        self.model_modified_at: Optional[str] = None
        self.trained_at: Optional[str] = None
        self.feature_columns: list = list(FEATURE_COLUMNS)
        self.preprocessor_columns: list = []
        self.supports_probability: bool = False
        self.probability_method: Optional[str] = None
        self.calibrated_probabilities: bool = False
        self.decision_threshold: Optional[float] = None
        self.messages: list = []
        self.libraries: dict = {}

    # ------------------------------------------------------------------ #

    @property
    def ready(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    @property
    def status_text(self) -> str:
        if self.ready:
            return "ready"
        if self.model is None and self.preprocessor is None:
            return "model and preprocessor not loaded"
        if self.model is None:
            return "model not loaded"
        return "preprocessor not loaded"

    def _refresh_libraries(self) -> None:
        import numpy
        import scipy

        self.libraries = {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        }

    def load(self, preprocessor=None, preprocessor_error=None,
             preprocessor_columns=None) -> "ModelState":
        """(Re)load this model. The preprocessor is shared by all models."""
        self._refresh_libraries()
        self.messages = []
        self.model = None
        self.model_error = None
        self.supports_probability = False
        self.probability_method = None
        self.calibrated_probabilities = False
        self.decision_threshold = None
        self.model_name = None
        self.model_version = None
        self.trained_at = None
        self.preprocessor = preprocessor
        self.preprocessor_error = preprocessor_error
        self.preprocessor_columns = list(preprocessor_columns or [])
        self._load_model()
        self._check_feature_alignment()
        return self

    def _load_model(self) -> None:
        if not self.model_path.is_file():
            self.model_error = (
                f"Trained classifier not found at {self.model_path}. "
                "Run modeling/train_model_suite.py or point the model path "
                "at an existing artifact. Predictions stay disabled until then."
            )
            self.messages.append(self.model_error)
            logger.warning(self.model_error)
            return
        try:
            self.model = joblib.load(self.model_path)
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.model_error = f"Could not load classifier: {exc}"
            self.messages.append(self.model_error)
            logger.exception("Failed to load classifier %s", self.model_path)
            return

        metadata = _read_metadata(self.metadata_path)
        estimator, calibrated = _unwrap(self.model)
        self.calibrated_probabilities = calibrated
        self.model_name = (
            MODEL_NAME_OVERRIDE
            or metadata.get("name")
            or metadata.get("model_name")
            or _friendly_name(self.model)
        )
        self.model_version = (
            metadata.get("version")
            or metadata.get("model_version")
            or None
        )
        self.trained_at = metadata.get("trained_at") or metadata.get("created_at") or None
        self.decision_threshold = self._read_threshold(metadata)
        if self.decision_threshold is None:
            self.decision_threshold = self.default_threshold

        self.supports_probability = callable(getattr(self.model, "predict_proba", None))
        if self.supports_probability:
            self.probability_method = (
                "predict_proba (calibrated)" if calibrated else "predict_proba"
            )
        else:
            self.probability_method = None
            self.messages.append(
                "This estimator exposes no predict_proba; probability stays null "
                "(decision_function scores are never reported as probabilities)."
            )

        try:
            self.model_modified_at = _iso(self.model_path.stat().st_mtime)
        except OSError:
            self.model_modified_at = None
        logger.info(
            "Model '%s' loaded from %s -> %s (probability: %s)",
            self.key,
            self.model_path,
            self.model_name,
            self.probability_method or "unavailable",
        )
        del estimator

    @staticmethod
    def _read_threshold(metadata: dict) -> Optional[float]:
        """Decision cut-off shipped next to the model (None = sklearn default)."""
        raw = metadata.get("decision_threshold")
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid decision_threshold in metadata: %r", raw)
            return None
        if not 0.0 < value < 1.0:
            logger.warning("Ignoring out-of-range decision_threshold: %r", raw)
            return None
        return value

    def _check_feature_alignment(self) -> None:
        if not self.preprocessor_columns:
            return
        expected = set(FEATURE_COLUMNS)
        available = set(self.preprocessor_columns)
        missing = sorted(expected - available)
        unexpected = sorted(available - expected)
        if missing or unexpected:
            self.messages.append(
                "Feature names do not match the saved preprocessor: "
                f"missing={missing or 'none'}, unexpected={unexpected or 'none'}."
            )
            logger.error("Feature mismatch: missing=%s unexpected=%s", missing, unexpected)

    # ------------------------------------------------------------------ #

    def describe(self) -> dict:
        return {
            "model_key": self.key,
            "label": self.label,
            "kind": self.kind,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_loaded": self.model is not None,
            "preprocessor_loaded": self.preprocessor is not None,
            "model_path": str(self.model_path),
            "preprocessor_path": str(self.preprocessor_path),
            "model_file_modified_at": self.model_modified_at,
            "trained_at": self.trained_at,
            "supports_probability": self.supports_probability,
            "probability_method": self.probability_method,
            "calibrated_probabilities": self.calibrated_probabilities,
            "probability_supported": self.supports_probability,
            "decision_threshold": self.decision_threshold,
            "features": list(self.feature_columns),
            "feature_count": len(self.feature_columns),
            "libraries": self.libraries,
            "messages": list(self.messages),
        }


class ModelRegistry:
    """Holds the shared preprocessor and one state per model."""

    def __init__(self) -> None:
        self.preprocessor = None
        self.preprocessor_error: Optional[str] = None
        self.preprocessor_columns: list = []
        self.states: dict = {}
        self.messages: list = []
        self.libraries: dict = {}

    @property
    def ready(self) -> bool:
        return any(state.ready for state in self.states.values())

    @property
    def ready_keys(self) -> list:
        return [key for key, state in self.states.items() if state.ready]

    def get(self, model_key: Optional[str] = None) -> Optional[ModelState]:
        return self.states.get(model_key or DEFAULT_MODEL)

    def load(self) -> "ModelRegistry":
        self.messages = []
        self._load_preprocessor()
        self.states = {}
        for key, spec in MODELS.items():
            state = ModelState(key, spec)
            state.load(self.preprocessor, self.preprocessor_error,
                       self.preprocessor_columns)
            self.states[key] = state
        return self

    def _load_preprocessor(self) -> None:
        self.preprocessor = None
        self.preprocessor_error = None
        self.preprocessor_columns = []
        if not PREPROCESSOR_PATH.is_file():
            self.preprocessor_error = f"Preprocessor artifact not found: {PREPROCESSOR_PATH}"
            self.messages.append(self.preprocessor_error)
            logger.error(self.preprocessor_error)
            return
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.preprocessor = joblib.load(PREPROCESSOR_PATH)
            version_warning = any(
                "InconsistentVersionWarning" in type(warning.message).__name__
                for warning in caught
            )
            if version_warning:
                self.messages.append(
                    "The preprocessor was pickled with a different scikit-learn "
                    "patch version; verify the installed version matches the one "
                    "used for training before trusting predictions."
                )
            self.preprocessor_columns = _preprocessor_columns(self.preprocessor)
            logger.info(
                "Preprocessor loaded from %s (%d input features)",
                PREPROCESSOR_PATH,
                len(self.preprocessor_columns),
            )
        except Exception as exc:  # noqa: BLE001 - keep the API alive
            self.preprocessor = None
            self.preprocessor_error = f"Could not load preprocessor: {exc}"
            self.messages.append(self.preprocessor_error)
            logger.exception("Failed to load preprocessor")

    def summary(self) -> list:
        return [
            {
                "key": key,
                "label": state.label,
                "kind": state.kind,
                "model_name": state.model_name,
                "model_version": state.model_version,
                "loaded": state.ready,
                "supports_probability": state.supports_probability,
                "decision_threshold": state.decision_threshold,
                "model_path": str(state.model_path),
            }
            for key, state in self.states.items()
        ]


registry = ModelRegistry()


def get_state(model_key: Optional[str] = None) -> Optional[ModelState]:
    return registry.get(model_key)


def reload_artifacts() -> ModelRegistry:
    return registry.load()
