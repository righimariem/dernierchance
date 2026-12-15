"""BankPredict API — FastAPI application.

Run with:  uvicorn main:app --reload
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import config
from schemas import (
    DeleteResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionHistoryPage,
    PredictionRequest,
    PredictionResponse,
)
from services import analytics_service, history_service, model_service, prediction_service
from services.analytics_service import AnalyticsUnavailableError
from services.model_service import ModelNotReadyError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("bankpredict")


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = model_service.reload_artifacts()
    history_service.init_db()
    logger.info(
        "Artifacts loaded once at startup — ready models: %s",
        ", ".join(registry.ready_keys) or "none",
    )
    if not registry.ready:
        logger.warning(
            "Prediction endpoint will answer 503 until a classifier artifact exists in %s",
            config.PROJECT_ROOT / "models",
        )
    yield


app = FastAPI(
    title="BankPredict API",
    version="1.0.0",
    description=(
        "Bank Marketing subscription prediction (UCI dataset). "
        "Inference uses the exact preprocessing pipeline saved during training."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def _not_ready_detail(model_key: Optional[str] = None) -> dict:
    state = model_service.get_state(model_key)
    if state is None:
        return {
            "code": "unknown_model",
            "message": f"Unknown model '{model_key}'.",
            "available": list(config.MODELS),
        }
    return {
        "code": "model_not_ready",
        "message": state.model_error
        or state.preprocessor_error
        or "Model artifacts are not loaded.",
        "model": state.key,
        "model_loaded": state.model is not None,
        "preprocessor_loaded": state.preprocessor is not None,
    }


def _unknown_model_detail(model_key: str) -> dict:
    return {
        "code": "unknown_model",
        "message": f"Unknown model '{model_key}'.",
        "available": list(config.MODELS),
    }


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "name": "BankPredict API",
        "version": "1.0.0",
        "docs": "/docs",
        "api_prefix": config.API_PREFIX,
    }


@app.get(f"{config.API_PREFIX}/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    state = model_service.get_state()
    return HealthResponse(
        status="ok" if state.ready else "degraded",
        api_available=True,
        model_loaded=state.model is not None,
        preprocessor_loaded=state.preprocessor is not None,
        model_detail=state.status_text,
    )


@app.get(
    f"{config.API_PREFIX}/models",
    tags=["meta"],
    summary="The four models exposed by the API",
)
def list_models() -> dict:
    return {
        "default": config.DEFAULT_MODEL,
        "models": model_service.registry.summary(),
    }


@app.get(
    f"{config.API_PREFIX}/model-info",
    response_model=ModelInfoResponse,
    tags=["meta"],
)
def model_info(
    model: Optional[str] = Query(None, description="Model key (see /api/models)"),
) -> ModelInfoResponse:
    state = model_service.get_state(model)
    if state is None:
        raise HTTPException(status_code=400, detail=_unknown_model_detail(model))
    information = state.describe()

    metrics_available: list = []
    evaluation_status: Optional[str] = None
    try:
        performance = analytics_service.get_model_performance()
        evaluation_status = performance["status"]
        metrics_available = [metric["key"] for metric in performance["metrics"]]
    except AnalyticsUnavailableError as exc:
        information["messages"].append(str(exc))

    return ModelInfoResponse(
        model_key=information["model_key"],
        label=information["label"],
        kind=information["kind"],
        model_name=information["model_name"],
        model_version=information["model_version"],
        model_loaded=information["model_loaded"],
        preprocessor_loaded=information["preprocessor_loaded"],
        model_path=information["model_path"],
        preprocessor_path=information["preprocessor_path"],
        model_file_modified_at=information["model_file_modified_at"],
        trained_at=information["trained_at"],
        supports_probability=information["supports_probability"],
        probability_method=information["probability_method"],
        calibrated_probabilities=information["calibrated_probabilities"],
        probability_supported=information["probability_supported"],
        decision_threshold=information["decision_threshold"],
        ml_libraries=information["libraries"],
        features=information["features"],
        feature_count=information["feature_count"],
        evaluation_status=evaluation_status,
        evaluation_metrics_available=metrics_available,
        messages=information["messages"],
    )


@app.get(
    f"{config.API_PREFIX}/analytics/overview",
    tags=["analytics"],
    summary="Dataset statistics computed from data/bank_marketing_clean.csv",
)
def analytics_overview(refresh: bool = Query(False, description="Ignore the cache")):
    try:
        return analytics_service.get_overview(force_refresh=refresh)
    except AnalyticsUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "analytics_unavailable", "message": str(exc)},
        ) from exc


@app.get(
    f"{config.API_PREFIX}/model-performance",
    tags=["analytics"],
    summary="Real evaluation metrics of the trained classifiers",
)
def model_performance():
    try:
        return analytics_service.get_model_performance()
    except AnalyticsUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "performance_unavailable", "message": str(exc)},
        ) from exc


@app.post(
    f"{config.API_PREFIX}/predict",
    response_model=PredictionResponse,
    tags=["prediction"],
    responses={
        503: {"description": "The trained classifier is not available"},
        422: {"description": "Invalid customer data"},
    },
)
def create_prediction(payload: PredictionRequest) -> PredictionResponse:
    model_key = payload.model or config.DEFAULT_MODEL
    state = model_service.get_state(model_key)
    if state is None:
        raise HTTPException(status_code=400, detail=_unknown_model_detail(model_key))
    if not state.ready:
        raise HTTPException(status_code=503, detail=_not_ready_detail(model_key))

    try:
        result = prediction_service.predict(payload, model_key)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=_not_ready_detail(model_key)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail={"code": "prediction_failed", "message": str(exc)},
        ) from exc

    try:
        history_service.add_prediction(
            prediction=result["prediction"],
            predicted_label=result["predicted_label"],
            model_name=result["model_name"],
            probability=result["probability"],
            features=result["input"],
        )
    except Exception:  # noqa: BLE001 - never lose a successful prediction
        logger.exception("Could not persist the prediction in history")

    return PredictionResponse(
        prediction=result["prediction"],
        predicted_label=result["predicted_label"],
        model_name=result["model_name"],
        model_key=result["model_key"],
        kind=result["kind"],
        probability=round(result["probability"], 6)
        if result["probability"] is not None
        else None,
        decision_score=round(result["decision_score"], 6)
        if result["decision_score"] is not None
        else None,
    )


@app.get(
    f"{config.API_PREFIX}/predictions",
    response_model=PredictionHistoryPage,
    tags=["history"],
)
def list_predictions(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    label: Optional[str] = Query(None, pattern="^(yes|no)$"),
    model_name: Optional[str] = Query(None, alias="model"),
    search: Optional[str] = Query(None, max_length=100),
) -> PredictionHistoryPage:
    items, total = history_service.list_predictions(
        limit=limit,
        offset=offset,
        label=label,
        model_name=model_name,
        search=search,
    )
    return PredictionHistoryPage(items=items, total=total, limit=limit, offset=offset)


@app.get(f"{config.API_PREFIX}/predictions/{{prediction_id}}", tags=["history"])
def get_prediction(prediction_id: int) -> dict:
    record = history_service.get_prediction(prediction_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "not_found", "message": f"Prediction {prediction_id} not found."},
        )
    return record


@app.delete(
    f"{config.API_PREFIX}/predictions/{{prediction_id}}",
    response_model=DeleteResponse,
    tags=["history"],
)
def delete_prediction(prediction_id: int) -> DeleteResponse:
    deleted = history_service.delete_prediction(prediction_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"code": "not_found", "message": f"Prediction {prediction_id} not found."},
        )
    return DeleteResponse(deleted=deleted)


@app.delete(
    f"{config.API_PREFIX}/predictions",
    response_model=DeleteResponse,
    tags=["history"],
)
def delete_all_predictions() -> DeleteResponse:
    return DeleteResponse(deleted=history_service.delete_all())

