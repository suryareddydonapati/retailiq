"""FastAPI service for model status, local evaluation metrics, and forecasts."""

from __future__ import annotations

import os
import logging
import sqlite3
import hmac
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from data.db import (DEFAULT_DB_PATH, MissingSalesHistoryError, read_calendar_lags,
                     read_studio_calendar_lags, save_prediction)
from features import FEATURE_COLUMNS, feature_row
from ml_studio import load_studio_artifact
from train import DEFAULT_ARTIFACT

logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    store_id: str = Field(min_length=1, max_length=120)
    product_id: str | None = Field(default=None, min_length=1, max_length=160)
    category: str | None = Field(default=None, min_length=1, max_length=160)
    lag_1: float | None = Field(default=None, ge=0, le=1_000_000)
    lag_7: float | None = Field(default=None, ge=0, le=1_000_000)
    studio_run_id: str | None = Field(default=None, min_length=16, max_length=80)
    studio_owner_id: str | None = Field(default=None, min_length=16, max_length=80)

    @field_validator("store_id", mode="before")
    @classmethod
    def trim_store_id(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("product_id", "category", "studio_run_id", "studio_owner_id", mode="before")
    @classmethod
    def trim_optional_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def require_both_lags_for_override(self) -> "PredictionRequest":
        if (self.lag_1 is None) != (self.lag_7 is None):
            raise ValueError("Provide both lag_1 and lag_7 to override stored history, or omit both.")
        if (self.studio_run_id is None) != (self.studio_owner_id is None):
            raise ValueError("The selected saved model is unavailable.")
        return self


class PredictionResponse(BaseModel):
    date: date
    store_id: str
    predicted_units: float
    model_name: str
    data_source: str


def load_artifact(path: str):
    candidate = Path(path)
    if not candidate.exists():
        return None
    try:
        artifact = joblib.load(candidate)
        required = {"pipeline", "model_name", "data_source", "metrics", "training_cutoff", "train_rows", "test_rows"}
        if not isinstance(artifact, dict) or not required.issubset(artifact):
            raise ValueError("Artifact does not contain required model fields")
        return artifact
    except Exception:
        logger.exception("Could not load RetailIQ model artifact at %s", candidate)
        return None


def public_data_source(source: object) -> str:
    """Keep internal filenames and source labels out of public API responses."""
    label = str(source or "").casefold()
    if label.startswith("synthetic"):
        return "synthetic_demo"
    if label.startswith("uci_online_retail_ii"):
        return "uci_online_retail_ii"
    return "uploaded_data"


def artifact_path() -> Path:
    return Path(os.getenv("RETAILIQ_MODEL_PATH", str(DEFAULT_ARTIFACT)))


def db_path() -> Path:
    return Path(os.getenv("RETAILIQ_DB_PATH", str(DEFAULT_DB_PATH)))


def predict(request: PredictionRequest) -> PredictionResponse:
    selected_run: dict[str, object] | None = None
    if request.studio_run_id and request.studio_owner_id:
        loaded_studio_model = load_studio_artifact(request.studio_owner_id, request.studio_run_id, db_path())
        if loaded_studio_model is None or not loaded_studio_model[0]["is_active"]:
            raise HTTPException(status_code=404, detail="The selected saved model is unavailable.")
        selected_run, model = loaded_studio_model
    else:
        model = load_artifact(str(artifact_path().resolve()))
    if model is None:
        raise HTTPException(status_code=503, detail="Forecasting is temporarily unavailable. Please try again later.")
    known_store_ids = model.get("known_store_ids")
    if known_store_ids is not None and request.store_id not in known_store_ids:
        raise HTTPException(status_code=422, detail="This store isn't available for forecasting. Choose a store in the active dataset.")
    known_product_ids = model.get("known_product_ids")
    feature_defaults = model.get("feature_defaults", {})
    product_id = request.product_id or feature_defaults.get("product_id") or "all_products"
    category = request.category or feature_defaults.get("category") or "all_products"
    if known_product_ids is not None and product_id not in known_product_ids:
        raise HTTPException(status_code=422, detail="This product isn't available for the selected model.")
    product_categories = model.get("product_categories", {})
    allowed_categories = product_categories.get(product_id)
    if allowed_categories is not None and category not in allowed_categories:
        if request.category is None and len(allowed_categories) == 1:
            category = allowed_categories[0]
        else:
            raise HTTPException(status_code=422, detail="Choose a category that matches the selected product.")
    if request.lag_1 is None:
        required_lags = [lag for lag in ("lag_1", "lag_7") if lag in model.get("feature_columns", FEATURE_COLUMNS)]
        if required_lags:
            try:
                if selected_run is not None:
                    lag_1, lag_7 = read_studio_calendar_lags(
                        request.studio_owner_id, request.studio_run_id, request.store_id, product_id,
                        request.date, db_path(), required_lags,
                    )
                else:
                    lag_1, lag_7 = read_calendar_lags(
                        request.store_id, request.date, db_path(), product_id, required_lags,
                    )
            except MissingSalesHistoryError as error:
                logger.info("Forecast history unavailable for the requested date: %s", error)
                raise HTTPException(status_code=422, detail="There isn't enough saved sales history for this date. Choose another date or provide both previous-sales values.") from None
            except (sqlite3.Error, OSError):
                logger.exception("Could not read saved sales history for prediction")
                raise HTTPException(status_code=503, detail="Forecasting history is temporarily unavailable. Please try again later.") from None
        else:
            lag_1 = lag_7 = float("nan")
    else:
        lag_1, lag_7 = request.lag_1, request.lag_7
    row = feature_row(pd.Timestamp(request.date), request.store_id, lag_1, lag_7, product_id, category)
    try:
        feature_columns = model.get("feature_columns", FEATURE_COLUMNS)
        prediction = max(0.0, float(model["pipeline"].predict(pd.DataFrame([row], columns=feature_columns))[0]))
    except Exception:
        logger.exception("RetailIQ model prediction failed")
        raise HTTPException(status_code=503, detail="A forecast couldn't be created right now. Please try again later.") from None
    response = PredictionResponse(date=request.date, store_id=request.store_id,
        predicted_units=prediction, model_name=model["model_name"], data_source=public_data_source(model["data_source"]))
    try:
        save_prediction({"created_at": datetime.now(timezone.utc).isoformat(), "date": request.date.isoformat(),
            "store_id": request.store_id, "lag_1": lag_1, "lag_7": lag_7,
            "predicted_units": prediction, "model_name": model["model_name"]}, db_path())
    except (sqlite3.Error, OSError):
        logger.exception("Could not persist RetailIQ prediction")
        raise HTTPException(status_code=503, detail="Prediction could not be saved because local storage is unavailable.") from None
    return response


def health() -> dict[str, object]:
    model = load_artifact(str(artifact_path().resolve()))
    ready = model is not None
    return {"status": "ok" if ready else "degraded", "ready": ready, "model_loaded": ready}


def predict_endpoint(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


def metrics() -> dict[str, object]:
    model = load_artifact(str(artifact_path().resolve()))
    if model is None:
        raise HTTPException(status_code=503, detail="Model evaluation is temporarily unavailable. Please try again later.")
    return {"model_name": model["model_name"], "data_source": public_data_source(model["data_source"]),
            "metrics": model["metrics"]}


def create_app(environment: str | None = None) -> FastAPI:
    """Create an API with development docs or production-safe access settings."""
    mode = (environment or os.getenv("RETAILIQ_ENV", "development")).casefold()
    production = mode == "production"

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if not production:
            return
        expected = os.getenv("RETAILIQ_API_KEY")
        if not expected:
            logger.error("Production API key is not configured")
            raise HTTPException(status_code=503, detail="This service is temporarily unavailable.")
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Authentication is required.")

    application = FastAPI(
        title="RetailIQ", version="1.0.0", description="Retail demand forecasting service",
        debug=False,
        docs_url=None if production else "/docs",
        redoc_url=None if production else "/redoc",
        openapi_url=None if production else "/openapi.json",
    )
    application.add_api_route("/health", health, methods=["GET"])
    application.add_api_route("/predict", predict_endpoint, methods=["POST"],
                              response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
    application.add_api_route("/metrics", metrics, methods=["GET"], dependencies=[Depends(require_api_key)])
    return application


app = create_app()
