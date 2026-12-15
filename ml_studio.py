"""Session-scoped model training, registry, and activation services."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from data.clean import clean_sales
from data.db import (DEFAULT_DB_PATH, activate_studio_run, get_studio_run,
                     get_studio_run_sales, list_studio_runs, save_studio_run)
from features import FEATURE_COLUMNS, build_features
from train import OUTPUTS_DIR, build_model_candidates, split_train_validation_holdout, train_and_evaluate

ROOT = Path(__file__).resolve().parent
STUDIO_ARTIFACT_ROOT = ROOT / "artifacts" / "studio"
STUDIO_OUTPUT_ROOT = OUTPUTS_DIR / "studio"
MAX_STUDIO_ROWS = 50_000
MAX_CATEGORICAL_LEVELS = 100
logger = logging.getLogger(__name__)


def _valid_owner_id(owner_id: str) -> bool:
    return isinstance(owner_id, str) and owner_id.isalnum() and 16 <= len(owner_id) <= 80


def fingerprint_sales(frame: pd.DataFrame) -> str:
    """Create a stable fingerprint from canonical normalized sales rows."""
    cleaned = clean_sales(frame)
    # SQLite stores units_sold as REAL, so canonicalize integer source columns
    # to float before hashing to keep a registered snapshot verifiable.
    cleaned["units_sold"] = cleaned["units_sold"].astype(float)
    hashes = pd.util.hash_pandas_object(cleaned, index=False).to_numpy().tobytes()
    return hashlib.sha256(hashes).hexdigest()


def validate_training_readiness(
    sales: pd.DataFrame, feature_columns: list[str], candidate_models: list[str],
    model_configuration: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Validate normalized data, selected features, split dates, and safe model settings."""
    cleaned = clean_sales(sales)
    if len(cleaned) > MAX_STUDIO_ROWS:
        raise ValueError("This dataset is too large for the current Studio training limit of 50,000 daily rows.")
    if cleaned.duplicated(["date", "store_id", "product_id"]).any():
        raise ValueError("A store-product-date has multiple categories. Resolve that category mapping before forecasting.")
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Choose at least one unique forecasting feature.")
    if set(feature_columns) - set(FEATURE_COLUMNS):
        raise ValueError("One or more selected forecasting features are unsupported.")
    for column in ("store_id", "product_id", "category"):
        if column in feature_columns and cleaned[column].nunique(dropna=True) > MAX_CATEGORICAL_LEVELS:
            raise ValueError(f"The selected {column.replace('_', ' ')} feature has more than 100 distinct values.")
    if "Naive lag_1" in candidate_models and "lag_1" not in feature_columns:
        raise ValueError("Include Recent sales (lag 1) when comparing the naive baseline.")
    required_lags = [lag for lag in ("lag_1", "lag_7") if lag in feature_columns]
    featured = build_features(cleaned, required_lags=required_lags)
    dates = int(featured["date"].nunique())
    if dates < 20:
        raise ValueError(f"This dataset has {dates} usable dates after the selected features; at least 20 are required.")
    train, validation, holdout, validation_cutoff, holdout_cutoff = split_train_validation_holdout(featured)
    build_model_candidates(candidate_models, model_configuration, training_rows=len(train))
    return {
        "uploaded_rows": len(sales), "clean_daily_rows": len(cleaned),
        "feature_rows": len(featured), "feature_dates": dates,
        "training_rows": len(train), "validation_rows": len(validation), "holdout_rows": len(holdout),
        "validation_start": validation_cutoff.strftime("%Y-%m-%d"),
        "holdout_start": holdout_cutoff.strftime("%Y-%m-%d"), "forecast_ready": True,
    }


def train_studio_run(
    sales: pd.DataFrame, *, owner_id: str, dataset_name: str, data_source: str,
    candidate_models: list[str], model_configuration: dict[str, dict[str, object]],
    feature_columns: list[str], db_path: str | Path = DEFAULT_DB_PATH,
    dataset_metadata: dict[str, object] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """Train a run into a private registry path without replacing the shared model."""
    if not _valid_owner_id(owner_id):
        raise ValueError("The current Studio session is invalid. Refresh and try again.")
    if len(sales) > MAX_STUDIO_ROWS:
        raise ValueError("This dataset is too large for the current Studio training limit of 50,000 daily rows.")
    cleaned = clean_sales(sales)
    readiness = validate_training_readiness(cleaned, feature_columns, candidate_models, model_configuration)
    dataset_fingerprint = fingerprint_sales(cleaned)
    run_id = uuid.uuid4().hex
    artifact_path = STUDIO_ARTIFACT_ROOT / owner_id / f"{run_id}.joblib"
    output_dir = STUDIO_OUTPUT_ROOT / owner_id
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="retailiq-studio-") as temp_dir:
            temporary_db = Path(temp_dir) / "training.sqlite"
            result = train_and_evaluate(
                cleaned, data_source, artifact_path, temporary_db, output_dir,
                candidate_models=candidate_models, model_configuration=model_configuration,
                feature_columns=feature_columns,
                dataset_metadata={
                    **(dataset_metadata or {}), "dataset_name": dataset_name,
                    "dataset_fingerprint": dataset_fingerprint,
                },
                run_id=run_id,
                progress_callback=progress_callback,
            )
        effective_artifact = joblib.load(artifact_path)
        record = {
            "run_id": run_id, "created_at": effective_artifact["trained_at"],
            "dataset_name": dataset_name, "dataset_fingerprint": dataset_fingerprint,
            "model_name": result["model_name"], "candidate_models": result["candidate_models"],
            "model_configuration": result["model_configuration"], "feature_columns": result["feature_columns"],
            "validation_metrics": result["selection_metrics"], "metrics": result["metrics"],
            "training_duration": result["training_duration"],
            "baseline_improvement_pct": result["baseline_improvement_pct"],
            "residual_summary": result["residual_summary"],
            "training_diagnostics": result["training_diagnostics"],
            "artifact_path": str(artifact_path.resolve()),
        }
        save_studio_run(owner_id, record, cleaned, db_path)
        return {**result, "dataset_name": dataset_name, "dataset_fingerprint": dataset_fingerprint,
                "readiness": readiness}
    except Exception:
        artifact_path.unlink(missing_ok=True)
        shutil.rmtree(output_dir / run_id, ignore_errors=True)
        raise


def _private_run(owner_id: str, run_id: str, db_path: str | Path) -> dict[str, object] | None:
    if not _valid_owner_id(owner_id):
        return None
    return get_studio_run(owner_id, run_id, db_path)


def load_studio_artifact(
    owner_id: str, run_id: str, db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[dict[str, object], dict[str, object]] | None:
    """Load only an artifact registered to the caller's opaque session identity."""
    record = _private_run(owner_id, run_id, db_path)
    if record is None:
        return None
    root = (STUDIO_ARTIFACT_ROOT / owner_id).resolve()
    path = Path(str(record["artifact_path"])).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    try:
        artifact = joblib.load(path)
    except Exception:
        logger.exception("Could not load a registered RetailIQ model artifact")
        return None
    if not isinstance(artifact, dict) or artifact.get("run_id") != run_id:
        return None
    if artifact.get("model_name") != record["model_name"]:
        return None
    if set(artifact.get("feature_columns", [])) - set(FEATURE_COLUMNS):
        return None
    if not callable(getattr(artifact.get("pipeline"), "predict", None)):
        return None
    metadata = artifact.get("dataset_metadata", {})
    if metadata.get("dataset_fingerprint") != record["dataset_fingerprint"]:
        return None
    return record, artifact


def activate_studio_model(
    owner_id: str, run_id: str, db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    """Verify artifact/data compatibility, then activate this owner's selected run."""
    loaded = load_studio_artifact(owner_id, run_id, db_path)
    if loaded is None:
        raise ValueError("This saved model is unavailable or is not compatible with its training data.")
    record, artifact = loaded
    snapshot = get_studio_run_sales(owner_id, run_id, db_path)
    if snapshot is None or fingerprint_sales(snapshot) != record["dataset_fingerprint"]:
        raise ValueError("The saved model no longer matches its registered training dataset.")
    if not np.isfinite([value for metrics in artifact["metrics"].values()
                        for value in (metrics["mae"], metrics["rmse"])]).all():
        raise ValueError("This saved model contains incomplete evaluation results and cannot be activated.")
    activate_studio_run(owner_id, run_id, db_path)
    return record


def studio_history(owner_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, object]]:
    """Return only the current session's saved run summaries."""
    if not _valid_owner_id(owner_id):
        return []
    return list_studio_runs(owner_id, db_path)
