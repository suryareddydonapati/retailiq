"""Train and API-check the bundled UCI Online Retail II daily benchmark."""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi.testclient import TestClient

import api
from ml_studio import activate_studio_model, train_studio_run

DATA_DIR = ROOT / "data" / "real_world"
REGISTRY_PATH = ROOT / "data" / "raw" / "uci_online_retail_ii_benchmark.sqlite"
FEATURE_COLUMNS = [
    "lag_1", "lag_7", "day_of_week_sin", "day_of_week_cos",
    "day_of_year_sin", "day_of_year_cos",
]


def main() -> None:
    sales = pd.read_csv(DATA_DIR / "online_retail_ii_daily.csv", parse_dates=["date"])
    quality = json.loads((DATA_DIR / "online_retail_ii_quality.json").read_text(encoding="utf-8"))
    owner_id = "uciOnlineRetailII" + uuid.uuid4().hex[:16]
    result = train_studio_run(
        sales, owner_id=owner_id, dataset_name="UCI Online Retail II",
        data_source="uci_online_retail_ii",
        candidate_models=["Naive lag_1", "KNeighborsRegressor", "RandomForestRegressor", "MLPRegressor"],
        model_configuration={"MLPRegressor": {"max_iter": 1000}},
        feature_columns=FEATURE_COLUMNS, db_path=REGISTRY_PATH,
        dataset_metadata=quality,
    )
    record = activate_studio_model(owner_id, result["run_id"], REGISTRY_PATH)
    os.environ["RETAILIQ_DB_PATH"] = str(REGISTRY_PATH)
    os.environ["RETAILIQ_MODEL_PATH"] = str(ROOT / "artifacts" / "missing-global-model.joblib")
    forecast_date = (sales["date"].max() + pd.Timedelta(days=1)).date().isoformat()
    response = TestClient(api.app).post("/predict", json={
        "date": forecast_date,
        "store_id": "uci_online_retail_ii_all_countries",
        "product_id": "all_products",
        "category": "all_products",
        "studio_run_id": result["run_id"],
        "studio_owner_id": owner_id,
    })
    response.raise_for_status()
    residual_output = DATA_DIR / "online_retail_ii_holdout_residuals.csv"
    shutil.copyfile(result["residual_data_path"], residual_output)
    summary = {
        key: result[key] for key in (
            "data_source", "model_name", "candidate_models", "model_configuration",
            "validation_cutoff", "training_cutoff", "train_rows", "validation_rows", "test_rows",
            "metrics", "selection_metrics", "baseline_improvement_pct", "training_duration",
            "residual_summary", "training_diagnostics", "readiness",
        )
    }
    summary.update({
        "activation_verified": record["run_id"] == result["run_id"],
        "api_prediction_status": response.status_code,
        "api_prediction": response.json(),
        "dataset_quality": quality,
        "residual_data_path": "data/real_world/online_retail_ii_holdout_residuals.csv",
    })
    (DATA_DIR / "online_retail_ii_evaluation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
