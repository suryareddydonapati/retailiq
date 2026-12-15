from datetime import date
import sqlite3

from fastapi.testclient import TestClient

import api
from data.db import connect
from data.load import make_synthetic_sales
from train import train_and_evaluate


def test_api_health_metrics_and_validated_prediction(tmp_path, monkeypatch):
    artifact = tmp_path / "model.joblib"
    database = tmp_path / "retail.db"
    train_and_evaluate(make_synthetic_sales(days=100), "synthetic_test", artifact, database, tmp_path / "plots")
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact))
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(database))
    client = TestClient(api.app)
    assert client.get("/health").json()["model_loaded"] is True
    metrics = client.get("/metrics").json()
    assert "Naive lag_1" in metrics["metrics"]
    prediction = client.post("/predict", json={"date": date(2022, 4, 1).isoformat(), "store_id": "North", "lag_1": 90, "lag_7": 92})
    assert prediction.status_code == 200
    assert prediction.json()["predicted_units"] >= 0
    assert prediction.json()["model_name"] == metrics["model_name"]
    unknown_store = client.post("/predict", json={
        "date": "2022-04-01", "store_id": "Atlantis", "lag_1": 90, "lag_7": 92,
    })
    assert unknown_store.status_code == 422
    assert "Choose a store in the active dataset" in unknown_store.json()["detail"]
    trimmed_store = client.post("/predict", json={
        "date": "2022-04-01", "store_id": " North ", "lag_1": 90, "lag_7": 92,
    })
    assert trimmed_store.status_code == 200
    blank_store = client.post("/predict", json={
        "date": "2022-04-01", "store_id": "   ", "lag_1": 90, "lag_7": 92,
    })
    assert blank_store.status_code == 422
    previous_day, previous_week = make_synthetic_sales(days=100).query("store_id == 'North'").set_index("date")["units_sold"].loc[["2022-04-09", "2022-04-03"]].tolist()
    history_prediction = client.post("/predict", json={"date": "2022-04-10", "store_id": "North"})
    assert history_prediction.status_code == 200
    with connect(database) as connection:
        saved_lags = connection.execute(
            "SELECT lag_1, lag_7 FROM predictions WHERE date = '2022-04-10' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert (saved_lags["lag_1"], saved_lags["lag_7"]) == (previous_day, previous_week)
    missing_history = client.post("/predict", json={"date": "2022-01-02", "store_id": "North"})
    assert missing_history.status_code == 422
    assert "There isn't enough saved sales history" in missing_history.json()["detail"]
    partial_override = client.post("/predict", json={
        "date": "2022-04-01", "store_id": "North", "lag_1": 90,
    })
    assert partial_override.status_code == 422
    invalid = client.post("/predict", json={"date": "2022-04-01", "store_id": "North", "lag_1": -1, "lag_7": 92})
    assert invalid.status_code == 422


def test_api_reports_missing_and_corrupt_artifacts_as_not_ready(tmp_path, monkeypatch):
    client = TestClient(api.app)
    missing = tmp_path / "missing.joblib"
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(missing))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "degraded", "ready": False, "model_loaded": False}
    response = client.post("/predict", json={"date": "2025-01-02", "store_id": "North", "lag_1": 1, "lag_7": 1})
    assert response.status_code == 503
    assert response.json()["detail"] == "Forecasting is temporarily unavailable. Please try again later."
    assert client.get("/metrics").status_code == 503

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_text("not a joblib artifact", encoding="utf-8")
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(corrupt))
    assert client.get("/health").json()["ready"] is False
    assert client.get("/metrics").status_code == 503


def test_prediction_storage_failure_has_stable_service_error(tmp_path, monkeypatch):
    artifact = tmp_path / "model.joblib"
    database = tmp_path / "retail.db"
    train_and_evaluate(make_synthetic_sales(days=100), "synthetic_test", artifact, database, tmp_path / "plots")
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact))
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(database))

    def fail_save(*args, **kwargs):
        raise sqlite3.OperationalError("private database details")

    monkeypatch.setattr(api, "save_prediction", fail_save)
    response = TestClient(api.app).post("/predict", json={
        "date": "2022-04-01", "store_id": "North", "lag_1": 90, "lag_7": 92,
    })
    assert response.status_code == 503
    assert response.json()["detail"] == "Prediction could not be saved because local storage is unavailable."
    assert "private database details" not in response.text
