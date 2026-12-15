"""Regression case for selecting the lag baseline when it scores best."""

import pandas as pd
import joblib
from fastapi.testclient import TestClient

import api
from data.load import make_synthetic_sales
from train import train_and_evaluate


def test_baseline_wins_and_is_selected_for_a_new_constant_series(tmp_path, monkeypatch):
    dates = pd.date_range("2024-01-01", periods=125, freq="D")
    rows = [
        {"date": date, "store_id": "Known", "product_id": "P", "category": "C", "units_sold": 10.0}
        for date in dates
    ]
    # This store first appears after the training cutoff. Lag 1 predicts its
    # constant 100-unit demand exactly, while learned models only saw 10 units.
    rows.extend(
        {"date": date, "store_id": "New", "product_id": "P", "category": "C", "units_sold": 100.0}
        for date in dates[100:]
    )

    result = train_and_evaluate(
        pd.DataFrame(rows),
        data_source="baseline_bug_repro",
        artifact_path=tmp_path / "model.joblib",
        db_path=tmp_path / "retail.sqlite",
        out_dir=tmp_path / "outputs",
    )

    ml_maes = [
        values["mae"] for name, values in result["metrics"].items()
        if name != "Naive lag_1"
    ]
    assert result["metrics"]["Naive lag_1"]["mae"] == 0
    assert result["metrics"]["Naive lag_1"]["mae"] < min(ml_maes)
    assert result["model_name"] == "Naive lag_1"
    artifact_path = tmp_path / "model.joblib"
    artifact = joblib.load(artifact_path)
    assert artifact["model_name"] == "Naive lag_1"
    assert artifact["pipeline"].predict(pd.DataFrame({"lag_1": [100.0]}))[0] == 100.0

    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact_path))
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "retail.sqlite"))
    response = TestClient(api.app).post("/predict", json={
        "date": dates[-1].date().isoformat(), "store_id": "Known", "lag_1": 100, "lag_7": 100,
    })
    assert response.status_code == 200
    assert response.json()["model_name"] == "Naive lag_1"
    assert response.json()["predicted_units"] == 100


def test_ml_estimator_can_win_selection_serialize_and_predict(tmp_path, monkeypatch):
    artifact_path = tmp_path / "ml-model.joblib"
    result = train_and_evaluate(
        make_synthetic_sales(days=100),
        data_source="synthetic_ml_win",
        artifact_path=artifact_path,
        db_path=tmp_path / "ml.sqlite",
        out_dir=tmp_path / "ml-outputs",
    )
    validation_winner = min(result["selection_metrics"], key=lambda name: result["selection_metrics"][name]["mae"])
    assert validation_winner != "Naive lag_1"
    assert result["model_name"] == validation_winner
    artifact = joblib.load(artifact_path)
    assert artifact["model_name"] == validation_winner
    assert artifact["plot_paths"]["holdout_predictions"]

    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact_path))
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "ml.sqlite"))
    response = TestClient(api.app).post("/predict", json={
        "date": "2024-01-01", "store_id": "North", "lag_1": 90, "lag_7": 92,
    })
    assert response.status_code == 200
    assert response.json()["model_name"] == validation_winner
    assert response.json()["predicted_units"] >= 0
