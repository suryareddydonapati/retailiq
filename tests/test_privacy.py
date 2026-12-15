"""Regression tests for consumer UI and API information boundaries."""

import joblib
from fastapi.testclient import TestClient

import api


class ConstantPredictor:
    def predict(self, frame):
        return [7.0]


def test_production_api_disables_open_docs_and_requires_server_key(tmp_path, monkeypatch):
    artifact_path = tmp_path / "model.joblib"
    joblib.dump({
        "pipeline": ConstantPredictor(), "model_name": "RetailModel", "data_source": "normalized_sales_schema:/secret/path/customer.csv",
        "metrics": {"Naive lag_1": {"mae": 2.0, "rmse": 3.0}},
        "training_cutoff": "2025-01-01", "train_rows": 900, "test_rows": 100,
    }, artifact_path)
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact_path))
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "retail.sqlite"))
    monkeypatch.setenv("RETAILIQ_ENV", "production")
    monkeypatch.setenv("RETAILIQ_API_KEY", "test-server-only-key")
    client = TestClient(api.create_app())

    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    health = client.get("/health").json()
    assert health == {"status": "ok", "ready": True, "model_loaded": True}

    assert client.get("/metrics").status_code == 401
    metrics = client.get("/metrics", headers={"X-API-Key": "test-server-only-key"})
    assert metrics.status_code == 200
    assert metrics.json() == {
        "model_name": "RetailModel", "data_source": "uploaded_data",
        "metrics": {"Naive lag_1": {"mae": 2.0, "rmse": 3.0}},
    }
    assert "customer.csv" not in metrics.text
    assert "/secret/path" not in metrics.text
    assert client.post("/predict", json={
        "date": "2025-01-02", "store_id": "S1", "lag_1": 1, "lag_7": 2,
    }).status_code == 401
    forecast = client.post("/predict", headers={"X-API-Key": "test-server-only-key"}, json={
        "date": "2025-01-02", "store_id": "S1", "lag_1": 1, "lag_7": 2,
    })
    assert forecast.status_code == 200
    assert forecast.json()["data_source"] == "uploaded_data"
    assert "customer.csv" not in forecast.text
    assert "test-server-only-key" not in forecast.text


def test_production_api_without_configured_key_fails_closed(monkeypatch):
    monkeypatch.setenv("RETAILIQ_ENV", "production")
    monkeypatch.delenv("RETAILIQ_API_KEY", raising=False)
    client = TestClient(api.create_app())
    response = client.get("/metrics")
    assert response.status_code == 503
    assert response.json() == {"detail": "This service is temporarily unavailable."}


def test_consumer_dashboard_contains_no_debug_panels_or_raw_json_rendering():
    from streamlit.testing.v1 import AppTest

    source = open("dashboard.py", encoding="utf-8").read()
    assert "st.json(" not in source
    assert "Developer details" not in source
    assert "model_path" not in source
    assert "README.md" not in source
    streamlit_config = open(".streamlit/config.toml", encoding="utf-8").read()
    assert 'showErrorDetails = "none"' in streamlit_config

    app = AppTest.from_file("dashboard.py", default_timeout=30).run()
    assert not app.exception
    assert all("Developer details" not in item.value for item in app.caption)
    for page_name in ("Data Quality", "ML Studio", "ML Evaluation", "Demand Forecasting", "Dataset Manager"):
        page = app.radio[0].set_value(page_name).run()
        assert not page.exception
        assert all("Developer details" not in item.value for item in page.caption)
        assert all("Traceback" not in item.value for item in page.get("exception"))
