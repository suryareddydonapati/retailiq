"""Dynamic ML Studio validation, registry, activation, and API integration tests."""

import pandas as pd
import pytest
import sqlite3
from fastapi.testclient import TestClient

import api
import ml_studio
from data.db import get_active_studio_run, get_studio_run, list_studio_runs
from data.load import make_synthetic_sales
from features import build_features
from train import build_model_candidates
from ml_studio import activate_studio_model, load_studio_artifact, train_studio_run, validate_training_readiness


@pytest.fixture
def studio_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_studio, "STUDIO_ARTIFACT_ROOT", tmp_path / "studio-artifacts")
    monkeypatch.setattr(ml_studio, "STUDIO_OUTPUT_ROOT", tmp_path / "studio-plots")
    return tmp_path / "registry.sqlite", tmp_path


def test_dynamic_feature_lags_keep_only_observations_needed_by_selection():
    sales = make_synthetic_sales(days=20)
    both_lags = build_features(sales)
    lag_one_only = build_features(sales, required_lags=["lag_1"])
    assert len(lag_one_only) > len(both_lags)
    assert lag_one_only["lag_7"].isna().any()


def test_candidate_hyperparameters_enforce_safe_limits():
    with pytest.raises(ValueError, match="supported forecasting candidates"):
        build_model_candidates([])
    with pytest.raises(ValueError, match="between 1 and 50"):
        build_model_candidates(["KNeighborsRegressor"], {"KNeighborsRegressor": {"n_neighbors": 51}})
    with pytest.raises(ValueError, match="between 20 and 300"):
        build_model_candidates(["RandomForestRegressor"], {"RandomForestRegressor": {"n_estimators": 1000}})
    with pytest.raises(ValueError, match="between 100 and 1000"):
        build_model_candidates(["MLPRegressor"], {"MLPRegressor": {"max_iter": 50}})


def test_studio_rejects_path_like_session_owner_ids(studio_paths):
    database, _ = studio_paths
    with pytest.raises(ValueError, match="session is invalid"):
        train_studio_run(
            pd.DataFrame(), owner_id="../../outside", dataset_name="Bad owner", data_source="uploaded_data",
            candidate_models=["Naive lag_1"], model_configuration={}, feature_columns=["lag_1"],
            db_path=database,
        )


def test_readiness_rejects_sparse_history_and_baseline_without_lag_one():
    sparse = make_synthetic_sales(days=18)
    with pytest.raises(ValueError, match="at least 20 are required"):
        validate_training_readiness(sparse, ["lag_1", "lag_7"], ["Naive lag_1"], {})
    with pytest.raises(ValueError, match="Include Recent sales"):
        validate_training_readiness(
            make_synthetic_sales(days=80), ["lag_7"], ["Naive lag_1"], {},
        )


def test_training_registry_activation_and_api_predictions_are_session_scoped(studio_paths, monkeypatch):
    database, root = studio_paths
    owner_one, owner_two = "a" * 32, "b" * 32
    sales = make_synthetic_sales(days=100)
    config = {"RandomForestRegressor": {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 1}}
    trained = train_studio_run(
        sales, owner_id=owner_one, dataset_name="Forecasting Demo", data_source="synthetic_demo",
        candidate_models=["Naive lag_1", "RandomForestRegressor"], model_configuration=config,
        feature_columns=["lag_1", "lag_7", "store_id"], db_path=database,
    )
    assert set(trained["metrics"]) == {"Naive lag_1", "RandomForestRegressor"}
    assert trained["model_name"] in trained["selection_metrics"]
    assert trained["readiness"]["holdout_rows"] > 0
    assert trained["model_configuration"]["RandomForestRegressor"]["n_estimators"] == 20
    assert len(list_studio_runs(owner_one, database)) == 1
    assert list_studio_runs(owner_two, database) == []
    assert get_studio_run(owner_two, trained["run_id"], database) is None

    activated = activate_studio_model(owner_one, trained["run_id"], database)
    assert activated["run_id"] == trained["run_id"]
    assert get_active_studio_run(owner_one, database)["run_id"] == trained["run_id"]
    assert get_active_studio_run(owner_two, database) is None
    assert load_studio_artifact(owner_one, trained["run_id"], database) is not None
    assert load_studio_artifact(owner_two, trained["run_id"], database) is None
    assert not (root / "no-global-model.joblib").exists()

    monkeypatch.setenv("RETAILIQ_DB_PATH", str(database))
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(root / "no-global-model.joblib"))
    client = TestClient(api.app)
    next_date = (sales["date"].max() + pd.Timedelta(days=1)).date().isoformat()
    payload = {
        "date": next_date, "store_id": "North", "product_id": "all_products", "category": "general",
        "studio_run_id": trained["run_id"], "studio_owner_id": owner_one,
    }
    success = client.post("/predict", json=payload)
    assert success.status_code == 200
    assert success.json()["model_name"] == trained["model_name"]
    cross_session = client.post("/predict", json={**payload, "studio_owner_id": owner_two})
    assert cross_session.status_code == 404

    from streamlit.testing.v1 import AppTest

    app_state = AppTest.from_file("dashboard.py", default_timeout=30).run()
    app_state.session_state["retailiq_studio_owner_id"] = owner_one
    studio_page = app_state.radio[0].set_value("ML Studio").run()
    assert not studio_page.exception
    assert studio_page.get("plotly_chart")
    assert any("Your model registry and training history" in item.value for item in studio_page.subheader)


def test_studio_supports_product_specific_api_history(studio_paths, monkeypatch):
    database, root = studio_paths
    dates = pd.date_range("2025-01-01", periods=100)
    sales = pd.DataFrame([
        {"date": date, "store_id": "S1", "product_id": product, "category": category,
         "units_sold": float(5 + index % 4)}
        for product, category in (("P1", "Food"), ("P2", "Home"))
        for index, date in enumerate(dates)
    ])
    run = train_studio_run(
        sales, owner_id="c" * 32, dataset_name="Two product demo", data_source="uploaded_data",
        candidate_models=["Naive lag_1"], model_configuration={}, feature_columns=["lag_1", "product_id"],
        db_path=database,
    )
    activate_studio_model("c" * 32, run["run_id"], database)
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(database))
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(root / "no-global-model.joblib"))
    client = TestClient(api.app)
    forecast_date = (dates[-1] + pd.Timedelta(days=1)).date().isoformat()
    missing_product = client.post("/predict", json={
        "date": forecast_date, "store_id": "S1", "studio_run_id": run["run_id"],
        "studio_owner_id": "c" * 32,
    })
    assert missing_product.status_code == 422
    assert client.post("/predict", json={
        "date": forecast_date, "store_id": "S1", "product_id": "P1",
        "studio_run_id": run["run_id"], "studio_owner_id": "c" * 32,
    }).status_code == 200


def test_failed_registry_write_removes_staged_studio_model(studio_paths, monkeypatch):
    database, _ = studio_paths
    owner_id = "d" * 32

    def fail_registration(*args, **kwargs):
        raise sqlite3.OperationalError("forced registry failure")

    monkeypatch.setattr(ml_studio, "save_studio_run", fail_registration)
    with pytest.raises(sqlite3.OperationalError, match="forced registry failure"):
        train_studio_run(
            make_synthetic_sales(days=80), owner_id=owner_id, dataset_name="Failure case",
            data_source="synthetic_demo", candidate_models=["Naive lag_1"],
            model_configuration={}, feature_columns=["lag_1"], db_path=database,
        )
    assert not list((ml_studio.STUDIO_ARTIFACT_ROOT / owner_id).glob("*.joblib"))
    assert list_studio_runs(owner_id, database) == []


def test_activation_rejects_dataset_snapshot_drift(studio_paths):
    database, _ = studio_paths
    owner_id = "e" * 32
    run = train_studio_run(
        make_synthetic_sales(days=80), owner_id=owner_id, dataset_name="Snapshot check",
        data_source="synthetic_demo", candidate_models=["Naive lag_1"],
        model_configuration={}, feature_columns=["lag_1"], db_path=database,
    )
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE studio_run_sales SET units_sold = units_sold + 1 WHERE run_id = ?", (run["run_id"],))
    with pytest.raises(ValueError, match="no longer matches"):
        activate_studio_model(owner_id, run["run_id"], database)
    assert get_active_studio_run(owner_id, database) is None


def test_studio_dashboard_page_renders_without_developer_details():
    from streamlit.testing.v1 import AppTest

    app_state = AppTest.from_file("dashboard.py", default_timeout=30).run()
    page = app_state.radio[0].set_value("ML Studio").run()
    assert not page.exception
    assert any("Map fields and validate readiness" in item.value for item in page.subheader)
    page = next(button for button in page.button if button.label == "Validate dataset").click().run()
    assert not page.exception
    assert any("Models to compare" in item.label for item in page.multiselect)
    assert all("Developer details" not in item.value for item in page.caption)
