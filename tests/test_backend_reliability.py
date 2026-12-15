"""Regression tests for the V1.5 backend reliability exercises."""

import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
import data.db as database_module
from data.clean import clean_sales, transactions_to_daily_sales
from data.db import MissingSalesHistoryError, connect, read_calendar_lags, save_model_run, save_sales
from data.load import make_synthetic_sales
from train import source_label_for_file, train_and_evaluate


def test_normalized_file_provenance_does_not_claim_uci(tmp_path, monkeypatch):
    csv_path = tmp_path / "uploaded_retail.csv"
    make_synthetic_sales(days=100).to_csv(csv_path, index=False)
    source = source_label_for_file(csv_path)
    assert source == "normalized_sales_schema:uploaded_retail.csv"
    artifact_path, db_path = tmp_path / "model.joblib", tmp_path / "store.sqlite"
    result = train_and_evaluate(make_synthetic_sales(days=100), source, artifact_path, db_path, tmp_path / "plots")
    artifact = joblib.load(artifact_path)
    assert all(Path(path).parent == tmp_path / "plots" / artifact["run_id"] for path in artifact["plot_paths"].values())
    assert all(Path(path).is_file() for path in artifact["plot_paths"].values())
    with sqlite3.connect(db_path) as connection:
        database_source = connection.execute("SELECT data_source FROM model_runs ORDER BY id DESC LIMIT 1").fetchone()[0]
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact_path))
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(db_path))
    api_metrics = TestClient(api.app).get("/metrics").json()
    assert result["data_source"] == artifact["data_source"] == database_source == source
    assert api_metrics["data_source"] == "uploaded_data"
    assert "uploaded_retail.csv" not in str(api_metrics)


def test_transaction_panel_has_exactly_one_calendar_expansion():
    raw = pd.DataFrame({
        "InvoiceNo": ["1", "2", "3"],
        "InvoiceDate": ["2025-01-01", "2025-01-03", "2025-01-02"],
        "Quantity": [2, 4, 5],
        "Country": ["A", "A", "B"],
    })
    daily = transactions_to_daily_sales(raw)
    assert len(daily) == 6
    assert daily.groupby("store_id")["date"].nunique().to_dict() == {"A": 3, "B": 3}
    assert daily.loc[(daily["store_id"] == "A") & (daily["date"] == "2025-01-02"), "units_sold"].item() == 0
    assert daily["units_sold"].sum() == 11


def test_calendar_lag_lookup_uses_exact_dates_and_reports_gaps(tmp_path):
    sales = make_synthetic_sales(days=10)
    database = tmp_path / "lags.sqlite"
    save_sales(sales, database)
    expected = sales[(sales["store_id"] == "North") & sales["date"].isin(pd.to_datetime(["2022-01-09", "2022-01-03"]))]
    lag_1, lag_7 = read_calendar_lags("North", pd.Timestamp("2022-01-10").date(), database)
    assert lag_1 == expected.loc[expected["date"] == "2022-01-09", "units_sold"].item()
    assert lag_7 == expected.loc[expected["date"] == "2022-01-03", "units_sold"].item()
    with pytest.raises(MissingSalesHistoryError, match="No stored sales history"):
        read_calendar_lags("North", pd.Timestamp("2022-01-02").date(), database)


def test_optimizer_documentation_matches_configured_lbfgs():
    readme = open("README.md", encoding="utf-8").read().casefold()
    source = open("train.py", encoding="utf-8").read().casefold()
    assert 'solver="lbfgs"' in source
    assert "l-bfgs" in readme
    assert "what role does adam play" not in readme


def test_failed_training_keeps_previous_sales_runs_and_artifact(tmp_path):
    database, artifact = tmp_path / "store.sqlite", tmp_path / "model.joblib"
    previous = make_synthetic_sales(days=100)
    save_sales(previous, database)
    save_model_run({
        "created_at": "2025-01-01T00:00:00+00:00", "model_name": "Previous",
        "data_source": "previous", "train_rows": 10, "test_rows": 3,
        "metrics": {}, "artifact_path": str(artifact),
    }, database)
    artifact.write_bytes(b"previous artifact contents")
    before_hash = artifact.read_bytes()
    with connect(database) as connection:
        before_sales = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        before_runs = connection.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0]

    with pytest.raises(ValueError, match="At least 5 distinct feature dates"):
        train_and_evaluate(make_synthetic_sales(days=10), "too_short", artifact, database, tmp_path / "plots")

    with connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == before_sales
        assert connection.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0] == before_runs
    assert artifact.read_bytes() == before_hash


def test_commit_failure_rolls_back_database_and_restores_artifact(tmp_path, monkeypatch):
    database, artifact = tmp_path / "store.sqlite", tmp_path / "model.joblib"
    previous = make_synthetic_sales(days=100)
    save_sales(previous, database)
    save_model_run({
        "created_at": "2025-01-01T00:00:00+00:00", "model_name": "Previous",
        "data_source": "previous", "train_rows": 10, "test_rows": 3,
        "metrics": {}, "artifact_path": str(artifact),
    }, database)
    artifact.write_bytes(b"previous artifact contents")
    old_artifact = artifact.read_bytes()
    with connect(database) as connection:
        before_sales = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        before_runs = connection.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0]

    def fail_insert(connection, record):
        raise sqlite3.OperationalError("forced insert failure")

    monkeypatch.setattr(database_module, "insert_model_run", fail_insert)
    with pytest.raises(sqlite3.OperationalError, match="forced insert failure"):
        train_and_evaluate(make_synthetic_sales(days=100), "commit_failure", artifact, database, tmp_path / "plots")

    with connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == before_sales
        assert connection.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0] == before_runs
    assert artifact.read_bytes() == old_artifact


def test_each_training_run_keeps_its_own_charts(tmp_path):
    first = train_and_evaluate(make_synthetic_sales(days=100), "first", tmp_path / "one.joblib", tmp_path / "one.sqlite", tmp_path / "shared")
    second = train_and_evaluate(make_synthetic_sales(days=100), "second", tmp_path / "two.joblib", tmp_path / "two.sqlite", tmp_path / "shared")
    first_artifact, second_artifact = joblib.load(tmp_path / "one.joblib"), joblib.load(tmp_path / "two.joblib")
    assert first_artifact["run_id"] != second_artifact["run_id"]
    assert first_artifact["plot_paths"]["model_comparison"] != second_artifact["plot_paths"]["model_comparison"]
    assert Path(first_artifact["plot_paths"]["model_comparison"]).is_file()
    assert Path(second_artifact["plot_paths"]["model_comparison"]).is_file()


def test_direct_training_cleans_series_before_persistence(tmp_path):
    raw = make_synthetic_sales(days=100)
    duplicate_date, duplicate_store = raw.iloc[0]["date"], raw.iloc[0]["store_id"]
    duplicate_product, duplicate_category = raw.iloc[0]["product_id"], raw.iloc[0]["category"]
    duplicate_key = raw.iloc[0].copy()
    duplicate_key["units_sold"] = 3.0
    raw = pd.concat([raw, duplicate_key.to_frame().T], ignore_index=True)
    canonical = clean_sales(raw)
    database = tmp_path / "cleaned.sqlite"
    train_and_evaluate(raw, "direct_caller", tmp_path / "model.joblib", database, tmp_path / "plots")
    expected = canonical.loc[
        (canonical["date"] == duplicate_date) & (canonical["store_id"] == duplicate_store)
        & (canonical["product_id"] == duplicate_product) & (canonical["category"] == duplicate_category)
    ].iloc[0]
    with connect(database) as connection:
        rows = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        persisted = connection.execute(
            "SELECT units_sold FROM sales WHERE date = ? AND store_id = ? AND product_id = ? AND category = ?",
            (expected["date"].strftime("%Y-%m-%d"), expected["store_id"], expected["product_id"], expected["category"]),
        ).fetchone()[0]
    assert rows == len(canonical)
    assert persisted == expected["units_sold"]
