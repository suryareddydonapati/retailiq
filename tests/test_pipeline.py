from pathlib import Path

import pandas as pd
import pytest

from data.clean import clean_sales, transactions_to_daily_sales
from data.load import make_synthetic_sales
from features import build_features
from train import split_chronologically, train_and_evaluate


def test_schema_errors_are_clear():
    with pytest.raises(ValueError, match="missing required columns"):
        clean_sales(pd.DataFrame({"date": ["2024-01-01"]}))


def test_nulls_duplicates_and_outliers_have_documented_handling():
    source = pd.DataFrame([
        ["2024-01-01", "A", "P", "C", 5], ["2024-01-01", "A", "P", "C", 5],
        ["2024-01-01", "A", "P", "C", 9999], [None, "A", "P", "C", 3],
    ], columns=["date", "store_id", "product_id", "category", "units_sold"])
    result = clean_sales(source)
    assert len(result) == 1
    assert result.iloc[0].units_sold == 10004


def test_transaction_aggregation_excludes_cancellations_and_returns():
    raw = pd.DataFrame([
        ["100", "2024-01-01 10:00", 3, "UK"], ["C101", "2024-01-01 11:00", 9, "UK"],
        ["102", "2024-01-01 12:00", -2, "UK"], ["103", None, 5, "UK"],
    ], columns=["InvoiceNo", "InvoiceDate", "Quantity", "Country"])
    result = transactions_to_daily_sales(raw)
    assert len(result) == 1
    assert result.iloc[0].units_sold == 3


def test_features_use_only_past_targets():
    sales = make_synthetic_sales(days=20)
    features = build_features(sales)
    row = features[(features.store_id == "North") & (features.date == pd.Timestamp("2022-01-08"))].iloc[0]
    prior = sales[(sales.store_id == "North") & (sales.date == pd.Timestamp("2022-01-07"))].iloc[0]
    prior_week = sales[(sales.store_id == "North") & (sales.date == pd.Timestamp("2022-01-01"))].iloc[0]
    assert row.lag_1 == prior.units_sold
    assert row.lag_7 == prior_week.units_sold


def test_split_is_chronological_and_disjoint():
    frame = build_features(make_synthetic_sales(days=60))
    train, test, cutoff = split_chronologically(frame)
    assert train.date.max() < cutoff <= test.date.min()


def test_training_compares_models_on_identical_holdout_and_saves_artifacts(tmp_path):
    result = train_and_evaluate(make_synthetic_sales(days=100), "synthetic_test",
        tmp_path / "model.joblib", tmp_path / "retail.db", tmp_path / "plots")
    assert result["test_rows"] > 0
    assert set(result["metrics"]) == {"Naive lag_1", "KNeighborsRegressor", "RandomForestRegressor", "MLPRegressor"}
    assert (tmp_path / "model.joblib").exists()
    assert all(Path(path).exists() for path in result["plots"])
    assert all(value[metric] >= 0 for value in result["metrics"].values() for metric in ["mae", "rmse"])
