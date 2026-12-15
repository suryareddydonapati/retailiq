"""CSV exports built only from selected data and verified model outputs."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


def dataframe_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def analytics_summary(
    metrics: Mapping[str, object], *, dataset_name: str, row_count: int,
) -> pd.DataFrame:
    return pd.DataFrame([
        {"dataset": dataset_name, "filtered_rows": row_count, "metric": name,
         "value": value, "status": metrics.get("metric_status", {}).get(name, "unavailable")}
        for name, value in metrics.items() if name != "metric_status"
    ])


def model_comparison(
    metrics: Mapping[str, Mapping[str, float]],
    validation_metrics: Mapping[str, Mapping[str, float]] | None = None,
    baseline_improvement: Mapping[str, float | None] | None = None,
    training_duration: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    validation_metrics = validation_metrics or {}
    baseline_improvement = baseline_improvement or {}
    training_duration = training_duration or {}
    rows = []
    for name, holdout in metrics.items():
        validation = validation_metrics.get(name, {})
        duration = training_duration.get(name, {})
        rows.append({
            "model": name,
            "validation_mae": validation.get("mae"),
            "validation_rmse": validation.get("rmse"),
            "holdout_mae": holdout.get("mae"),
            "holdout_rmse": holdout.get("rmse"),
            "improvement_vs_naive_percent": baseline_improvement.get(name),
            "fit_seconds": duration.get("total_fit_seconds"),
        })
    return pd.DataFrame(rows)


def prediction_report(result: Mapping[str, object], request: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame([{
        "forecast_date": request.get("date"),
        "forecast_series": request.get("store_id"),
        "product": request.get("product_id"),
        "category": request.get("category"),
        "predicted_units": result.get("predicted_units"),
        "model": result.get("model_name"),
        "data_source": result.get("data_source"),
    }])
