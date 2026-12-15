"""Leakage-safe, deterministic features known at prediction time."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["lag_1", "lag_7", "day_of_week_sin", "day_of_week_cos", "day_of_year_sin", "day_of_year_cos"]
CATEGORICAL_FEATURES = ["store_id", "product_id", "category"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURE_GROUPS: dict[str, list[str]] = {
    "Recent sales (lag 1)": ["lag_1"],
    "Weekly sales (lag 7)": ["lag_7"],
    "Calendar patterns": ["day_of_week_sin", "day_of_week_cos", "day_of_year_sin", "day_of_year_cos"],
    "Store identity": ["store_id"],
    "Product identity": ["product_id"],
    "Product category": ["category"],
}


def build_features(sales: pd.DataFrame, required_lags: Sequence[str] | None = None) -> pd.DataFrame:
    """Build available lag/calendar fields and drop rows missing required lags.

    The default still requires both historical lags. Studio configurations can
    request only lag 1 or lag 7; other unselected lag columns may remain missing
    and are never passed into the selected model.
    """
    frame = sales.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    keys = ["store_id", "product_id"]
    frame = frame.sort_values(keys + ["date"]).reset_index(drop=True)
    grouped = frame.groupby(keys, sort=False, observed=True)["units_sold"]
    frame["lag_1"] = grouped.shift(1)
    frame["lag_7"] = grouped.shift(7)
    weekday = frame["date"].dt.dayofweek
    day_of_year = frame["date"].dt.dayofyear
    frame["day_of_week_sin"] = np.sin(2 * np.pi * weekday / 7)
    frame["day_of_week_cos"] = np.cos(2 * np.pi * weekday / 7)
    frame["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    required = list(required_lags) if required_lags is not None else ["lag_1", "lag_7"]
    invalid = set(required) - {"lag_1", "lag_7"}
    if invalid:
        raise ValueError(f"Unsupported required lag(s): {sorted(invalid)}")
    frame = frame.dropna(subset=required).copy()
    frame["lag_1"] = frame["lag_1"].astype(float)
    frame["lag_7"] = frame["lag_7"].astype(float)
    return frame


def feature_row(date: pd.Timestamp, store_id: str, lag_1: float, lag_7: float,
                product_id: str = "all_products", category: str = "all_products") -> dict[str, object]:
    """Create the same feature schema for one API request."""
    date = pd.Timestamp(date).normalize()
    weekday, doy = date.dayofweek, date.dayofyear
    return {
        "lag_1": float(lag_1), "lag_7": float(lag_7),
        "day_of_week_sin": float(np.sin(2 * np.pi * weekday / 7)),
        "day_of_week_cos": float(np.cos(2 * np.pi * weekday / 7)),
        "day_of_year_sin": float(np.sin(2 * np.pi * doy / 365.25)),
        "day_of_year_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        "store_id": store_id, "product_id": product_id, "category": category,
    }
