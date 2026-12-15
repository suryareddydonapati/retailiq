"""Dataset-driven business analytics, separate from the ML feature pipeline.

These helpers inspect the original uploaded columns. They never write data or
coerce an upload into the model's daily sales schema.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "sales_date", "transaction_date", "invoice_date", "order_date", "timestamp"),
    "store": ("store", "store_id", "store_name", "location", "country", "branch"),
    "store_location": ("store_location", "location_name", "store_address"),
    "category": ("category", "product_category", "department"),
    "product": ("product", "product_name", "product_id", "sku", "stockcode", "item", "description"),
    "units": ("units_sold", "quantity_sold", "quantity", "qty", "units", "sales_units"),
    "revenue": ("revenue", "total_sales", "sales", "sales_amount", "total", "total_amount", "amount"),
    "price": ("unitprice", "unit_price", "price"),
    "transaction": ("invoice", "invoice_no", "transaction_id", "order_id", "receipt_id"),
    "payment": ("payment_method", "payment_mode", "payment_type", "tender_type"),
    "discount": ("discount", "discount_amount", "discount_percent", "discount_rate"),
    "rating": ("rating", "customer_rating", "review_score", "satisfaction"),
    "return": ("return", "is_return", "returned", "return_flag", "return_status"),
}


def _normalized(value: object) -> str:
    return "".join(char for char in str(value).casefold() if char.isalnum())


def infer_columns(frame: pd.DataFrame) -> dict[str, str | None]:
    """Match common retail headers to analytics concepts without renaming them."""
    lookup = {_normalized(col): str(col) for col in frame.columns}
    return {key: next((lookup[_normalized(alias)] for alias in aliases
                       if _normalized(alias) in lookup), None)
            for key, aliases in ALIASES.items()}


def _number(series: pd.Series | None) -> pd.Series | None:
    if series is None:
        return None
    return pd.to_numeric(series, errors="coerce")


def _return_mask(frame: pd.DataFrame, columns: Mapping[str, str | None]) -> pd.Series:
    col = columns.get("return")
    if col and col in frame:
        values = frame[col].astype("string").str.strip().str.casefold()
        return values.isin({"true", "yes", "y", "1", "returned", "return"})
    units_col = columns.get("units")
    if units_col and units_col in frame:
        return pd.to_numeric(frame[units_col], errors="coerce").lt(0).fillna(False)
    return pd.Series(False, index=frame.index)


def filter_data(
    frame: pd.DataFrame, columns: Mapping[str, str | None], *,
    start_date: object | None = None, end_date: object | None = None,
    stores: list[object] | None = None, categories: list[object] | None = None,
    products: list[object] | None = None,
) -> pd.DataFrame:
    """Return rows matching provided filters; omitted or unavailable filters are ignored."""
    result = frame.copy()
    date_col = columns.get("date")
    if date_col and date_col in result and (start_date is not None or end_date is not None):
        dates = pd.to_datetime(result[date_col], errors="coerce")
        if start_date is not None:
            result = result.loc[dates >= pd.Timestamp(start_date)]
            dates = dates.loc[result.index]
        if end_date is not None:
            result = result.loc[dates < pd.Timestamp(end_date) + pd.Timedelta(days=1)]
    for key, selected in (("store", stores), ("category", categories), ("product", products)):
        col = columns.get(key)
        if selected is not None and col and col in result:
            result = result[result[col].isin(selected)]
    return result.copy()


def calculate_kpis(frame: pd.DataFrame, columns: Mapping[str, str | None] | None = None) -> dict[str, object]:
    """Calculate KPI values and statuses without substituting synthetic values."""
    columns = columns or infer_columns(frame)
    metric_keys = ("revenue", "transactions", "units_sold", "unique_products", "unique_stores", "average_rating", "return_rate")
    if frame.empty:
        return {
            **{key: None for key in metric_keys},
            "return_rows": None,
            "metric_status": {key: "empty_filtered" for key in metric_keys},
            "currency_note": "No matching records are available for these filters.",
            "revenue_source": None,
        }
    units_col, rev_col = columns.get("units"), columns.get("revenue")
    status: dict[str, str] = {}
    if not rev_col and units_col and columns.get("price"):
        # Compute only where both source values are numeric; never invent a currency.
        rev = _number(frame[units_col]) * _number(frame[columns["price"]])
        revenue_supported = True
    else:
        rev = _number(frame[rev_col]) if rev_col else None
        revenue_supported = bool(rev_col)
    txn_col = columns.get("transaction")
    returns = _return_mask(frame, columns)
    txn_count = (int(frame[txn_col].nunique(dropna=True))
                 if txn_col and frame[txn_col].notna().any() else None)
    if txn_count is None and columns.get("date") and columns.get("store"):
        # A date/store pair is not a transaction; leave transaction count unavailable.
        txn_count = None
    rating = _number(frame[columns["rating"]]) if columns.get("rating") else None
    unit_values = _number(frame[units_col]) if units_col else None
    return_col = columns.get("return")
    return_source_has_values = bool(frame[return_col].notna().any()) if return_col else False
    if not return_source_has_values and unit_values is not None and unit_values.notna().any():
        # If a return flag is absent or entirely blank, signed quantities can identify reversals.
        returns = unit_values.lt(0).fillna(False)
        return_source_has_values = True
    if (return_col or units_col) and return_source_has_values:
        return_rate = (float(frame.loc[returns, txn_col].nunique(dropna=True) / txn_count)
                       if txn_col and txn_count else float(returns.mean()))
    else:
        return_rate = None
    metrics = {
        "revenue": float(rev.sum(min_count=1)) if rev is not None and rev.notna().any() else None,
        "transactions": txn_count,
        "units_sold": float(unit_values.sum(min_count=1)) if unit_values is not None and unit_values.notna().any() else None,
        "unique_products": (int(frame[columns["product"]].nunique(dropna=True))
                            if columns.get("product") and frame[columns["product"]].notna().any() else None),
        "unique_stores": (int(frame[columns["store"]].nunique(dropna=True))
                          if columns.get("store") and frame[columns["store"]].notna().any() else None),
        "average_rating": float(rating.mean()) if rating is not None and rating.notna().any() else None,
        "return_rate": return_rate,
    }
    supported = {
        "revenue": revenue_supported,
        "transactions": bool(txn_col),
        "units_sold": bool(units_col),
        "unique_products": bool(columns.get("product")),
        "unique_stores": bool(columns.get("store")),
        "average_rating": bool(columns.get("rating")),
        "return_rate": bool(columns.get("return") or units_col),
    }
    for key in metric_keys:
        if not supported[key]:
            status[key] = "unsupported"
        elif metrics[key] is None:
            status[key] = "missing_values"
        else:
            status[key] = "available"
    return {
        **metrics,
        "return_rows": int(returns.sum()) if columns.get("return") or units_col else None,
        "metric_status": status,
        "currency_note": "Currency is not inferred from the dataset." if rev_col or (units_col and columns.get("price")) else "Revenue unavailable: provide revenue or both units and unit price.",
        "revenue_source": rev_col or (f"{units_col} × {columns.get('price')}" if units_col and columns.get("price") else None),
    }


def quality_report(frame: pd.DataFrame, columns: Mapping[str, str | None] | None = None) -> dict[str, object]:
    """Create full-upload and forecast-specific validation summaries."""
    columns = columns or infer_columns(frame)
    missing = frame.isna().sum().astype(int)
    completeness = (1 - missing / max(len(frame), 1)).mul(100).round(1)
    invalid: dict[str, int] = {}
    date_col = columns.get("date")
    if date_col:
        invalid[date_col] = int((frame[date_col].notna() & pd.to_datetime(frame[date_col], errors="coerce").isna()).sum())
    for key in ("units", "revenue", "price", "discount", "rating"):
        col = columns.get(key)
        if col:
            parsed = _number(frame[col])
            invalid[col] = int((frame[col].notna() & parsed.isna()).sum())
    loc = columns.get("store")
    # A store assigned more than one distinct location-like value is inconsistent only
    # when a separate location column exists; store-name aliases alone cannot tell us.
    location_col = next((str(c) for c in frame.columns if _normalized(c) in {"location", "storelocation", "locationname", "storeaddress"}), None)
    inconsistent = 0
    if loc and location_col and loc != location_col:
        inconsistent = int((frame.groupby(loc, dropna=True)[location_col].nunique(dropna=True) > 1).sum())
    date_coverage = None
    if date_col:
        dates = pd.to_datetime(frame[date_col], errors="coerce").dropna()
        if not dates.empty:
            date_coverage = {"start": dates.min().date().isoformat(), "end": dates.max().date().isoformat(), "valid_dates": int(dates.nunique())}
    return {
        "rows": len(frame), "columns": len(frame.columns),
        "missing_cells": int(missing.sum()), "duplicate_rows": int(frame.duplicated().sum()),
        "missing_by_column": missing.to_dict(), "completeness_percent": completeness.to_dict(),
        "invalid_by_column": invalid, "date_coverage": date_coverage,
        "inconsistent_store_assignments": inconsistent,
        "forecast_schema_columns": [columns.get(k) for k in ("date", "store", "product", "category", "units")],
    }


def observations_by_series(frame: pd.DataFrame, columns: Mapping[str, str | None] | None = None) -> pd.DataFrame:
    """Count dated observations for each available store-product pair."""
    columns = columns or infer_columns(frame)
    date_col, store_col, product_col = columns.get("date"), columns.get("store"), columns.get("product")
    if not date_col or not store_col or not product_col:
        return pd.DataFrame(columns=["store", "product", "observations"])
    work = frame[[date_col, store_col, product_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce").dt.normalize()
    work = work.dropna()
    return (work.groupby([store_col, product_col], dropna=True)[date_col].nunique()
            .rename("observations").reset_index().rename(columns={store_col: "store", product_col: "product"}))


def daily_sales(frame: pd.DataFrame, columns: Mapping[str, str | None] | None = None) -> pd.DataFrame:
    """Aggregate observed revenue and units by calendar day when source columns allow it."""
    columns = columns or infer_columns(frame)
    date_col = columns.get("date")
    if not date_col:
        return pd.DataFrame(columns=["date", "revenue", "units"])
    work = pd.DataFrame({"date": pd.to_datetime(frame[date_col], errors="coerce").dt.normalize()}, index=frame.index)
    if columns.get("revenue"):
        work["revenue"] = _number(frame[columns["revenue"]])
    elif columns.get("units") and columns.get("price"):
        work["revenue"] = _number(frame[columns["units"]]) * _number(frame[columns["price"]])
    if columns.get("units"):
        work["units"] = _number(frame[columns["units"]])
    work = work.dropna(subset=["date"])
    agg = {col: "sum" for col in ("revenue", "units") if col in work}
    return work.groupby("date", as_index=False).agg(agg) if agg else work[["date"]].drop_duplicates()


def category_summary(frame: pd.DataFrame, columns: Mapping[str, str | None] | None = None) -> pd.DataFrame:
    columns = columns or infer_columns(frame)
    col = columns.get("category")
    if not col:
        return pd.DataFrame(columns=["category", "revenue", "units"])
    work = pd.DataFrame({"category": frame[col].astype("string")}, index=frame.index)
    rev_col = columns.get("revenue")
    if rev_col:
        work["revenue"] = _number(frame[rev_col])
    elif columns.get("units") and columns.get("price"):
        work["revenue"] = _number(frame[columns["units"]]) * _number(frame[columns["price"]])
    if columns.get("units"):
        work["units"] = _number(frame[columns["units"]])
    aggs = {name: "sum" for name in ("revenue", "units") if name in work}
    return work.groupby("category", as_index=False, dropna=True).agg(aggs) if aggs else work[["category"]].value_counts().rename("rows").reset_index()

