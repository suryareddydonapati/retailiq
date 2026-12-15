"""Schema checks and transparent cleaning rules for transaction and sales tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

SALES_COLUMNS = ["date", "store_id", "product_id", "category", "units_sold"]


def transactions_to_daily_sales(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate UCI Online Retail transactions into country-level daily units.

    Canceled invoices (InvoiceNo begins with C), nonpositive quantities (returns),
    and rows without a valid date/country/quantity are excluded. UnitPrice is
    intentionally not used: same-day realized prices would leak future information
    into a sales forecast.
    """
    required = {"InvoiceNo", "InvoiceDate", "Quantity", "Country"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError(f"Raw transaction data is missing columns: {sorted(missing)}")
    frame = transactions.copy()
    frame = frame.drop_duplicates()
    frame["InvoiceNo"] = frame["InvoiceNo"].astype("string").str.strip()
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["Country"] = frame["Country"].astype("string").str.strip()
    valid = (
        frame["InvoiceDate"].notna() & frame["Quantity"].notna()
        & frame["Country"].notna() & frame["Country"].ne("")
        & frame["Quantity"].gt(0)
        & ~frame["InvoiceNo"].str.upper().str.startswith("C", na=False)
    )
    frame = frame.loc[valid].copy()
    frame["date"] = frame["InvoiceDate"].dt.normalize()
    result = frame.groupby(["date", "Country"], as_index=False)["Quantity"].sum()
    result = result.rename(columns={"Country": "store_id", "Quantity": "units_sold"})
    # Materialize no-transaction days, so lag_1 and lag_7 mean calendar days.
    countries = result["store_id"].drop_duplicates().tolist()
    calendar = pd.date_range(result["date"].min(), result["date"].max(), freq="D")
    panel = pd.MultiIndex.from_product([calendar, countries], names=["date", "store_id"])
    result = (result.set_index(["date", "store_id"])
              .reindex(panel, fill_value=0).reset_index())
    result["product_id"] = "all_products"
    result["category"] = "all_products"
    return result[SALES_COLUMNS]


def clean_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate normalized daily sales and aggregate duplicate series/date rows.

    Required columns are strict. Rows missing any dimension, a parseable date, or
    a finite target are discarded and surfaced in source documentation. Exact
    duplicates are removed first. Repeated date/store/product/category rows are
    summed because they represent separate sales records for the same daily key.
    Extreme positive units are retained: they are reviewed as potential events or
    data errors rather than automatically clipped or deleted.
    """
    missing = set(SALES_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Sales data is missing required columns: {sorted(missing)}")
    data = frame[SALES_COLUMNS].drop_duplicates().copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    for column in ["store_id", "product_id", "category"]:
        data[column] = data[column].astype("string").str.strip()
    data["units_sold"] = pd.to_numeric(data["units_sold"], errors="coerce")
    data = data.dropna(subset=SALES_COLUMNS)
    data = data[
        data["store_id"].ne("") & data["product_id"].ne("")
        & data["category"].ne("") & np.isfinite(data["units_sold"])
    ]
    data = data.groupby(SALES_COLUMNS[:-1], as_index=False, observed=True)["units_sold"].sum()
    data = data.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid sales rows remain after cleaning")
    return data
