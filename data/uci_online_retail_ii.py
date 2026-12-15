"""Prepare a transparent, single-series daily dataset from UCI Online Retail II."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from data.clean import SALES_COLUMNS, clean_sales

SOURCE_SHEETS = ("Year 2009-2010", "Year 2010-2011")
SERIES_ID = "uci_online_retail_ii_all_countries"


def prepare_online_retail_ii(workbook_path: str | Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return all-country daily positive units and a reproducible quality summary.

    Country, customer and product are deliberately not modeled as separate
    series. The canonical ``store_id`` field is populated with one explicit
    whole-dataset series identifier for compatibility with RetailIQ's schema.
    """
    workbook_path = Path(workbook_path)
    sheets = pd.read_excel(workbook_path, sheet_name=list(SOURCE_SHEETS), engine="openpyxl")
    source = pd.concat([sheets[name] for name in SOURCE_SHEETS], ignore_index=True)
    source_rows = len(source)
    missing_values_by_column = {str(column): int(source[column].isna().sum()) for column in source.columns}
    source_columns = {
        "Invoice": "InvoiceNo", "InvoiceDate": "InvoiceDate",
        "Quantity": "Quantity", "Country": "Country", "Price": "UnitPrice",
    }
    missing_columns = set(source_columns) - set(source.columns)
    if missing_columns:
        raise ValueError(f"UCI workbook is missing columns: {sorted(missing_columns)}")

    # Check duplicates across the full UCI row before dropping product/customer
    # fields; distinct items can share quantity, date, country, and price.
    exact_duplicates = int(source.duplicated().sum())
    source = source.drop_duplicates().copy()
    frame = source[list(source_columns)].rename(columns=source_columns).copy()
    frame["InvoiceNo"] = frame["InvoiceNo"].astype("string").str.strip()
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")
    frame["Country"] = frame["Country"].astype("string").str.strip()

    canceled = frame["InvoiceNo"].str.upper().str.startswith("C", na=False)
    valid_date = frame["InvoiceDate"].notna()
    valid_country = frame["Country"].notna() & frame["Country"].ne("")
    valid_quantity = frame["Quantity"].notna() & frame["Quantity"].gt(0)
    valid_price = frame["UnitPrice"].notna() & frame["UnitPrice"].ge(0)
    keep = ~canceled & valid_date & valid_country & valid_quantity & valid_price
    valid = frame.loc[keep].copy()
    if valid.empty:
        raise ValueError("No valid positive-quantity transactions remain after cleaning")

    valid["date"] = valid["InvoiceDate"].dt.normalize()
    daily = valid.groupby("date", as_index=False)["Quantity"].sum()
    calendar = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(calendar, fill_value=0).rename_axis("date").reset_index()
    daily["store_id"] = SERIES_ID
    daily["product_id"] = "all_products"
    daily["category"] = "all_products"
    daily = clean_sales(daily.rename(columns={"Quantity": "units_sold"})[SALES_COLUMNS])

    quality: dict[str, object] = {
        "dataset_name": "Online Retail II",
        "source_url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
        "citation": "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D.",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "workbook_size_bytes": int(workbook_path.stat().st_size),
        "workbook_sha256": hashlib.sha256(workbook_path.read_bytes()).hexdigest(),
        "source_row_count": int(source_rows),
        "worksheet_row_counts": {name: int(len(sheets[name])) for name in SOURCE_SHEETS},
        "exact_duplicate_rows": exact_duplicates,
        "raw_missing_values_by_column": missing_values_by_column,
        "cancellation_rows": int(canceled.sum()),
        "missing_or_invalid_date_rows": int((~valid_date).sum()),
        "missing_country_rows": int((~valid_country).sum()),
        "missing_or_nonpositive_quantity_rows": int((~valid_quantity).sum()),
        "missing_or_negative_price_rows": int((~valid_price).sum()),
        "retained_transaction_rows": int(keep.sum()),
        "excluded_after_deduplication_rows": int((~keep).sum()),
        "daily_rows_including_zero_days": int(len(daily)),
        "date_start": daily["date"].min().date().isoformat(),
        "date_end": daily["date"].max().date().isoformat(),
        "countries_in_source": int(source["Country"].nunique(dropna=True)),
        "series_scope": "One all-country daily total; not a physical store or a product series.",
    }
    return daily, quality
