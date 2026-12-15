"""In-memory tabular upload parsing, mapping, cleaning, and readiness checks.

This module deliberately does not write to SQLite or model artifact paths. The
dashboard can safely preview an uploaded file before a separate training workflow
is designed.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from data.clean import SALES_COLUMNS, clean_sales, transactions_to_daily_sales
from features import build_features

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "sales_date", "transaction_date", "invoice_date", "order_date", "ds"),
    "store_id": ("store_id", "store", "store_code", "location", "country", "branch"),
    "product_id": ("product_id", "product", "product_name", "sku", "stockcode", "item_id", "item"),
    "category": ("category", "product_category", "category_name", "department", "description"),
    "units_sold": ("units_sold", "quantity_sold", "quantity", "qty", "units", "sales_units", "demand"),
}
UCI_TRANSACTION_COLUMNS = {"InvoiceNo", "InvoiceDate", "Quantity", "Country"}
CSV_TEMPLATE = "date,store_id,product_id,category,units_sold\n"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_FRAME_MEMORY_BYTES = 512 * 1024 * 1024
SUPPORTED_UPLOAD_FORMATS = {".csv", ".xlsx", ".json"}


def safe_upload_filename(filename: str) -> str:
    """Reduce an untrusted client filename to a display-only basename."""
    basename = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
    basename = "".join(character for character in basename if character.isprintable()).strip()
    basename = re.sub(r"[^A-Za-z0-9._ -]+", "_", basename).strip(" .")
    if basename in {"", ".", ".."}:
        return "uploaded_data"
    if len(basename) > 180:
        suffix = Path(basename).suffix[:16]
        basename = basename[:180 - len(suffix)].rstrip(" .") + suffix
    return basename


def excel_sheet_names(content: bytes) -> list[str]:
    """Return worksheet names without loading worksheet cells into memory."""
    _validate_xlsx_archive(content)
    try:
        workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            return list(workbook.sheetnames)
        finally:
            workbook.close()
    except Exception as error:
        raise ValueError("This Excel workbook is corrupted or cannot be read.") from error


def _validate_xlsx_archive(content: bytes) -> None:
    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise ValueError("The .xlsx file is not a valid Excel workbook.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
                raise ValueError("The uploaded ZIP content is not an .xlsx workbook.")
            expanded_bytes = sum(item.file_size for item in archive.infolist())
            if expanded_bytes > MAX_FRAME_MEMORY_BYTES:
                raise ValueError("The Excel workbook expands beyond the 512 MB processing limit.")
            if any(item.compress_size and item.file_size / item.compress_size > 200 for item in archive.infolist()):
                raise ValueError("The Excel workbook has an unsafe compression ratio and was rejected.")
    except zipfile.BadZipFile as error:
        raise ValueError("This Excel workbook is corrupted or incomplete.") from error


def _tabular_json_frame(content: bytes) -> pd.DataFrame:
    try:
        value = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("The JSON file is invalid. Use UTF-8 JSON with tabular records.") from error
    if isinstance(value, dict):
        record_key = next((key for key in ("data", "records", "rows") if isinstance(value.get(key), list)), None)
        if record_key:
            value = value[record_key]
        elif value and all(isinstance(column, list) for column in value.values()):
            try:
                return pd.DataFrame(value)
            except ValueError as error:
                raise ValueError("JSON columns must contain lists of equal length.") from error
        else:
            raise ValueError("JSON must contain a list of row objects, or a data/records/rows list.")
    if not isinstance(value, list) or not value or not all(isinstance(row, dict) for row in value):
        raise ValueError("JSON must contain a non-empty list of tabular row objects.")
    if any(any(isinstance(cell, (dict, list)) for cell in row.values()) for row in value):
        raise ValueError("Nested JSON values are not tabular. Flatten nested objects before uploading.")
    return pd.DataFrame(value)


def read_uploaded_dataset(
    filename: str, content: bytes, *, sheet_name: str | None = None,
) -> pd.DataFrame:
    """Read CSV, XLSX, or structured tabular JSON into an original-column DataFrame."""
    filename = safe_upload_filename(filename)
    suffix = Path(filename).suffix.casefold()
    if suffix not in SUPPORTED_UPLOAD_FORMATS:
        raise ValueError("Unsupported format. Upload a .csv, .xlsx, or structured .json file.")
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("This file exceeds RetailIQ's 200 MB per-file upload limit.")
    if suffix == ".xlsx":
        sheets = excel_sheet_names(content)
        if not sheets:
            raise ValueError("The Excel workbook does not contain any worksheets.")
        if sheet_name is None:
            if len(sheets) > 1:
                raise ValueError(f"Choose an Excel worksheet. Available worksheets: {', '.join(sheets)}.")
            sheet_name = sheets[0]
        if sheet_name not in sheets:
            raise ValueError(f"Worksheet {sheet_name!r} was not found in this workbook.")
        try:
            frame = pd.read_excel(io.BytesIO(content), sheet_name=sheet_name, engine="openpyxl")
        except Exception as error:
            raise ValueError(f"Could not read Excel worksheet {sheet_name!r}; the workbook may be corrupted.") from error
    elif suffix == ".json":
        if not content.lstrip().startswith((b"{", b"[")):
            raise ValueError("The .json file content is not JSON.")
        if len(content) * 8 > MAX_FRAME_MEMORY_BYTES:
            raise ValueError("The JSON dataset is estimated to exceed RetailIQ's 512 MB processing-memory limit.")
        frame = _tabular_json_frame(content)
    else:
        if content.startswith(b"PK") or content.lstrip().startswith((b"{", b"[")):
            raise ValueError("The file content does not match the .csv extension.")
        if b"\x00" in content:
            raise ValueError("The CSV appears to be binary or encoded in an unsupported format.")
        if len(content) * 4 > MAX_FRAME_MEMORY_BYTES:
            raise ValueError("The CSV dataset is estimated to exceed RetailIQ's 512 MB processing-memory limit.")
        try:
            frame = pd.read_csv(io.BytesIO(content), low_memory=False, encoding="utf-8-sig")
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            raise ValueError("Could not read this CSV. Check that it is valid UTF-8 tabular data.") from error
    if len(frame.columns) == 0:
        raise ValueError("The uploaded file has no columns.")
    memory_bytes = int(frame.memory_usage(index=True, deep=True).sum())
    if memory_bytes > MAX_FRAME_MEMORY_BYTES:
        raise ValueError("The parsed dataset exceeds RetailIQ's 512 MB in-memory processing limit.")
    return frame


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def suggest_column_mapping(columns: Sequence[object]) -> dict[str, str | None]:
    """Suggest a source column for each canonical RetailIQ field."""
    lookup = {_key(column): str(column) for column in columns}
    suggestions: dict[str, str | None] = {}
    for field, aliases in COLUMN_ALIASES.items():
        suggestions[field] = next((lookup[_key(alias)] for alias in aliases if _key(alias) in lookup), None)
    return suggestions


def normalize_uploaded_frame(
    frame: pd.DataFrame, mapping: Mapping[str, str | None]
) -> pd.DataFrame:
    """Map compatible source headers into the strict training schema."""
    if frame.empty:
        raise ValueError("The uploaded file has a header but no data rows.")
    missing = [field for field in SALES_COLUMNS if not mapping.get(field)]
    if missing:
        raise ValueError(f"Choose a source column for each required field: {', '.join(missing)}.")
    selected = [str(mapping[field]) for field in SALES_COLUMNS]
    absent = [column for column in selected if column not in frame.columns]
    if absent:
        raise ValueError(f"Mapped source column(s) not found: {', '.join(absent)}.")
    if len(set(selected)) != len(selected):
        raise ValueError("Each RetailIQ field must map to a different source column.")
    normalized = frame[selected].copy()
    normalized.columns = SALES_COLUMNS
    return normalized


def _readiness(cleaned: pd.DataFrame) -> tuple[int, int, bool]:
    featured = build_features(cleaned)
    feature_dates = int(featured["date"].nunique())
    feature_rows = int(len(featured))
    # train.split_chronologically requires at least 20 distinct feature dates.
    return feature_dates, feature_rows, feature_dates >= 20


def prepare_uploaded_dataset(
    frame: pd.DataFrame, mapping: Mapping[str, str | None] | None = None, *, source_format: str = "csv"
) -> tuple[pd.DataFrame, dict[str, int | bool | str]]:
    """Clean an uploaded table in memory and return a transparent summary.

    UCI-shaped transaction files use the existing transaction adapter. Other
    files require an explicit or suggested mapping into the normalized schema.
    No rows, models, metrics, or predictions are persisted here.
    """
    if frame.empty and len(frame.columns) == 0:
        raise ValueError("The uploaded file is empty or could not be read because it has no columns.")

    if UCI_TRANSACTION_COLUMNS.issubset(set(frame.columns)):
        cleaned = clean_sales(transactions_to_daily_sales(frame))
        qty = pd.to_numeric(frame["Quantity"], errors="coerce")
        invoice = frame["InvoiceNo"].astype("string").str.strip().str.upper()
        exact_duplicates = int(frame.duplicated().sum())
        cancellation_rows = int(invoice.str.startswith("C", na=False).sum())
        return_rows = int(qty.le(0).fillna(False).sum())
        feature_dates, feature_rows, forecast_ready = _readiness(cleaned)
        summary: dict[str, int | bool | str] = {
            "source_schema": f"transaction_{source_format}",
            "uploaded_rows": int(len(frame)),
            "exact_duplicate_rows": exact_duplicates,
            "cancellation_rows_excluded": cancellation_rows,
            "return_rows_excluded": return_rows,
            "daily_rows_after_cleaning": int(len(cleaned)),
            "feature_rows_after_lags": feature_rows,
            "feature_dates_after_lags": feature_dates,
            "forecast_ready": forecast_ready,
            "ml_training_eligible": forecast_ready,
        }
        return cleaned, summary

    suggested = suggest_column_mapping(frame.columns)
    actual_mapping = mapping if mapping is not None else suggested
    normalized = normalize_uploaded_frame(frame, actual_mapping)
    deduplicated = normalized.drop_duplicates().copy()
    parsed_dates = pd.to_datetime(deduplicated["date"], errors="coerce").dt.normalize()
    numeric_target = pd.to_numeric(deduplicated["units_sold"], errors="coerce")
    missing_rows = int(normalized.isna().any(axis=1).sum())
    duplicate_rows = int(normalized.duplicated().sum())
    invalid_date_rows = int(parsed_dates.isna().sum())
    invalid_target_rows = int((~np.isfinite(numeric_target)).sum())
    blank_dimension_rows = 0
    dimension_ok = pd.Series(True, index=deduplicated.index)
    for column in ["store_id", "product_id", "category"]:
        values = deduplicated[column].astype("string").str.strip()
        dimension_ok &= values.notna() & values.ne("")
    blank_dimension_rows = int((~dimension_ok).sum())
    valid_mask = parsed_dates.notna() & np.isfinite(numeric_target) & dimension_ok
    valid_rows = int(valid_mask.sum())
    if valid_rows == 0:
        raise ValueError(
            "No usable sales rows remain. Check that dates are valid, units sold is numeric, "
            "and store/product/category values are present."
        )

    cleaned = clean_sales(normalized)
    source_key_frame = pd.DataFrame({
        "date": parsed_dates,
        "store_id": deduplicated["store_id"].astype("string").str.strip(),
        "product_id": deduplicated["product_id"].astype("string").str.strip(),
        "category": deduplicated["category"].astype("string").str.strip(),
    })
    source_key_valid = source_key_frame.notna().all(axis=1)
    for key_column in ("store_id", "product_id", "category"):
        source_key_valid &= source_key_frame[key_column].ne("")
    source_distinct_keys = int(source_key_frame.loc[source_key_valid].drop_duplicates().shape[0])
    valid_key_frame = pd.DataFrame({
        "date": parsed_dates.loc[valid_mask],
        "store_id": deduplicated.loc[valid_mask, "store_id"].astype("string").str.strip(),
        "product_id": deduplicated.loc[valid_mask, "product_id"].astype("string").str.strip(),
        "category": deduplicated.loc[valid_mask, "category"].astype("string").str.strip(),
    })
    valid_distinct_keys = int(valid_key_frame.drop_duplicates().shape[0])
    feature_dates, feature_rows, forecast_ready = _readiness(cleaned)
    summary = {
        "source_schema": f"mapped_sales_{source_format}",
        "uploaded_rows": int(len(normalized)),
        "missing_value_rows": missing_rows,
        "exact_duplicate_rows": duplicate_rows,
        "invalid_date_rows": invalid_date_rows,
        "invalid_units_sold_rows": invalid_target_rows,
        "blank_dimension_rows": blank_dimension_rows,
        "valid_input_rows": valid_rows,
        "daily_rows_after_cleaning": int(len(cleaned)),
        "source_distinct_daily_keys_before_target_validation": source_distinct_keys,
        "source_key_count_difference_after_cleaning": int(source_distinct_keys - len(cleaned)),
        "valid_distinct_daily_keys_before_aggregation": valid_distinct_keys,
        "daily_key_count_difference": int(valid_distinct_keys - len(cleaned)),
        "rows_combined_by_daily_aggregation": int(max(0, valid_rows - len(cleaned))),
        "feature_rows_after_lags": feature_rows,
        "feature_dates_after_lags": feature_dates,
        "forecast_ready": forecast_ready,
        "ml_training_eligible": forecast_ready,
    }
    return cleaned, summary
