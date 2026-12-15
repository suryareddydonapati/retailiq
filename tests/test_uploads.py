import pandas as pd
import pytest

import data.uploads as uploads
from data.uploads import normalize_uploaded_frame, prepare_uploaded_dataset, read_uploaded_dataset, suggest_column_mapping


def test_alias_mapping_and_valid_upload_are_ready_without_persistence():
    frame = pd.read_csv("data/sample_datasets/valid_retail_synthetic.csv")
    mapping = suggest_column_mapping(frame.columns)
    assert mapping == {
        "date": "date", "store_id": "store_id", "product_id": "product_id",
        "category": "category", "units_sold": "units_sold",
    }
    cleaned, summary = prepare_uploaded_dataset(frame, mapping)
    assert list(cleaned.columns) == ["date", "store_id", "product_id", "category", "units_sold"]
    assert summary["forecast_ready"] is True
    assert summary["uploaded_rows"] == 300
    assert summary["exact_duplicate_rows"] == 0


def test_compatible_column_mapping_normalizes_headers():
    frame = pd.DataFrame({
        "sales_date": ["2024-01-01"], "location": ["A"], "sku": ["P"],
        "department": ["C"], "quantity": [3],
    })
    normalized = normalize_uploaded_frame(frame, suggest_column_mapping(frame.columns))
    assert normalized.iloc[0].to_dict() == {
        "date": "2024-01-01", "store_id": "A", "product_id": "P", "category": "C", "units_sold": 3,
    }


def test_grocery_store_transaction_headers_map_for_forecasting_copy():
    frame = pd.DataFrame({
        "Date": ["2025-01-01"], "Store_ID": ["S1"], "Product_Name": ["Milk"],
        "Product_Category": ["Dairy"], "Quantity_Sold": [2], "Total_Sales": [5.0],
    })
    mapping = suggest_column_mapping(frame.columns)
    assert mapping["date"] == "Date"
    assert mapping["store_id"] == "Store_ID"
    assert mapping["product_id"] == "Product_Name"
    assert mapping["category"] == "Product_Category"
    assert mapping["units_sold"] == "Quantity_Sold"


def test_required_mapping_and_duplicate_mapping_errors_are_clear():
    frame = pd.DataFrame({"date": ["2024-01-01"], "units": [2]})
    with pytest.raises(ValueError, match="Choose a source column"):
        normalize_uploaded_frame(frame, {"date": "date", "units_sold": "units"})
    with pytest.raises(ValueError, match="different source column"):
        normalize_uploaded_frame(frame, {
            "date": "date", "store_id": "units", "product_id": "units",
            "category": "units", "units_sold": "units",
        })


@pytest.mark.parametrize(
    ("filename", "summary_key", "minimum"),
    [
        ("missing_values.csv", "missing_value_rows", 1),
        ("duplicate_records.csv", "exact_duplicate_rows", 1),
        ("invalid_data_types.csv", "invalid_date_rows", 1),
    ],
)
def test_problem_csvs_are_counted_and_cleaned(filename, summary_key, minimum):
    frame = pd.read_csv(f"data/sample_datasets/{filename}")
    _, summary = prepare_uploaded_dataset(frame)
    assert summary[summary_key] >= minimum


def test_missing_required_columns_and_all_invalid_rows_have_actionable_errors():
    frame = pd.read_csv("data/sample_datasets/missing_required_columns.csv")
    with pytest.raises(ValueError, match="Choose a source column"):
        prepare_uploaded_dataset(frame)
    invalid = pd.DataFrame({
        "date": ["not-a-date"], "store_id": ["A"], "product_id": ["P"],
        "category": ["C"], "units_sold": ["many"],
    })
    with pytest.raises(ValueError, match="No usable sales rows remain"):
        prepare_uploaded_dataset(invalid)


def test_insufficient_history_is_previewable_but_not_forecast_ready():
    frame = pd.read_csv("data/sample_datasets/insufficient_history.csv")
    cleaned, summary = prepare_uploaded_dataset(frame)
    assert len(cleaned) > 0
    assert summary["forecast_ready"] is False
    assert summary["ml_training_eligible"] is False


def test_daily_key_difference_reports_invalid_target_without_changing_cleaning():
    frame = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-02"], "store_id": ["A", "A"],
        "product_id": ["P", "P"], "category": ["C", "C"], "units_sold": [3, "unknown"],
    })
    cleaned, summary = prepare_uploaded_dataset(frame)
    assert len(cleaned) == 1
    assert summary["source_distinct_daily_keys_before_target_validation"] == 2
    assert summary["daily_rows_after_cleaning"] == 1
    assert summary["source_key_count_difference_after_cleaning"] == 1
    assert summary["invalid_units_sold_rows"] == 1


def test_empty_file_errors_cleanly():
    with pytest.raises(ValueError, match="empty or could not be read"):
        prepare_uploaded_dataset(pd.DataFrame())


def test_multiformat_csv_preserves_original_analytics_columns():
    source = pd.DataFrame({"Date": ["2025-01-01"], "Sales Amount": [12.5], "Custom Note": ["keep me"]})
    loaded = read_uploaded_dataset("retail.csv", source.to_csv(index=False).encode("utf-8"))
    assert loaded.equals(source)


@pytest.mark.parametrize(("source", "expected"), [
    ("../../private/customers.csv", "customers.csv"),
    (r"C:\\private\\customers.xlsx", "customers.xlsx"),
    ("../..", "uploaded_data"),
])
def test_uploaded_filename_is_reduced_to_safe_display_basename(source, expected):
    assert uploads.safe_upload_filename(source) == expected


def test_excel_upload_lists_sheets_and_reads_selected_worksheet():
    import io

    content = io.BytesIO()
    with pd.ExcelWriter(content, engine="openpyxl") as writer:
        pd.DataFrame({"Date": ["2025-01-01"], "Amount": [3]}).to_excel(writer, sheet_name="Sales", index=False)
        pd.DataFrame({"Store": ["S1"], "Note": ["preserved"]}).to_excel(writer, sheet_name="Metadata", index=False)
    workbook = content.getvalue()
    assert uploads.excel_sheet_names(workbook) == ["Sales", "Metadata"]
    with pytest.raises(ValueError, match="Choose an Excel worksheet"):
        read_uploaded_dataset("retail.xlsx", workbook)
    loaded = read_uploaded_dataset("retail.xlsx", workbook, sheet_name="Metadata")
    assert loaded.to_dict("records") == [{"Store": "S1", "Note": "preserved"}]
    with pytest.raises(ValueError, match="not found"):
        read_uploaded_dataset("retail.xlsx", workbook, sheet_name="missing")


@pytest.mark.parametrize("content", [
    b'[{"Date":"2025-01-01","Amount":5,"Note":"original"}]',
    b'{"data":[{"Date":"2025-01-01","Amount":5,"Note":"original"}]}',
    b'{"Date":["2025-01-01"],"Amount":[5],"Note":["original"]}',
])
def test_structured_json_upload_forms_preserve_tabular_columns(content):
    loaded = read_uploaded_dataset("retail.json", content)
    assert list(loaded.columns) == ["Date", "Amount", "Note"]
    assert loaded.iloc[0]["Note"] == "original"


@pytest.mark.parametrize("extension", ["csv", "xlsx", "json"])
def test_all_supported_formats_reuse_forecasting_schema_validation(extension):
    import io

    source = pd.DataFrame({
        "sales_date": ["2025-01-01"], "location": ["A"], "sku": ["P"],
        "department": ["C"], "quantity": [3], "original_extra": ["preserve"],
    })
    if extension == "csv":
        content = source.to_csv(index=False).encode("utf-8")
    elif extension == "json":
        content = source.to_json(orient="records").encode("utf-8")
    else:
        workbook = io.BytesIO()
        source.to_excel(workbook, index=False, engine="openpyxl")
        content = workbook.getvalue()
    loaded = read_uploaded_dataset(f"retail.{extension}", content)
    assert "original_extra" in loaded.columns
    cleaned, summary = prepare_uploaded_dataset(loaded, suggest_column_mapping(loaded.columns), source_format=extension)
    assert list(cleaned.columns) == ["date", "store_id", "product_id", "category", "units_sold"]
    assert summary["source_schema"] == f"mapped_sales_{extension}"
    assert summary["ml_training_eligible"] is False


@pytest.mark.parametrize(("filename", "content", "message"), [
    ("bad.json", b"{broken", "JSON file is invalid"),
    ("bad.xlsx", b"not a workbook", "not a valid Excel workbook"),
    ("data.xls", b"legacy format", "Unsupported format"),
    ("wrong.csv", b"[{\"a\":1}]", "does not match"),
])
def test_corrupt_or_unsupported_uploads_fail_with_actionable_errors(filename, content, message):
    with pytest.raises(ValueError, match=message):
        read_uploaded_dataset(filename, content)


def test_upload_size_and_dataframe_memory_limits_are_enforced(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", 8)
    with pytest.raises(ValueError, match="200 MB"):
        read_uploaded_dataset("too-large.csv", b"a,b\n1,2\n" * 2)
    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", 200)
    monkeypatch.setattr(uploads, "MAX_FRAME_MEMORY_BYTES", 1)
    with pytest.raises(ValueError, match="512 MB processing-memory"):
        read_uploaded_dataset("small.csv", b"a,b\n1,2\n")


def test_dashboard_renders_dataset_choice_and_upload_state():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("dashboard.py", default_timeout=30).run()
    assert not app.exception
    assert [element.value for element in app.title] == ["RetailIQ"]
    assert app.radio[0].label == "Navigate"
    assert "Dataset Manager" in app.radio[0].options

    upload_state = app.radio[0].set_value("Dataset Manager").run()
    assert not upload_state.exception
    assert upload_state.radio[0].value == "Dataset Manager"
    assert upload_state.get("file_uploader")
    assert any("Upload a CSV, .xlsx workbook, or structured JSON" in element.value for element in upload_state.info)
