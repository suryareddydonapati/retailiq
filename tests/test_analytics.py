import numpy as np
import pandas as pd

from analytics import calculate_kpis, filter_data, infer_columns, observations_by_series, quality_report
from data.load import make_synthetic_business_transactions


def fixture_sales():
    return pd.DataFrame({
        "Order Date": ["2025-01-01", "2025-01-01", "2025-02-01"],
        "Store": ["A", "B", "A"], "Category": ["Food", "Food", "Home"],
        "SKU": ["x", "y", "x"], "Quantity": [2, -1, 1], "UnitPrice": [5, 4, 7],
        "InvoiceNo": ["i1", "i2", "i3"], "Rating": [4, 3, None],
        "Payment Method": ["Cash", "Card", "Cash"], "Returned": [False, True, False],
    })


def test_kpis_are_dynamic_and_explain_currency_and_returns():
    frame = fixture_sales()
    kpis = calculate_kpis(frame)
    assert kpis["revenue"] == 13
    assert kpis["transactions"] == 3
    assert kpis["units_sold"] == 2
    assert kpis["unique_products"] == 2
    assert kpis["unique_stores"] == 2
    assert kpis["average_rating"] == 3.5
    assert kpis["return_rate"] == 1 / 3
    assert "not inferred" in kpis["currency_note"]


def test_missing_columns_are_unavailable_not_fabricated():
    frame = pd.DataFrame({"note": ["hello"], "value": [9]})
    kpis = calculate_kpis(frame)
    assert kpis["revenue"] is None
    assert kpis["transactions"] is None
    assert kpis["units_sold"] is None
    assert kpis["unique_stores"] is None
    assert kpis["return_rate"] is None
    assert infer_columns(frame)["date"] is None
    assert kpis["metric_status"]["revenue"] == "unsupported"


def test_missing_values_zeroes_and_empty_filters_have_distinct_statuses():
    missing = pd.DataFrame({"Total_Sales": [None, None], "Quantity_Sold": [None, None]})
    zero = pd.DataFrame({"Total_Sales": [0, 0], "Quantity_Sold": [0, 0]})
    assert calculate_kpis(missing)["metric_status"]["revenue"] == "missing_values"
    assert calculate_kpis(zero)["revenue"] == 0
    assert calculate_kpis(zero)["metric_status"]["revenue"] == "available"
    empty = calculate_kpis(zero.iloc[0:0])
    assert empty["revenue"] is None
    assert empty["metric_status"]["revenue"] == "empty_filtered"


def test_all_missing_count_and_return_fields_are_not_reported_as_zero():
    frame = pd.DataFrame({
        "Transaction_ID": [None, None], "Store_ID": [None, None],
        "Product_Name": [None, None], "Returned": [None, None],
        "Quantity_Sold": [None, None],
    })
    result = calculate_kpis(frame)
    assert result["transactions"] is None
    assert result["unique_stores"] is None
    assert result["unique_products"] is None
    assert result["return_rate"] is None
    assert result["metric_status"]["transactions"] == "missing_values"
    assert result["metric_status"]["return_rate"] == "missing_values"


def test_grocery_transaction_headers_are_recognized():
    frame = pd.DataFrame(columns=[
        "Transaction_ID", "Date", "Store_ID", "Store_Location", "Product_Name",
        "Product_Category", "Quantity_Sold", "Unit_Price", "Discount_Percent",
        "Total_Sales", "Payment_Mode", "Customer_Rating", "Returned",
    ])
    assert infer_columns(frame) == {
        "date": "Date", "store": "Store_ID", "store_location": "Store_Location",
        "category": "Product_Category", "product": "Product_Name",
        "units": "Quantity_Sold", "revenue": "Total_Sales", "price": "Unit_Price",
        "transaction": "Transaction_ID", "payment": "Payment_Mode",
        "discount": "Discount_Percent", "rating": "Customer_Rating", "return": "Returned",
    }


def test_synthetic_business_demo_kpis_match_source_records():
    generated = make_synthetic_business_transactions()
    frame = pd.read_csv("data/sample_datasets/synthetic_retail_business_demo.csv", parse_dates=["Date"])
    pd.testing.assert_frame_equal(frame, generated)
    assert len(frame) >= 5000
    assert frame["Transaction_ID"].nunique() == len(frame)
    assert frame.groupby("Store_ID")["Store_Location"].nunique().max() == 1
    expected_sales = (frame["Quantity_Sold"] * frame["Unit_Price"] * (1 - frame["Discount_Percent"] / 100)).round(2)
    assert np.allclose(frame["Total_Sales"], expected_sales)
    kpis = calculate_kpis(frame)
    assert kpis["revenue"] == frame["Total_Sales"].sum()
    assert kpis["transactions"] == len(frame)
    assert kpis["units_sold"] == frame["Quantity_Sold"].sum()
    assert kpis["unique_products"] == frame["Product_Name"].nunique()
    assert kpis["unique_stores"] == frame["Store_ID"].nunique()
    assert kpis["average_rating"] == frame["Customer_Rating"].mean()
    assert kpis["return_rate"] == frame["Returned"].mean()


def test_filters_apply_date_store_category_and_product():
    frame = fixture_sales()
    columns = infer_columns(frame)
    filtered = filter_data(frame, columns, start_date="2025-01-01", end_date="2025-01-31",
                           stores=["A"], categories=["Food"], products=["x"])
    assert len(filtered) == 1
    assert filtered.iloc[0]["Store"] == "A"
    assert filter_data(frame, columns, stores=[]).empty


def test_sparse_dataset_quality_and_history_reports():
    frame = pd.DataFrame({
        "date": ["2025-01-01", "not-a-date", None], "store_id": ["A", "A", "B"],
        "product_id": ["P", "P", "Q"], "category": ["C", "C", "C"], "units_sold": [1, "many", None],
    })
    report = quality_report(frame)
    series = observations_by_series(frame)
    assert report["missing_cells"] == 2
    assert report["duplicate_rows"] == 0
    assert report["invalid_by_column"]["date"] == 1
    assert report["invalid_by_column"]["units_sold"] == 1
    assert len(series) == 1
    assert series.iloc[0]["observations"] == 1


def test_detects_one_store_assigned_to_multiple_locations():
    frame = pd.DataFrame({"store_id": ["A", "A"], "location": ["North", "South"]})
    assert quality_report(frame)["inconsistent_store_assignments"] == 1


def test_dashboard_renders_navigation_and_analytics_without_model():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("dashboard.py", default_timeout=30).run()
    assert not app.exception
    assert [element.value for element in app.title] == ["RetailIQ"]
    assert "Business Overview" in app.radio[0].options
    assert any("Recorded sales revenue" in item.label for item in app.metric)
    assert app.selectbox[0].value == "business_demo"
    assert any("6,000" in item.value for item in app.info)
    displayed = {item.label: item.value for item in app.metric}
    assert displayed["Transactions"] == "6,000"
    assert displayed["Unique stores"] == "4"
    assert displayed["Unique products"] == "12"
    assert displayed["Recorded sales revenue"] not in {"Unavailable", "Missing values", "No records"}

    forecast_view = app.selectbox[0].set_value("forecast_demo").run()
    assert not forecast_view.exception
    assert any("Synthetic Forecasting Demo" in item.value for item in forecast_view.info)
    forecast_metrics = {item.label: item.value for item in forecast_view.metric}
    assert forecast_metrics["Recorded sales revenue"] == "Unavailable"
    assert any("Needs a revenue column" in item.value for item in forecast_view.caption)
    business_view = forecast_view.selectbox[0].set_value("business_demo").run()
    assert not business_view.exception
    assert any("Synthetic Retail Business Demo" in item.value for item in business_view.info)

    # Filter state is scoped to the selected dataset and reset explicitly.
    empty_view = business_view.multiselect[0].set_value([]).run()
    assert any("0 of 6,000 records match" in item.value for item in empty_view.caption)
    assert all(item.value == "No records" for item in empty_view.metric)
    reset_view = next(button for button in empty_view.button if button.label == "Reset filters").click().run()
    assert not reset_view.exception
    assert any("6,000 of 6,000 records match" in item.value for item in reset_view.caption)
    page = app.radio[0].set_value("Dataset Manager").run()
    assert not page.exception
    assert any("Upload a retail data file" in item.label for item in page.get("file_uploader"))
    for destination in ("Sales Analytics", "Data Quality", "ML Evaluation", "Demand Forecasting"):
        page = app.radio[0].set_value(destination).run()
        assert not page.exception
