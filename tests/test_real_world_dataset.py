import pandas as pd

from data.uci_online_retail_ii import prepare_online_retail_ii
from ml_studio import fingerprint_sales
from ml_studio import fingerprint_sales


def test_online_retail_ii_cleaning_keeps_distinct_items_and_builds_one_daily_series(tmp_path):
    valid_a = {
        "Invoice": "10001", "StockCode": "A", "Description": "Item A", "Quantity": 2,
        "InvoiceDate": "2009-12-01 09:00:00", "Price": 1.0, "Customer ID": 1, "Country": "UK",
    }
    rows = [
        valid_a,
        {**valid_a, "StockCode": "B", "Description": "Item B", "Quantity": 3},
        valid_a.copy(),
        {**valid_a, "Invoice": "C10002", "Quantity": -1},
        {**valid_a, "Invoice": "10003", "Quantity": -1},
        {**valid_a, "Invoice": "10004", "Country": None},
        {**valid_a, "Invoice": "10005", "InvoiceDate": "not a date"},
        {**valid_a, "Invoice": "10006", "Quantity": 0},
        {**valid_a, "Invoice": "10007", "Price": -1},
    ]
    next_day = {**valid_a, "Invoice": "10008", "InvoiceDate": "2009-12-03 11:00:00", "Quantity": 1}
    workbook = tmp_path / "uci_fixture.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="Year 2009-2010", index=False)
        pd.DataFrame([next_day]).to_excel(writer, sheet_name="Year 2010-2011", index=False)

    daily, quality = prepare_online_retail_ii(workbook)

    assert quality["source_row_count"] == 10
    assert quality["exact_duplicate_rows"] == 1
    assert quality["retained_transaction_rows"] == 3
    assert len(daily) == 3  # The no-transaction calendar day is retained as zero.
    assert daily["units_sold"].tolist() == [5.0, 0.0, 1.0]
    assert daily["store_id"].nunique() == 1
    assert daily["store_id"].iloc[0] == "uci_online_retail_ii_all_countries"
    assert daily["product_id"].eq("all_products").all()


def test_dataset_fingerprint_is_stable_across_sqlite_numeric_round_trip():
    integer_units = pd.DataFrame({
        "date": ["2020-01-01"], "store_id": ["one_series"], "product_id": ["all_products"],
        "category": ["all_products"], "units_sold": [12],
    })
    float_units = integer_units.assign(units_sold=12.0)
    assert fingerprint_sales(integer_units) == fingerprint_sales(float_units)
