"""Load licensed transaction exports or create a clearly synthetic demo set."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.clean import clean_sales, transactions_to_daily_sales

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "raw" / "online_retail.xlsx"


def load_sales(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load UCI Excel or a normalized CSV/XLSX, then validate and clean it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See README.md for the licensed UCI option "
            "or run `python train.py --source synthetic` for a labeled demo."
        )
    frame = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    if {"InvoiceNo", "InvoiceDate", "Quantity", "Country"}.issubset(frame.columns):
        frame = transactions_to_daily_sales(frame)
    return clean_sales(frame)


def make_synthetic_sales(days: int = 900, seed: int = 7) -> pd.DataFrame:
    """Return deterministic fictional daily sales; never sourced from a retailer."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    rows: list[dict[str, object]] = []
    store_levels = {"North": 85, "Central": 120, "South": 68}
    for store, level in store_levels.items():
        for i, date in enumerate(dates):
            weekly = 1 + 0.16 * np.sin(2 * np.pi * date.dayofweek / 7)
            yearly = 1 + 0.18 * np.sin(2 * np.pi * i / 365.25)
            holiday = 1.18 if date.month == 12 else 1.0
            lag_signal = 0.12 * np.sin(2 * np.pi * (i - 7) / 30)
            noise = rng.normal(0, 9)
            units = max(0, round(level * weekly * yearly * holiday + lag_signal * level + noise))
            rows.append({
                "date": date, "store_id": store, "product_id": "all_products",
                "category": "general", "units_sold": float(units),
            })
    return clean_sales(pd.DataFrame(rows))


def make_synthetic_business_transactions(records: int = 6000, seed: int = 41) -> pd.DataFrame:
    """Generate clearly fictional transaction rows for the business dashboard demo.

    Returned units and sales amounts are negative, so net units and revenue are
    consistent with a full reversal at the recorded price and discount.
    """
    if records < 1:
        raise ValueError("records must be at least 1")
    rng = np.random.default_rng(seed)
    store_locations = {
        "ST-001": "North District",
        "ST-002": "Central Market",
        "ST-003": "South Plaza",
        "ST-004": "Riverside",
    }
    products = [
        ("Apples 1kg", "Produce", 3.49), ("Bananas 1kg", "Produce", 2.19),
        ("Whole Milk 1L", "Dairy", 1.89), ("Cheddar Cheese 250g", "Dairy", 4.79),
        ("Wholegrain Bread", "Bakery", 2.69), ("Croissants 4-pack", "Bakery", 3.99),
        ("Pasta 500g", "Pantry", 1.59), ("Olive Oil 500ml", "Pantry", 8.49),
        ("Ground Coffee 250g", "Beverages", 6.99), ("Orange Juice 1L", "Beverages", 3.29),
        ("Dish Soap 750ml", "Household", 3.79), ("Paper Towels 6-pack", "Household", 5.49),
    ]
    product_index = rng.integers(0, len(products), size=records)
    chosen_products = [products[i] for i in product_index]
    unit_prices = np.array([row[2] for row in chosen_products])
    quantities = rng.integers(1, 9, size=records)
    returned = rng.random(records) < 0.035
    signed_quantities = np.where(returned, -quantities, quantities)
    discounts = rng.choice([0, 5, 10, 15, 20], size=records, p=[0.48, 0.2, 0.18, 0.09, 0.05])
    sales = np.round(signed_quantities * unit_prices * (1 - discounts / 100), 2)
    dates = pd.to_datetime(rng.integers(
        pd.Timestamp("2024-01-01").value // 10**9,
        pd.Timestamp("2025-12-31").value // 10**9,
        size=records,
    ), unit="s").normalize()
    store_ids = rng.choice(list(store_locations), size=records, p=[0.28, 0.3, 0.24, 0.18])
    ratings = np.round(rng.choice(np.arange(2.5, 5.1, 0.1), size=records,
                                  p=None), 1)
    # Low ratings are more common on returned transactions, while still synthetic.
    ratings[returned] = np.round(rng.uniform(2.5, 3.9, size=int(returned.sum())), 1)
    frame = pd.DataFrame({
        "Transaction_ID": [f"TXN-{i:07d}" for i in range(1, records + 1)],
        "Date": dates,
        "Store_ID": store_ids,
        "Store_Location": [store_locations[store_id] for store_id in store_ids],
        "Product_Name": [row[0] for row in chosen_products],
        "Product_Category": [row[1] for row in chosen_products],
        "Quantity_Sold": signed_quantities,
        "Unit_Price": unit_prices,
        "Discount_Percent": discounts.astype(float),
        "Total_Sales": sales,
        "Payment_Mode": rng.choice(["Card", "Cash", "Mobile Pay", "Gift Card"], size=records,
                                    p=[0.54, 0.2, 0.21, 0.05]),
        "Customer_Rating": ratings,
        "Returned": returned,
    })
    return frame.sort_values(["Date", "Transaction_ID"]).reset_index(drop=True)
