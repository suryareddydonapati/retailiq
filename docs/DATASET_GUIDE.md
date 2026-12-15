# Dataset guide

All CSVs in `data/sample_datasets/` were generated locally for software testing. They are **synthetic** and do not represent observed stores, products, or customer demand. No source attribution should describe them as real retail data.

## Normalized sales schema

| Column | Required | Meaning | Example |
|---|---|---|---|
| `date` | yes | Sales date; parseable by pandas | `2024-01-01` |
| `store_id` | yes | Store/location/country identifier | `North` |
| `product_id` | yes | Product or SKU identifier | `P-001` |
| `category` | yes | Product category | `Grocery` |
| `units_sold` | yes | Finite numeric unit count | `42` |

Other input headers can be mapped with common aliases such as `sales_date`, `location`, `sku`, `department`, and `quantity`. Every canonical field must map to a distinct source column. If a file has UCI Online Retail transaction headers (`InvoiceNo`, `InvoiceDate`, `Quantity`, `Country`), the preview uses the existing transaction adapter, aggregates by country/date, excludes cancellations and nonpositive quantities, and labels the source by schema only. That shape does not prove the data came from UCI.

## Cleaning decisions

- Empty file, missing required mapped field, absent source column, or repeated mapping: fail with an actionable message.
- Invalid dates, nonnumeric/nonfinite targets, null dimensions, and blank dimensions: discarded by `clean_sales()`; summary counters explain detected issues.
- Exact duplicate records: one copy is retained.
- Multiple valid rows for the same date/store/product/category: units are summed as daily aggregation.
- Extreme positive targets: retained for review; they are not automatically clipped as outliers.
- Lag creation removes the first seven rows of each store/product series. At least 20 feature dates are required by the current chronological splitter. A preview can succeed while readiness is false.
- Uploads are not written to SQLite, do not overwrite model artifacts, and do not append model-run or prediction rows.

## Synthetic test files

| File | Contents | Expected behavior |
|---|---|---|
| `valid_retail_synthetic.csv` | 100 dates × 3 fictional stores, normalized fields | Map automatically, clean, and be forecast-ready |
| `missing_values.csv` | Missing target and store values | Count affected rows; drop unusable rows and show a cleaning warning |
| `duplicate_records.csv` | Three repeated rows | Count exact duplicates and deduplicate before daily aggregation |
| `invalid_data_types.csv` | Unparseable date and nonnumeric target | Count invalid values; invalid rows are removed when other rows remain |
| `missing_required_columns.csv` | No `category` column | Mapping validation fails and asks for a category source |
| `insufficient_history.csv` | 18 days × 3 stores | Show preview but mark not ready because lagging leaves too few feature dates |
| `synthetic_retail_business_demo.csv` | 6,000 fictional grocery transactions with transaction IDs, dates, stores/locations, products/categories, signed quantities, unit prices, discounts, recorded sales, payment modes, ratings, and return flags | Selected by default for Business Overview; all business KPIs can be calculated directly from its source columns. Returned quantities and amounts are negative reversals. |

The original daily forecast demo is a separate source option in the sidebar. It remains available for lag and model practice and is not rewritten into the transaction demo. Choose an active dataset in the sidebar to synchronize the view across pages. Uploads are stored in the current Streamlit session and remain available when moving between pages. The filter controls are isolated by dataset; **Reset filters** restores the date and dimension filters for the active source.

## Try a file in the dashboard

1. Start the UI with `streamlit run dashboard.py`.
2. Open **Dataset Manager** and select a file under `data/sample_datasets/`.
3. Review the original columns, then optionally expand the forecasting field mapping.
4. Click **Validate forecasting suitability** to validate the separate normalized copy.
5. Repeat with each table entry above. The trainer and database are not changed by these actions.

You can also inspect a sample without starting the UI:

```bash
python -c "import pandas as pd; from data.uploads import prepare_uploaded_dataset; f=pd.read_csv('data/sample_datasets/valid_retail_synthetic.csv'); clean, summary=prepare_uploaded_dataset(f); print(clean.head()); print(summary)"
```

## Licensed external data

For an external dataset, read its license, terms, attribution requirements, and redistribution rules from its original publisher before downloading or committing any data. Store private/raw licensed files under `data/raw/`; that directory is ignored by Git. Keep the data source name and license details with your local workflow. Never label the included synthetic samples as public or licensed source data.
