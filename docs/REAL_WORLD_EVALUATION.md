# V1.7 Real-World Evaluation — UCI Online Retail II

## Dataset and provenance

The source is the official [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii), cited as Chen, D. (2012), DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). UCI licenses it under **CC BY 4.0**; attribution is required. The downloaded workbook is 45,622,278 bytes with SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.

The workbook contains **1,067,371 transaction rows** across two sheets: 525,461 in `Year 2009-2010` and 541,910 in `Year 2010-2011`. Its observed date range is **2009-12-01 through 2011-12-09**. The dataset describes a UK-based, non-store retailer; it does not contain physical store identifiers.

| Cleaning check | Actual rows / result |
| --- | ---: |
| Exact duplicate full source rows removed | 34,335 |
| Cancellation invoices (`Invoice` begins with C), after exact deduplication | 19,104 |
| Missing `Customer ID` (not required for this forecast) | 243,007 |
| Missing `Description` (not required for this forecast) | 4,382 |
| Missing or invalid date / missing country | 0 / 0 |
| Missing, invalid, zero or negative quantity | 22,496 |
| Missing or negative unit price | 5 |
| Retained transactions after all required checks | 1,010,534 |
| Canonical daily observations, including zero-transaction days | 739 |

Quality flag counts can overlap (for example, a cancellation can also have negative quantity). The 22,502 rows excluded after deduplication are the union of invalid rows, not the sum of overlapping flags. `Customer ID` and `Description` are not modeling inputs, so their missing values are recorded but do not cause otherwise usable transaction rows to be dropped.

## Preparation assumptions

- Remove exact duplicates only when every original source column matches. Product/customer fields are retained during this check so different items with the same date, quantity, country, and price are not mistakenly collapsed.
- Exclude cancellation invoices and rows with missing, invalid, zero, or negative quantity. Returns are not netted against positive sales: the target is positive units sold, not net units after returns.
- Exclude rows with an invalid date, missing country, or missing/negative unit price. Unit price is used only as a validity check; price, revenue, customers, descriptions, and products are not forecasting features. A zero price is allowed.
- Sum retained positive quantities by calendar day across all countries. Insert zero for calendar dates with no retained transactions.
- Use one explicit whole-dataset series ID (`uci_online_retail_ii_all_countries`) and `all_products`. These are compatibility values for RetailIQ's existing schema, not claims that the data contains a store or supports product-level forecasts.

The cleaned file is [online_retail_ii_daily.csv](../data/real_world/online_retail_ii_daily.csv); the reproducible quality summary is [online_retail_ii_quality.json](../data/real_world/online_retail_ii_quality.json). To recreate them from the source workbook:

```bash
mkdir -p data/raw
curl --fail --location 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip' --output data/raw/online_retail_ii.zip
unzip -o data/raw/online_retail_ii.zip -d data/raw
conda run -n retailiq python scripts/prepare_uci_online_retail_ii.py
```

The original UCI ZIP and workbook are kept locally under ignored `data/raw/`; the compact daily series and provenance summary are versioned.

## Evaluation method

All models use the same six supported inputs: previous-day units, units seven days earlier, and sine/cosine encodings for weekday and day of year. The data is sorted by date and split chronologically. The first **468** feature rows fit each candidate; the next **117** dates select the model. The untouched final **147** dates begin **2011-07-16**. The selected model is then refit on the combined 585 pre-holdout rows. The validation period begins **2011-03-21**. Preprocessing and scaling are fit inside each model pipeline using only its training partition.

This is a one-day-ahead rolling evaluation: a prediction can use the actual prior-day and prior-week observations available by that forecast date. It does not measure recursive multi-week forecasting. The naive baseline copies lag 1. Baseline improvement is `(naive holdout MAE − model holdout MAE) / naive holdout MAE × 100`; positive values indicate lower MAE than the baseline. Fit time is the measured sum of validation fit and pre-holdout refit, excluding data preparation and plotting.

## Holdout results

The validation period selected **RandomForestRegressor** (validation MAE 4,236.92 units/day). Final metrics below were computed once on the later holdout. Values are actual units per day for the single all-country total.

| Model | Holdout MAE | Holdout RMSE | MAE improvement vs naive | Fit time |
| --- | ---: | ---: | ---: | ---: |
| Naive lag 1 | 11,948.01 | 15,110.34 | 0.00% | 0.000 s |
| KNN | 6,922.46 | 10,868.92 | 42.06% | 0.003 s |
| Random Forest | **6,339.19** | **10,056.16** | **46.94%** | 0.132 s |
| MLP | 8,572.00 | 12,738.67 | 28.26% | 0.162 s |

Random Forest's holdout residuals (actual minus predicted) have mean **+564.10 units**, standard deviation **10,040.32**, and maximum absolute residual **71,768.94**. The positive mean indicates modest underprediction on average; the large maximum error shows that atypical days remain difficult. Per-observation selected-model residuals are in [online_retail_ii_holdout_residuals.csv](../data/real_world/online_retail_ii_holdout_residuals.csv) and downloadable from ML Evaluation.

### MLP convergence check

At the original 600-iteration setting, scikit-learn emitted a real `ConvergenceWarning` because `lbfgs` reached its iteration limit. The warning was not suppressed. Increasing the bound to 1,000 produced convergence in **869 iterations** with no warning on the final run. The converged MLP remained less accurate than Random Forest on validation and holdout; convergence does not imply that it is the best model.

## Integration and checks

- The real-world daily series is available as **UCI Online Retail II (real-world daily total)** in ML Studio. It uses the existing readiness checks, chronological split, model registry, activation compatibility check, and prediction API.
- ML Evaluation shows the saved UCI benchmark beside the active model's results, including errors, baseline improvement, fit time, residual summary, and provenance.
- Trained and activated the four candidates, verified the training data fingerprint after SQLite round-trip, then called FastAPI `/predict`: **HTTP 200**, forecast date 2011-12-10, model Random Forest, predicted 57.2 daily units. That one forecast is a workflow check, not an accuracy claim.
- The UCI evaluation uses a separate registry database and does not replace the V1.6 shared model or its synthetic fixtures.

To reproduce the benchmark and its activation/API check after preparing the daily file:

```bash
conda run -n retailiq python scripts/evaluate_real_world.py
```

The generated results are stored in [online_retail_ii_evaluation.json](../data/real_world/online_retail_ii_evaluation.json) and read by ML Evaluation.

## Limitations

- This is one historical retailer and one aggregate series. It does not establish performance for other businesses, stores, products, or future market conditions.
- Zero-filling dates with no retained transactions assumes no recorded transactions means zero units sold. The source does not establish whether every such date represents a normal operating day.
- Returns and cancellations are excluded, so the target is positive units sold rather than net demand or inventory movement.
- Evaluation covers 147 later dates and one-step rolling predictions. It does not cover recursive long-horizon error, uncertainty intervals, seasonality across many years, or external drivers such as holidays and promotions.
- MAE/RMSE are in units per day and can be dominated by unusually high-volume days. The retained extremes were not clipped.
- The benchmark records training durations for this machine and run; they are not portable performance guarantees.
