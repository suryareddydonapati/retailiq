# Code walkthrough

This guide follows one row from CSV to forecast so the code is easier to explore than reading every file at once.

## Root files

- `dashboard.py` — Streamlit entry point. `render_dataset_manager()` selects the fictional demo or upload option. A selected CSV is read with pandas, displayed with its column types and missing counts, then passed to `prepare_uploaded_dataset()` after the user clicks Validate. Preview state is stored in Streamlit session state. The later forecast form sends a JSON request to the API. It currently supplies lag values manually.
- `api.py` — Defines the FastAPI application and Pydantic request/response models. `predict_endpoint()` accepts `POST /predict`; `predict()` loads the artifact, builds the feature row, predicts, and saves a prediction. `health()` and `metrics()` report service/artifact status. These routes do not yet validate store membership or provide a consistent structured error response for every runtime problem.
- `train.py` — `make_preprocessor()` creates imputing/scaling/one-hot steps. `split_chronologically()` divides feature rows at a date boundary. `train_and_evaluate()` compares the naive lag 1 baseline and three sklearn models, writes an artifact and diagnostics, then records the run. Existing reliability exercises are catalogued separately; do not assume every design choice is correct.
- `features.py` — `build_features()` sorts by store/product and shifts target rows to calculate lag 1 and lag 7. `feature_row()` creates matching features for a single API request.
- `evaluate.py` — Computes MAE/RMSE, summarizes unusual values for review, and creates comparison, prediction, and residual charts.
- `requirements.txt` — Exact direct dependency versions used for the V1 environment snapshot. Run `python -m pip check` after installation to check resolver consistency.
- `.gitignore` — Keeps local data, model artifacts, generated reports, environment files, and caches out of Git. The separately backed-up local state is recoverable through the restore instructions.

## Data package

- `data/load.py` — Loads sales and creates `make_synthetic_sales()`. Synthetic rows are fictional and must remain labelled as such.
- `data/clean.py` — `clean_sales()` checks required columns, parses/normalizes values, drops invalid rows and exact duplicates, then sums repeated date/store/product/category records. Outliers are retained for review. `transactions_to_daily_sales()` adapts transaction-style input and excludes cancellations and nonpositive quantities.
- `data/uploads.py` — `suggest_column_mapping()` recognizes common retail column names. `normalize_uploaded_frame()` maps headers and rejects missing or repeated mappings. `prepare_uploaded_dataset()` returns cleaned rows plus a transparent summary. It has no SQLite or artifact write calls. `forecast_ready` means the current feature builder yields at least 20 distinct feature dates; it does not guarantee every future training step will succeed.
- `data/db.py` — `connect()` creates three tables when needed. `save_sales()` replaces the sales table; `save_model_run()` and `save_prediction()` append records. That replacement behavior is why the upload preview deliberately never invokes persistence.
- `data/sample_datasets/` — Fictional CSV fixtures for trying successful and invalid upload cases; see `DATASET_GUIDE.md`.

## Tests

- `tests/test_pipeline.py` checks schema errors, cleaning decisions, transaction adaptation, lag correctness, chronological splitting, and artifact creation.
- `tests/test_api.py` trains a temporary model, then checks health, metrics, a valid prediction, and request validation.
- `tests/test_uploads.py` checks column aliases/mapping, valid and malformed samples, cleaning summaries, empty input, and the forecast-readiness threshold.

## Suggested reading order

1. Run the app and open the dataset expander.
2. Read `data/uploads.py` while trying `valid_retail_synthetic.csv`.
3. Follow the call into `data/clean.py` and compare the output summary.
4. Read `features.py`, then `train.py` and `evaluate.py`.
5. Follow the dashboard's request into `api.py`, then `data/db.py`.
6. Use `DEBUGGING_GUIDE.md` to reproduce a known reliability issue before changing it.
