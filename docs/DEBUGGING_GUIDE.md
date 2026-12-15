# Backend debugging guide: V1.2 exercises, V1.5 resolution log

The first section records the original V1.2 backend issues and their reproduction steps. The V1.5 resolution log at the end records the fixes completed on the backend debugging branch, their beginner-friendly explanations, and verification coverage. “Problem code” excerpts refer to the original behavior; line positions can move, so search for the named function or expression.

## 1. Model selection ignores the naive baseline

1. **File/function:** `train.py`, `train_and_evaluate()`.
2. **Problem code:** `predictions` starts with `{"Naive lag_1": ...}` and the `metrics` dictionary contains it, but the selector is `best_name = min(models, key=lambda name: metrics[name]["mae"])`. The diagnostic plot helper in `evaluate.py`, `save_diagnostic_plots()`, also finds its “best” label across every prediction, including the baseline.
3. **Why:** `models` contains only KNN, Random Forest, and MLP. The dictionary used for selection omits `Naive lag_1`, even though it was evaluated. An estimator can therefore be saved as selected even when the simple baseline has lower MAE.
4. **Reproduce:** Train with `make_synthetic_sales()`; compare `result["model_name"]` with the minimum-MAE name in `result["metrics"]`. Use data/configuration where lag 1 is hard to beat, or unit-test the selection helper with a synthetic metric dictionary where baseline is the winner.
5. **Expected:** The selected production predictor is the lowest-MAE option among baseline and estimators; if the baseline wins, artifact and chart labels should say so, and inference must be able to serve it.
6. **Suggested fix/debug exercise:** First write a small pure selector that accepts metrics and model candidates. Decide how a non-fitted baseline is represented for inference. Then update the selection and artifact shape together, rather than just changing the `min()` expression.
7. **Automated test:** Feed metrics where `Naive lag_1` has the smallest MAE and assert selection reports the baseline and an artifact can produce predictions for it.

## 2. Unknown store IDs are accepted

1. **File/function:** `api.py`, `PredictionRequest` and `predict()`; feature encoding is created in `train.py`, `make_preprocessor()`.
2. **Problem code:** `store_id: str = Field(min_length=1, max_length=120)` checks only text length. The categorical encoder is `OneHotEncoder(handle_unknown="ignore", ...)`.
3. **Why:** Pydantic does not know which stores are present in the training data. The encoder silently converts an unseen store to an all-zero category representation, resulting in a plausible-looking prediction rather than a clear validation response.
4. **Reproduce:** Train on the synthetic demo (stores include North, Central, South), then call `POST /predict` with `store_id: "Atlantis"` and valid lags. Current API may return 200.
5. **Expected:** Reject an unknown store with HTTP 422 (or a clearly documented 4xx) and an actionable message; known IDs continue to work.
6. **Suggested fix/debug exercise:** Decide where to store the training category vocabulary in the artifact and validate against it. Consider whitespace-only IDs and case sensitivity. Avoid silently hard-coding demo store names.
7. **Automated test:** Through FastAPI `TestClient`, confirm a trained known store predicts and an unknown store receives the chosen 4xx response.

## 3. Dataset provenance can be mislabeled

1. **File/function:** `train.py`, `main()`.
2. **Problem code:** For every non-synthetic source, `source = "synthetic_demo" if args.source == "synthetic" else f"uci:{args.data.name}"`.
3. **Why:** `load_sales()` accepts normalized sales CSVs as well as transaction data, while the CLI source choice is only `uci` or `synthetic`. A user-supplied normalized CSV passed through `--data` is therefore recorded as `uci:<filename>` whether it came from UCI or not.
4. **Reproduce:** Call the CLI with a normalized synthetic CSV using `--source uci --data path/to/file.csv`, then inspect printed JSON, model artifact, SQLite `model_runs`, API `/metrics`, or dashboard source caption.
5. **Expected:** Provenance identifies the actual source and schema (for example, user-provided normalized CSV) without claiming a publisher that was not verified. Synthetic stays explicitly synthetic.
6. **Suggested fix/debug exercise:** Introduce an explicit source argument/metadata object and pass it unchanged from loading through artifact, DB, API, and UI. Avoid trying to infer licensing from column names.
7. **Automated test:** Train/load each source type and assert the same truthful source label appears in result, artifact, DB record, and `/metrics` response.

## 4. Forecast lags must be entered manually

1. **File/function:** `dashboard.py`, forecast form inside the main module; supporting feature construction is `features.py`, `feature_row()`.
2. **Problem code:** `lag1_default, lag7_default = 100.0, 100.0`, followed by number inputs for “Units sold yesterday” and “Units sold 7 days ago”. The API request requires both values.
3. **Why:** The interface uses arbitrary defaults and asks a person to supply the last observations even though SQLite holds sales history. A user can predict with values unrelated to the chosen store or date.
4. **Reproduce:** Change the selected store/date, leave both inputs at 100, and submit. The API will use those values without consulting historical sales.
5. **Expected:** For a known store/product/date, retrieve lag 1 and lag 7 from persisted history with clear behavior when dates/history are missing. Keep an explicit override only if it is a deliberate, labelled option.
6. **Suggested fix/debug exercise:** First define calendar-day and missing-day semantics. Write a query helper tested with a temporary SQLite DB, then connect the UI/API. Do not silently treat a missing sale date as zero unless that is the project’s declared policy.
7. **Automated test:** Seed daily history in a temporary DB; request a forecast date and assert values passed to the model equal the expected prior-day and prior-week values. Test missing history separately.

## 5. Model artifact and charts can disagree

1. **File/function:** `train.py`, `train_and_evaluate()` and `dashboard.py`, plot-loading code near the model comparison chart.
2. **Problem code:** Training accepts `artifact_path` and `out_dir`, writes to those arguments, but dashboard loads the model from `RETAILIQ_MODEL_PATH` and always reads chart files from imported `OUTPUTS_DIR`.
3. **Why:** With custom paths, the model and plots may describe different runs. A displayed chart can be stale even while the metric table comes from a new artifact.
4. **Reproduce:** Train using a temporary/custom `--artifact` and `out_dir` (or change `RETAILIQ_MODEL_PATH`) while leaving normal `outputs/` populated. Open the dashboard and compare plot timestamp/content with artifact `trained_at` and metrics.
5. **Expected:** Each model run's artifact and charts share a run identity and the UI loads diagnostics belonging to that artifact, or clearly reports missing diagnostics.
6. **Suggested fix/debug exercise:** Put run ID and output paths in artifact metadata. Use them in the dashboard and test the missing/stale-path cases. Avoid relying on a module constant when a custom artifact path is active.
7. **Automated test:** Train two distinct runs in separate directories, point the dashboard data loader at the second artifact, and assert its chart paths/metadata resolve only to the second run.

## 6. Failed training can leave database and artifact out of sync

1. **File/function:** `train.py`, `train_and_evaluate()`; persistence helpers in `data/db.py`, `save_sales()` and `save_model_run()`.
2. **Problem code:** `save_sales(sales, db_path)` executes at the start of training, before feature building, split checks, model fitting, artifact writing, and run insertion. `save_sales()` deletes existing sales before inserting the new rows. The artifact is dumped later and the model run is inserted afterward.
3. **Why:** If any later step fails, the previous sales rows have already been replaced but the old model artifact/run may still be active. A failure between artifact save and run insert can also leave a new artifact without a matching model_runs record.
4. **Reproduce:** Use an existing temporary DB and artifact. Call `train_and_evaluate()` with a frame too short for `split_chronologically()`; inspect `sales` and compare artifact/run rows before and after. The DB sales table will already have changed.
5. **Expected:** A failed training attempt leaves the previously active data/model/run state intact. Successful writes should be coordinated so the recorded active run describes the actual artifact.
6. **Suggested fix/debug exercise:** Snapshot row counts and artifact hash in a temporary test. Design transaction boundaries and write-to-temp-then-rename for artifacts. Think through rollback: filesystem writes and SQLite transactions do not automatically share one atomic transaction.
7. **Automated test:** Force training to raise after the preconditions, then assert old sales/model run rows and artifact hash remain unchanged.

## 7. Duplicate daily-panel expansion

1. **File/function:** `data/clean.py`, `transactions_to_daily_sales()`.
2. **Problem code:** The block that creates `countries`, `calendar`, and `panel`, then reindexes `result`, appears twice consecutively.
3. **Why:** The second expansion repeats work after the first already produced a complete date-country panel. It currently should preserve values, but wastes time/memory and obscures the intended single materialization step.
4. **Reproduce:** Call the function on a multi-country file with a long date span and profile it; compare the output against expected calendar days per country.
5. **Expected:** One panel expansion with the same daily rows and zero fill only on absent date-country pairs.
6. **Suggested fix/debug exercise:** Before removing a block, write a regression test with gaps for two countries and assert row count, zero-filled days, totals, and unique keys.
7. **Automated test:** Compare the output to the expected Cartesian date-country index and assert each country has every calendar day exactly once.

## 8. Neural-network optimizer documentation mismatch

1. **File/function:** `README.md`, interview Q&A discussing the optimizer for `MLPRegressor`.
2. **Problem text/code:** The README answer to question 18 says Adam is used, but `train.py`, `train_and_evaluate()`, configures `MLPRegressor(..., solver="lbfgs", ...)`.
3. **Why:** Documentation describes the default/common optimizer rather than the configured estimator. This teaches a candidate to report a model that did not run.
4. **Reproduce:** Search README for `Adam`; compare it with the `solver` argument in `train.py`.
5. **Expected:** Explain that this MLP has hidden sizes `(8, 4)`, ReLU hidden activation, squared-error regression loss, and the L-BFGS solver/optimizer; sklearn controls implementation details.
6. **Suggested fix/debug exercise:** Inspect the sklearn estimator's `get_params()` on a fitted pipeline and update the answer with a link/reference to the exact configured parameter.
7. **Automated test:** A lightweight documentation assertion can verify README mentions `lbfgs` and does not claim the configured estimator uses Adam; a clearer long-term option is a checked model configuration constant shared by code and docs.

## 9. API readiness and error handling

1. **File/function:** `api.py`, `health()`, `predict()`, `metrics()`.
2. **Problem code:** `health()` returns `{"status": "ok", "model_loaded": model is not None}` even if no model exists. `predict()` and `metrics()` handle a missing artifact, but `load_artifact()` directly calls `joblib.load()` for any existing file and does not handle corrupt/incompatible artifacts. SQLite failures in `save_prediction()` are also uncaught.
3. **Why:** “ok” can be read as prediction-ready although the model is missing. A damaged artifact or locked/unwritable DB can surface as an unstructured server error, making local debugging harder.
4. **Reproduce:** Point `RETAILIQ_MODEL_PATH` at a nonexistent path and inspect `/health`; then point it to a non-joblib file and request `/health` or `/metrics`. To test DB handling, use a path in a non-writable location or patch `save_prediction()` to raise in a test.
5. **Expected:** Health status distinguishes ready from degraded/unavailable; invalid artifacts and persistence failures return stable, useful API errors without leaking internals.
6. **Suggested fix/debug exercise:** Define what liveness versus readiness means, then use FastAPI exception handlers and narrow exception boundaries. Preserve useful server logs while returning safe client messages.
7. **Automated test:** Test missing artifact, corrupt artifact, valid prediction, and prediction persistence failure, asserting documented status/body shapes.

## 10. Direct training calls can bypass canonical cleaning

1. **File/function:** `train.py`, `train_and_evaluate()` and `data/clean.py`, `clean_sales()` / `transactions_to_daily_sales()`.
2. **Problem code:** `train_and_evaluate()` immediately calls `save_sales(sales, db_path)` and then `build_features(sales)`; it does not call `clean_sales()` or check that its argument is already normalized. `load_sales()` and `make_synthetic_sales()` currently clean their own output, but direct callers can skip those functions.
3. **Why:** Training silently depends on its caller to enforce the sales schema and duplicate-handling rules. A direct caller may pass repeated series/date rows or invalid values into persistence and feature construction, producing misleading rows or errors far from the source.
4. **Reproduce:** Call `train_and_evaluate()` directly with duplicate date/store/product rows and compare its saved sales and feature rows with a version passed through `clean_sales()` first.
5. **Expected:** The training boundary either validates a documented normalized-frame contract and fails early, or normalizes data once in an explicit shared entry point. Duplicate handling should be predictable.
6. **Suggested fix/debug exercise:** Trace every caller of `train_and_evaluate()`. Decide whether cleaning belongs in the loader or training boundary; avoid cleaning twice. Add a schema assertion before any persistence.
7. **Automated test:** Pass a deliberately malformed frame directly and assert a clear pre-persistence error. Pass a valid frame through every supported loading path and assert canonical rows match.

## How to work each exercise

For each issue, reproduce the behavior first, capture the observed response/output, write the test, then make one focused change. Re-run the focused test and full suite. Record what you expected, what happened, and why. Do not use the backup copy as a test database or overwrite the V1 archive.

## V1.5 resolution log

All ten issues are resolved in the V1.5 backend work. Their focused regression tests live in `tests/test_baseline_selection.py`, `tests/test_backend_reliability.py`, and `tests/test_api.py`.

### 1. Baseline-aware selection and artifact prediction

**Original code:** `best_name = min(models, key=lambda name: metrics[name]["mae"])`. This asked only the three learned models for a winner, even though baseline metrics were also calculated.

**Corrected code:** `best_name = min(selection_metrics, key=lambda name: selection_metrics[name]["mae"])`. `selection_metrics` includes `Naive lag_1` and each eligible fitted model. `NaiveLag1Predictor.predict()` returns the incoming `lag_1` values, so the baseline can be serialized in the same `pipeline` artifact slot and called through the same `.predict()` interface.

**Root cause / concept:** Calculating a score does not automatically make a candidate eligible for selection. The selector must use the full candidate collection. A fitted estimator is an object containing learned state; the baseline has no learned state, so a small serializable object gives it the same prediction contract.

Selection uses a chronological validation window. The final, later holdout is not used to choose a winner. After selection, learned estimators are refit on all pre-holdout dates; holdout metrics and plots are then produced for every candidate. The artifact stores the validation choice and holdout metrics separately.

### 2. Unknown stores

**Original code:** The request model checked only `Field(min_length=1, max_length=120)` and the encoder used `handle_unknown="ignore"`.

**Corrected code:** Training stores the observed `known_store_ids` in the artifact. `predict()` rejects a store outside that list with HTTP 422; the request validator trims whitespace and rejects blank IDs.

**Root cause / concept:** An encoder that ignores unknown categories prevents a crash but can hide a bad input. Persisting the categories observed during training makes validation data driven instead of hard-coded.

### 3. Dataset provenance

**Original code:** Every non-synthetic file was labeled `uci:<filename>`, even when the file was supplied by the user.

**Corrected code:** `source_label_for_file()` checks the input columns and reports a schema label plus file name. Synthetic input remains explicitly `synthetic_demo`. The same label flows into the result, artifact, SQLite run record, and API `/metrics` response.

**Root cause / concept:** A file's schema can be recognized from its columns; its publisher cannot be proven from its filename or schema. Provenance should record only evidence the program actually has.

### 4. Forecast history lookup

**Original code:** The dashboard prefilled `lag_1` and `lag_7` as `100.0`, and every request had to send those values.

**Corrected code:** API lag fields are optional as a pair. Without overrides, `read_calendar_lags()` looks up the exact prior calendar dates in stored data. With the dashboard override checkbox selected, both user-entered lags are sent. Missing dates produce an actionable 422 instead of silently substituting zero.

**Root cause / concept:** A convenient default is still an invented input. Looking up dates explicitly avoids conflating a missing record with a true recorded zero. The persisted forecast series in the current API is store-wide, matching the API's existing store-level request shape.

### 5. Artifact and chart run identity

**Original code:** Model artifacts could use a custom path, while the dashboard always loaded charts from the fixed `OUTPUTS_DIR`. Repeated training also overwrote chart filenames in a shared output directory.

**Corrected code:** Every run stores a `run_id` and explicit chart paths in its artifact. Diagnostic charts are written into a unique subdirectory under the requested output directory; the evaluation page reads the chart path from the active artifact and reports missing charts.

**Root cause / concept:** A global filename does not identify which training run produced a chart. Run-specific paths keep an older model artifact paired with its own diagnostics.

### 6. Failed training state

**Original code:** `save_sales()` replaced database rows before validation and fitting; the artifact and model-run row were written later in separate steps.

**Corrected code:** Training cleans, validates, fits, writes charts, and stages the serialized artifact before persistence. `commit_training_state()` begins a SQLite transaction, updates sales and run rows, promotes the staged artifact with `os.replace()`, and rolls back/restores the prior artifact if a write raises.

**Root cause / concept:** SQLite transactions protect database changes, while a file is outside that transaction. The helper coordinates them for ordinary Python exceptions using rollback and an artifact backup. A sudden machine or process failure between filesystem and database operations is still outside a true cross-resource transaction guarantee.

### 7. Duplicate panel expansion

**Original code:** `transactions_to_daily_sales()` built and reindexed the same calendar-by-country panel twice.

**Corrected code:** It creates the complete panel once. The regression test checks every date-country pair, zero-filled missing pairs, and the total units.

**Root cause / concept:** The second expansion did not add information; it repeated allocation and made the transformation harder to follow. A test of exact output shape protects the intended single expansion.

### 8. MLP optimizer documentation

**Original text:** The README asked what role Adam plays, while the configured `MLPRegressor` used `solver="lbfgs"`.

**Corrected text:** The README now describes the configured L-BFGS solver. A regression assertion compares this statement with the code configuration.

**Root cause / concept:** Library defaults and common examples do not describe a particular run. Documentation should follow the explicit constructor arguments.

### 9. API readiness and safe errors

**Original code:** Health reported `status: ok` even without a model; corrupt artifacts and prediction storage errors could escape as unstructured server errors.

**Corrected code:** `/health` reports `ready` and `status: degraded` when the artifact is missing or unreadable. `load_artifact()` logs expected loading failures; prediction and metrics return 503 for unavailable artifacts. Prediction persistence failures are logged server-side and return a stable 503 message without database details.

**Root cause / concept:** Liveness (“the process responds”) is different from readiness (“a model can serve”). A narrow error boundary provides a useful log for debugging and a consistent response for API clients.

### 10. Canonical cleaning at the training boundary

**Original code:** `train_and_evaluate()` persisted and featurized its input directly, assuming every caller had already normalized it.

**Corrected code:** The first training step is `sales = clean_sales(sales)`. Only canonical rows are reviewed, featurized, and persisted. The regression test calls training directly with duplicate series/date rows and compares stored data with `clean_sales()` output.

**Root cause / concept:** A public function should enforce its own input contract at the boundary. That keeps direct callers consistent with the CLI and synthetic-data paths.

### Beginner practice

1. In `train.py`, print `selection_metrics.keys()` and explain why each key must also have a predictor in the artifact or an explicit implementation.
2. Change the baseline-winning fixture in `tests/test_baseline_selection.py` so the constant series becomes a different value. Predict which model should win before running the focused test.
3. In a temporary copy of the artifact, change `plot_paths["model_comparison"]` to a missing file and observe the dashboard's friendly message.
4. Force `insert_model_run()` to raise in `test_commit_failure_rolls_back_database_and_restores_artifact`; inspect the database counts and artifact bytes before and after the exception.
5. Compare `selection_metrics` (used for choosing) with `metrics` (measured on the untouched final holdout). Explain why those numbers need not be identical.
