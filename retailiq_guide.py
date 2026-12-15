"""Rule-based, state-aware RetailIQ guidance. No LLM or external service is used."""

from __future__ import annotations

PAGE_GUIDANCE = {
    "Business Overview": {
        "purpose": "See a quick summary of the active dataset and its business trends.",
        "steps": ["Choose a dataset in the left sidebar.", "Review available KPI cards and trend charts.", "Use the filters to focus on a date range, store, category, or product.", "Download the filtered rows or KPI summary when you need a copy."],
    },
    "Dataset Manager": {
        "purpose": "Load a CSV, Excel workbook, or structured JSON file. Business analytics use the original fields; forecasting validation prepares a separate normalized copy.",
        "steps": ["Upload a file and choose a worksheet if the workbook has several.", "Review the file preview and check the active dataset label.", "Map the five forecasting fields only if you want to train a model.", "Run forecasting suitability validation; a failed forecast check does not disable business analytics."],
    },
    "Sales Analytics": {
        "purpose": "Explore filtered sales trends, category totals, return patterns, and available distributions.",
        "steps": ["Select a dataset and set filters.", "Check the KPI and chart explanations for unavailable source fields.", "Download the filtered source rows or summary."],
    },
    "Data Quality": {
        "purpose": "Review missing cells, duplicate records, invalid values, date coverage, and forecasting readiness separately.",
        "steps": ["Start with the dataset-wide row and missing-value summary.", "Inspect invalid values and date coverage.", "Use forecasting readiness as a separate eligibility check; it does not describe business analytics quality."],
    },
    "ML Studio": {
        "purpose": "Validate a dataset, compare supported models on later dates, save a run, and activate it for this Streamlit session.",
        "steps": ["Map date, series, product, category, and units fields.", "Check readiness and review the chronological partitions.", "Start with the default candidate settings; expand advanced settings only when needed.", "Compare validation and untouched holdout metrics, then activate a saved run."],
    },
    "ML Evaluation": {
        "purpose": "Compare model selection metrics on validation dates with final metrics on the untouched holdout.",
        "steps": ["Use validation MAE to understand selection.", "Use holdout MAE/RMSE as the final historical comparison, not a performance guarantee.", "Download the comparison or residual report for further review."],
    },
    "Demand Forecasting": {
        "purpose": "Request a forecast from the selected active model and its available history.",
        "steps": ["Choose the forecast series and date.", "Use stored prior-day/prior-week history when available.", "Create the forecast and download the resulting prediction report."],
    },
    "Help Center": {
        "purpose": "Find rule-based help for RetailIQ pages, data readiness, model metrics, exports, and common issues.",
        "steps": ["Choose the page you are using.", "Review the suggested next action based on the current session.", "Open a troubleshooting topic or FAQ."],
    },
}

FAQ = [
    ("Why is revenue unavailable?", "RetailIQ needs a revenue field or both quantity and unit price. It does not invent currency or infer revenue from units alone."),
    ("Does a forecasting validation failure block analytics?", "No. Business analytics use the uploaded source fields. Forecasting requires a separate compatible daily series and enough dated history."),
    ("What do MAE and RMSE mean?", "MAE is the average absolute forecast error. RMSE also gives larger errors more weight. Both use the target's units."),
    ("Why are validation and holdout scores different?", "Validation dates select a model. Later holdout dates are kept separate for a final historical check."),
    ("Does activation publish a model for everyone?", "No. ML Studio activation is scoped to the current Streamlit session."),
    ("Are the UCI forecasts product or store forecasts?", "No. The UCI benchmark is a single all-country daily total. Its series label is a schema compatibility value, not a physical store."),
]

TROUBLESHOOTING = [
    ("The upload seems slow", "The file is parsed once per session and selected worksheet. Wait for the reading status to finish. On a workbook, check that the intended worksheet is selected."),
    ("My dashboard still shows the earlier dataset", "Check the Active dataset selector in the sidebar. RetailIQ changes it only after the new file is parsed successfully; failed uploads leave the previous dataset available."),
    ("Forecast validation says not ready", "Confirm the date, series, product, category, and units mappings. Check for enough dated history and inspect the prepared-data preview."),
    ("Training did not finish", "Review model settings and readiness. The progress counter advances only after real validation/holdout stages complete; the final saved step appears after the run is registered."),
    ("A forecast request failed", "Confirm an active model, a supported series, a forecast date, and stored lag history. If the API is unavailable, restart the backend and retry."),
]


def next_action(page: str, state: dict[str, object]) -> tuple[str, str]:
    """Choose a page and message from observed session state only."""
    has_upload = bool(state.get("has_upload"))
    forecast_ready = bool(state.get("forecast_ready"))
    studio_validated = bool(state.get("studio_validated"))
    has_run = bool(state.get("has_run"))
    has_active_model = bool(state.get("has_active_model"))
    has_prediction = bool(state.get("has_prediction"))

    if page == "Dataset Manager":
        if not has_upload:
            return "Upload a dataset", "Choose a CSV, Excel workbook, or structured JSON file to begin."
        if not forecast_ready:
            return "Validate forecasting fields", "The uploaded file remains available for analytics while you map and validate forecasting fields."
        return "Explore the data", "Your uploaded dataset is available for business analytics and is marked forecasting-ready."
    if page == "Data Quality":
        if forecast_ready:
            return "Open ML Studio", "The active dataset has a session readiness result. Check its split and compare models."
        return "Review the dataset mapping", "Forecasting readiness has not been confirmed for this dataset. Business analytics remain available."
    if page == "ML Studio":
        if not studio_validated:
            return "Map and validate fields", "Start with the dataset field mapping at the top of ML Studio."
        if not has_run:
            return "Train and compare", "The current dataset is validated. Review its time split, then train the selected candidates."
        if not has_active_model:
            return "Activate a saved model", "Choose a run in your session history and activate it before forecasting."
        return "Review model evaluation", "A saved model is active. Compare validation and holdout metrics before forecasting."
    if page == "ML Evaluation":
        if not has_active_model:
            return "Open ML Studio", "No active session model is available for this page. The saved UCI benchmark, when present, is shown separately."
        return "Create a forecast", "Review the untouched holdout results, then try the active model in Demand Forecasting."
    if page == "Demand Forecasting":
        if not has_prediction:
            return "Create a forecast", "Choose a date and series, then submit the forecast form."
        return "Export the prediction", "A prediction is available for this session. Download its request and result as CSV."
    if page == "Help Center":
        if not has_upload:
            return "Upload a dataset", "Begin with a dataset, or try the included forecasting demo from Business Overview."
        if not studio_validated:
            return "Validate forecasting fields", "The selected dataset is available; confirm its forecasting fields before training."
        if not has_run:
            return "Train and compare", "The current dataset is validated and no model run is saved yet."
        if not has_active_model:
            return "Activate a saved model", "A saved run is available. Activate it before making forecasts."
        if not has_prediction:
            return "Create a forecast", "An active model is ready. Request a forecast for a supported series and date."
        return "Export the prediction", "A forecast result is available to download as a CSV report."
    if page in {"Business Overview", "Sales Analytics"}:
        return ("Open Dataset Manager", "Upload or validate a dataset while keeping business analytics available.") if has_upload else (
            "Explore data quality", "Review the active demo dataset, then move to ML Studio when you are ready.")
    return "Open Business Overview", "Start with the active dataset summary and continue through the guided workflow."
