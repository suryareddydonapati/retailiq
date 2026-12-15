# RetailIQ help and learning guide

This guide explains the RetailIQ dashboard in plain language. It is written for people exploring retail data and forecasting.

## Getting started

Choose an active dataset in the dashboard selector. Start with Business Overview to see supported business KPIs. Use Dataset Manager to upload a CSV, Excel workbook, or structured JSON file. RetailIQ keeps uploaded source rows in the current browser session for analytics.

The guided workflow is Upload, Validate, Analyze, Train, Evaluate, Predict, and Export. You can move between these steps at any time. Help Center suggests the next step based on the current session.

## Business metrics

Revenue is calculated only when the dataset has a revenue field or both units and unit price. RetailIQ does not infer currency. Transaction count requires a transaction or order identifier; a date and store combination is not treated as a transaction.

Units sold, unique products, unique stores, average rating, and return rate appear only when the dataset contains suitable fields. If a KPI field is missing or absent, RetailIQ labels that value unavailable instead of estimating or inventing it.

Returns are identified using an explicit return flag when available. Otherwise, negative quantities can identify returns. Returned amounts are included in totals unless the source data is already net of returns.

## Dataset quality and forecasting readiness

Business analytics use the original uploaded columns. Forecasting validation does not change original upload columns; it uses a separate normalized copy. A successful upload does not automatically mean a dataset is ready for forecasting.

Forecasting training needs a usable date field, a target such as units sold, and enough dated history for chronological training, validation, and holdout periods. The current workflow requires at least 20 usable feature dates after lag features are prepared. A preview can succeed while the readiness result is not ready.

RetailIQ does not fill missing calendar dates with zero during forecasting. If required prior-day or prior-week history is missing, choose another date or provide both lag values intentionally.

## Model training and evaluation

ML Studio compares a naive baseline, K-nearest neighbors, Random Forest, and a small neural network when selected. Model selection uses validation data. Holdout metrics describe later observations kept separate from model selection.

MAE is mean absolute error: the average absolute difference between a forecast and the observed value. RMSE is root mean squared error: it also measures forecast error, with larger errors receiving more weight. Both metrics use the units of the forecast target, and lower values indicate closer predictions on the evaluated data.

The active model is used by the forecasting workflow. Activating a saved Studio model applies to the current session. The assistant can explain reported metrics but cannot train or activate a model.

## Understanding the included datasets

The business retail demo and forecasting demo are synthetic practice data. They are fictional and should not be presented as observed business results.

The UCI Online Retail II benchmark is a historical aggregate of all-country daily units. It does not provide store-level or product-level forecasts. The benchmark excludes cancellations and nonpositive quantities; its results describe one historical series and do not guarantee future accuracy.

## Privacy and limits

Uploaded data stays in the current Streamlit session for business analytics. The assistant uses aggregate KPI and readiness summaries. It does not need customer rows to answer the supported questions.

RetailIQ is a local portfolio application. It has no login, durable tenant identity, encrypted storage, or retention cleanup, so it should not be used with sensitive customer data or deployed for untrusted customers.

The assistant reports only supported values. It cannot answer customer-level questions, rank products or stores, explain why sales changed, or establish future model accuracy. Ask about the active dataset, a displayed KPI, forecasting readiness, or a recorded model evaluation.
