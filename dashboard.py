"""Consumer-friendly RetailIQ dashboard with separate analytics and ML flows."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from analytics import (calculate_kpis, category_summary, daily_sales, filter_data,
                       infer_columns, observations_by_series, quality_report)
from data.db import DEFAULT_DB_PATH, connect, get_active_studio_run
from data.load import make_synthetic_sales
from data.uploads import (CSV_TEMPLATE, MAX_UPLOAD_BYTES, SUPPORTED_UPLOAD_FORMATS,
                          excel_sheet_names, prepare_uploaded_dataset, read_uploaded_dataset,
                          safe_upload_filename, suggest_column_mapping)
from train import DEFAULT_ARTIFACT, DEFAULT_MODEL_CONFIGURATION, MODEL_NAMES, OUTPUTS_DIR
from features import FEATURE_GROUPS
from ml_studio import (activate_studio_model, load_studio_artifact, studio_history, train_studio_run,
                       validate_training_readiness)
from ui_feedback import session_cached_load, upload_dataset_key
from exports import analytics_summary, dataframe_csv, model_comparison, prediction_report
from retailiq_guide import FAQ, PAGE_GUIDANCE, TROUBLESHOOTING, next_action
from copilot.assistant import answer_copilot_question
from copilot.agent import scope_history
from copilot.knowledge import DEFAULT_INDEX_PATH
from copilot.knowledge import KnowledgeIndex
from copilot.providers import configured_provider
from copilot.service import build_approved_context, safe_display_question
from copilot.tools import ToolContext

st.set_page_config(page_title="RetailIQ | Business Intelligence", page_icon="🛍️", layout="wide")
logger = logging.getLogger(__name__)
st.markdown("""<style>
    :root {--ri-blue: #2563eb; --ri-emerald: #059669; --ri-charcoal: #1f2937;}
    .block-container {padding-top: 1.35rem; padding-bottom: 2.25rem; max-width: 1480px;}
    h1,h2,h3 {letter-spacing: -0.025em; margin-bottom: 0.55rem; font-family: Inter, ui-sans-serif, system-ui, sans-serif;}
    p, label, button, input, textarea {font-family: Inter, ui-sans-serif, system-ui, sans-serif;}
    .ri-brand {display:flex;align-items:center;gap:0.8rem;margin:0.1rem 0 1.25rem;}
    .ri-brand-mark {display:flex;align-items:center;justify-content:center;width:2.65rem;height:2.65rem;border-radius:0.85rem;background:var(--ri-blue);color:#fff;font-size:1.15rem;font-weight:800;box-shadow:0 5px 16px rgba(37,99,235,.22);}
    .ri-brand-title {font-size:1.55rem;line-height:1.15;font-weight:760;letter-spacing:-.04em;color:var(--text-color);}
    .ri-brand-subtitle {font-size:.86rem;color:var(--text-color);opacity:.68;margin-top:.2rem;}
    .ri-eyebrow {color:var(--ri-emerald);font-weight:700;font-size:.76rem;letter-spacing:.1em;text-transform:uppercase;}
    .ri-card {border:1px solid rgba(37,99,235,.2);border-left:4px solid var(--ri-blue);border-radius:12px;padding:1rem 1.1rem;background:var(--secondary-background-color);margin:.55rem 0 1rem;}
    .ri-card-success {border-left-color:var(--ri-emerald);}
    [data-testid="stSidebar"] {border-right:1px solid rgba(128,128,128,.24);}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {line-height:1.48;}
    [data-testid="stSidebar"] [role="radiogroup"] label {padding:.16rem .3rem;border-radius:8px;}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(37,99,235,.08);}
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {border-radius:9px;font-weight:650;background-color:var(--ri-blue) !important;border-color:var(--ri-blue) !important;color:#fff !important;}
    [data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {background-color:#1d4ed8 !important;border-color:#1d4ed8 !important;}
    [data-testid="stBaseButton-secondary"] {border-radius:9px;}
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] {background-color:var(--ri-blue) !important;color:#fff !important;}
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] span, [data-testid="stMultiSelect"] span[data-baseweb="tag"] svg {color:#fff !important;fill:#fff !important;}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {background:var(--secondary-background-color) !important;color:var(--text-color) !important;border:1px solid rgba(37,99,235,.34);border-left:4px solid var(--ri-blue);border-radius:10px;}
    [data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] [data-testid="stMarkdownContainer"] p {color:var(--text-color) !important;}
    [role="checkbox"][aria-checked="true"], [role="radio"][aria-checked="true"] {background-color:var(--ri-blue) !important;border-color:var(--ri-blue) !important;}
    [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input[type="radio"]:checked) > div:first-child {background:var(--ri-blue) !important;}
    [role="checkbox"]:focus-visible, [role="radio"]:focus-visible, button:focus-visible {outline:2px solid var(--ri-blue) !important;outline-offset:2px;}
    div[data-testid="stMetric"] {
        box-sizing: border-box; min-height: 108px; height: 100%;
        background: var(--secondary-background-color); color: var(--text-color);
        border: 1px solid rgba(37,99,235,.18); border-top:3px solid var(--ri-blue); border-radius:12px;
        padding:15px 17px; box-shadow:0 3px 12px rgba(31,41,55,.06);
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricDelta"],
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p {
        color: inherit !important; opacity: 1 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {font-size:.9rem;font-weight:600;}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {font-size:1.8rem;font-weight:720;}
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {font-size:.82rem;}
    [data-testid="stDataFrame"] {border:1px solid rgba(128,128,128,.24);border-radius:10px;overflow:hidden;}
    [data-testid="stStatusWidget"] {border-radius:10px;}
    @media (max-width: 720px) {
        .block-container {padding:1rem 1rem 2rem;}
        div[data-testid="stMetric"] {min-height:96px;padding:12px;}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {font-size:1.5rem;}
        .ri-brand-title {font-size:1.35rem;}
    }
</style>""", unsafe_allow_html=True)


@contextmanager
def processing_feedback(label: str, completed_label: str, *, expanded: bool = False):
    """Show a session-local status with elapsed time and a safe failure label."""
    started = time.perf_counter()
    with st.status(label, expanded=expanded) as status:
        try:
            yield status
        except Exception:
            elapsed = time.perf_counter() - started
            status.update(label=f"Processing stopped · {elapsed:.1f}s", state="error", expanded=True)
            raise
        else:
            elapsed = time.perf_counter() - started
            status.update(label=f"{completed_label} · {elapsed:.1f}s", state="complete", expanded=False)


@st.cache_data(show_spinner=False)
def forecasting_demo_frame() -> pd.DataFrame:
    return make_synthetic_sales()


@st.cache_data(show_spinner=False)
def uci_online_retail_ii_frame() -> pd.DataFrame:
    path = Path(__file__).parent / "data" / "real_world" / "online_retail_ii_daily.csv"
    return pd.read_csv(path, parse_dates=["date"])


def uci_online_retail_ii_metadata() -> dict[str, object]:
    path = Path(__file__).parent / "data" / "real_world" / "online_retail_ii_quality.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def business_demo_frame() -> pd.DataFrame:
    """Read the separate, bundled fictional transaction dataset."""
    path = Path(__file__).parent / "data" / "sample_datasets" / "synthetic_retail_business_demo.csv"
    return pd.read_csv(path, parse_dates=["Date"])


def dataset_choices() -> dict[str, str]:
    choices = {
        "business_demo": "Business retail demo (synthetic, 6,000 transactions)",
        "forecast_demo": "Forecasting demo (synthetic daily series)",
        "uci_online_retail_ii": "UCI Online Retail II (real-world daily total)",
    }
    upload_key = st.session_state.get("retailiq_uploaded_dataset_key")
    if upload_key and isinstance(st.session_state.get("retailiq_uploaded_frame"), pd.DataFrame):
        choices[upload_key] = f"Uploaded: {st.session_state.get('retailiq_filename', 'CSV')}"
    return choices


def active_frame(dataset_id: str) -> tuple[pd.DataFrame, str, str]:
    """Resolve the same session-selected source consistently on every page."""
    if dataset_id == "business_demo":
        return business_demo_frame(), "Synthetic Retail Business Demo", "Synthetic data generated for practice"
    if dataset_id == "forecast_demo":
        return forecasting_demo_frame(), "Synthetic Forecasting Demo", "Synthetic daily series retained for ML practice"
    if dataset_id == "uci_online_retail_ii":
        return (uci_online_retail_ii_frame(), "UCI Online Retail II",
                "Official UCI transaction data aggregated to one all-country daily total")
    if dataset_id == st.session_state.get("retailiq_uploaded_dataset_key"):
        frame = st.session_state.get("retailiq_uploaded_frame")
        if isinstance(frame, pd.DataFrame):
            return frame, st.session_state.get("retailiq_filename", "Uploaded CSV"), "User uploaded data; publisher is not independently verified"
    # If a session's upload was cleared, recover to the explicit business demo.
    st.session_state["retailiq_active_dataset"] = "business_demo"
    return business_demo_frame(), "Synthetic Retail Business Demo", "Synthetic data generated for practice"


def chart(fig, explanation: str | None = None, container=None) -> None:
    """Render a chart with a palette that follows the active Streamlit theme."""
    destination = container if container is not None else st
    fig.update_layout(margin=dict(l=12, r=12, t=42, b=14),
                      font=dict(family="Arial, sans-serif"), autosize=True)
    destination.plotly_chart(fig, theme="streamlit", width="stretch")
    if explanation:
        destination.caption(explanation)


def public_source_label(source: object) -> str:
    """Return a useful source category without publishing filenames or paths."""
    label = str(source or "").casefold()
    if label.startswith("synthetic"):
        return "Synthetic demo data"
    if label.startswith("uci_online_retail_ii"):
        return "UCI Online Retail II (real-world transaction data)"
    return "Uploaded or configured data"


def load_dashboard_artifact(path: Path) -> dict[str, object] | None:
    """Load a server-side model artifact while keeping diagnostics in server logs."""
    try:
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or not {"pipeline", "model_name", "metrics"}.issubset(artifact):
            raise ValueError("Model artifact is missing required fields")
        return artifact
    except Exception:
        logger.exception("Could not load the configured RetailIQ model artifact")
        return None


def filters_for(frame: pd.DataFrame, columns: dict[str, str | None], dataset_key: str) -> pd.DataFrame:
    heading, reset = st.columns([4, 1])
    heading.subheader("Explore your data")
    date_key = f"filter_date_{dataset_key}"
    widget_keys = {key: f"filter_{key}_{dataset_key}" for key in ("store", "category", "product")}
    if reset.button("Reset filters", key=f"reset_filters_{dataset_key}", width="stretch"):
        for key in (date_key, *widget_keys.values()):
            st.session_state.pop(key, None)
        st.rerun()
    date_col = columns.get("date")
    start = end = None
    if date_col:
        dates = pd.to_datetime(frame[date_col], errors="coerce").dropna()
        if not dates.empty:
            span = st.date_input("Date range", value=(dates.min().date(), dates.max().date()), key=date_key)
            if isinstance(span, (tuple, list)) and len(span) == 2:
                start, end = span
    selected: dict[str, list[object] | None] = {}
    widgets = st.columns(3)
    for i, key in enumerate(("store", "category", "product")):
        col = columns.get(key)
        if col:
            values = sorted(frame[col].dropna().unique().tolist(), key=str)
            selected[key] = widgets[i].multiselect(key.title(), values, default=values, key=widget_keys[key])
        else:
            selected[key] = None
    filter_state = (str(start), str(end), *(repr(selected[key]) for key in ("store", "category", "product")))
    st.session_state[f"retailiq_filter_token_{dataset_key}"] = hashlib.sha256(
        repr(filter_state).encode("utf-8")
    ).hexdigest()
    return filter_data(frame, columns, start_date=start, end_date=end,
                       stores=selected["store"], categories=selected["category"], products=selected["product"])


def session_analytics(selected: pd.DataFrame, columns: dict[str, str | None], dataset_key: str) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Cache derived analytics only in the current Streamlit session."""
    filter_token = st.session_state.get(f"retailiq_filter_token_{dataset_key}", "default")
    cache_key = f"{dataset_key}:{filter_token}"
    cache = st.session_state.setdefault("retailiq_analytics_cache", {})
    if cache_key in cache:
        cached = cache[cache_key]
        st.caption("Reused this session's calculations for the same dataset and filters.")
        return cached["kpis"], cached["daily"], cached["category"]
    with processing_feedback("Calculating business insights and chart data…", "Analytics ready") as status:
        status.write("Calculating the current business metrics…")
        kpis = calculate_kpis(selected, columns)
        status.write("Summarizing daily sales and category totals for the charts…")
        daily = daily_sales(selected, columns)
        category = category_summary(selected, columns)
    cache[cache_key] = {"kpis": kpis, "daily": daily, "category": category}
    while len(cache) > 6:
        cache.pop(next(iter(cache)))
    return kpis, daily, category


def render_analytics(frame: pd.DataFrame, title: str, dataset_key: str) -> None:
    columns = infer_columns(frame)
    selected = filters_for(frame, columns, dataset_key)
    st.caption(f"{len(selected):,} of {len(frame):,} records match the current filters. Analytics use original columns; forecasting validation is separate.")
    kpis, daily, category = session_analytics(selected, columns, dataset_key)
    labels = [("revenue", "Recorded sales revenue"), ("transactions", "Transactions"),
              ("units_sold", "Units sold"), ("unique_products", "Unique products"),
              ("unique_stores", "Unique stores"), ("average_rating", "Average customer rating"),
              ("return_rate", "Transaction return rate")]
    missing_reasons = {
        "revenue": "Needs a revenue column, or quantity and unit price.",
        "transactions": "Needs an invoice, order, or transaction ID column.",
        "units_sold": "Needs a quantity or units-sold column.",
        "unique_products": "Needs a product, SKU, or item column.",
        "unique_stores": "Needs a store, branch, or location column.",
        "average_rating": "Needs a customer rating or review-score column.",
        "return_rate": "Needs a return flag or signed quantities to identify returns.",
    }
    rows = [labels[:4], labels[4:]]
    for group in rows:
        cols = st.columns(len(group))
        for slot, (key, label) in zip(cols, group):
            value = kpis[key]
            metric_status = kpis["metric_status"][key]
            if metric_status == "empty_filtered":
                display = "No records"
                help_text = "No uploaded or demo records match the current filters."
            elif metric_status == "unsupported":
                display = "Unavailable"
                help_text = "This dataset does not include the required source column."
            elif metric_status == "missing_values":
                display = "Missing values"
                help_text = "The source column exists, but no usable values were found."
            elif key == "return_rate":
                display = f"{value:.1%}"
                help_text = f"{kpis['return_rows']:,} rows identified as returns."
            elif key == "average_rating":
                display = f"{value:.2f}"
                help_text = None
            elif key == "revenue":
                display = f"{value:,.2f}"
                help_text = kpis["currency_note"]
            elif isinstance(value, float):
                display = f"{value:,.0f}"
                help_text = None
            else:
                display, help_text = f"{value:,}", None
            slot.metric(label, display, help=help_text)
            if metric_status == "empty_filtered":
                slot.caption("No records match these filters. Reset filters or widen the date range.")
            elif metric_status == "unsupported":
                slot.caption(missing_reasons[key])
            elif metric_status == "missing_values":
                slot.caption("A matching column exists, but its values are blank or unreadable.")
    st.caption(kpis["currency_note"] + " Return rate is the share of rows flagged as returned (or negative quantity when no return flag exists). Returns are included in uploaded revenue/units totals unless the source contains already-net values.")
    st.subheader("Export this view")
    export_rows, export_summary = st.columns(2)
    export_rows.download_button(
        "Download filtered rows (CSV)", dataframe_csv(selected),
        file_name="retailiq_filtered_analytics.csv", mime="text/csv",
        help="Contains only rows selected by the current dataset and filters.",
    )
    export_summary.download_button(
        "Download KPI summary (CSV)",
        dataframe_csv(analytics_summary(kpis, dataset_name=title, row_count=len(selected))),
        file_name="retailiq_filtered_kpi_summary.csv", mime="text/csv",
        help="Contains KPI values and availability statuses calculated for the current filters.",
    )
    if selected.empty:
        st.info("The current filters match no records. No KPI or chart value has been filled in; use Reset filters or choose a wider selection.")
        return
    if columns.get("revenue") is None and not (columns.get("units") and columns.get("price")):
        st.info("Revenue is unsupported by these columns; RetailIQ will not estimate it.")

    if not daily.empty and len(daily.columns) > 1:
        value_cols = [x for x in ("revenue", "units") if x in daily]
        daily_long = daily.melt("date", value_vars=value_cols, var_name="measure", value_name="value")
        if value_cols:
            chart(px.line(daily_long, x="date", y="value", color="measure", title="Daily sales trend", labels={"date": "Date", "value": "Recorded amount", "measure": "Measure"}),
                  "Each point summarizes the records for one date in the current selection.")
        monthly_measure = "revenue" if "revenue" in daily else ("units" if "units" in daily else None)
        if monthly_measure:
            monthly = daily.set_index("date").resample("MS")[monthly_measure].sum(min_count=1).reset_index()
            title = "Monthly recorded revenue" if monthly_measure == "revenue" else "Monthly units sold"
            y_label = "Revenue (currency not inferred)" if monthly_measure == "revenue" else "Units sold"
            chart(px.bar(monthly, x="date", y=monthly_measure, title=title, labels={"date": "Month", monthly_measure: y_label}),
                  "Monthly totals are sums of the dated rows currently selected.")
    else:
        st.info("Sales trends need a recognizable date column and revenue or units.")

    if not category.empty:
        charts = st.columns(2)
        if "revenue" in category:
            chart(px.bar(category.sort_values("revenue", ascending=False), x="category", y="revenue", title="Revenue by category", labels={"category": "Category", "revenue": "Revenue"}),
                  "Compare recorded revenue totals across the categories in your filters.", charts[0])
        if "units" in category:
            chart(px.bar(category.sort_values("units", ascending=False), x="category", y="units", title="Units by category", labels={"category": "Category", "units": "Units sold"}),
                  "Compare the number of units recorded for each category.", charts[1])

    store_col, product_col = columns.get("store"), columns.get("product")
    rev_col, units_col = columns.get("revenue"), columns.get("units")
    if store_col and (rev_col or units_col):
        value = rev_col or units_col
        store_perf = selected.assign(_measure=pd.to_numeric(selected[value], errors="coerce")).groupby(store_col, dropna=True)["_measure"].sum().sort_values(ascending=False).head(20).reset_index()
        chart(px.bar(store_perf, x=store_col, y="_measure", title=f"Store performance by {value}", labels={store_col: "Store", "_measure": value.title()}),
              "Bars use sums from the current date, category, and product selection.")
    if product_col and (rev_col or units_col):
        value = rev_col or units_col
        tops = selected.assign(_measure=pd.to_numeric(selected[value], errors="coerce")).groupby(product_col)["_measure"].sum().nlargest(15).reset_index()
        chart(px.bar(tops.sort_values("_measure"), x="_measure", y=product_col, orientation="h", title=f"Top products by {value}", labels={product_col: "Product", "_measure": value.title()}),
              "Shows up to 15 products with the largest recorded totals in the current selection.")

    distribution = st.columns(3)
    for slot, key, label in zip(distribution, ("payment", "discount", "rating"), ("Payment method distribution", "Discount distribution", "Customer rating distribution")):
        col = columns.get(key)
        if col:
            if key == "payment":
                counts = selected[col].fillna("Missing").astype(str).value_counts().rename_axis(label).reset_index(name="Transactions")
                chart(px.pie(counts, names=label, values="Transactions", title=label),
                      "Slices show how the selected rows are divided among payment types.", slot)
            else:
                values = pd.to_numeric(selected[col], errors="coerce").dropna()
                chart(px.histogram(values, x=values, nbins=20, title=label, labels={"x": col}),
                      "Bars group the recorded values into ranges; they do not estimate missing records.", slot)
        else:
            slot.info(f"{label} is unavailable: no matching column.")

    return_col = columns.get("return")
    if return_col or units_col:
        from analytics import _return_mask
        return_rows = selected[_return_mask(selected, columns)]
        if not return_rows.empty:
            st.subheader("Returns analysis")
            st.write(f"**{len(return_rows):,}** return rows identified in the current selection.")
            if store_col:
                return_by_store = return_rows[store_col].value_counts().rename_axis("Store").reset_index(name="Return rows")
                chart(px.bar(return_by_store, x="Store", y="Return rows", title="Returns by store"),
                      "Return rows are identified from the source flag or negative quantities; source totals remain unchanged.")


def render_dataset_manager() -> None:
    st.header("Dataset Manager")
    st.write("Load CSV, Excel, or structured JSON for business analytics. Forecasting validation runs independently and only uses a normalized copy.")
    st.download_button("Download forecasting schema template", CSV_TEMPLATE, file_name="retailiq_sales_template.csv", mime="text/csv")
    uploaded = st.file_uploader("Upload a retail data file", type=[suffix.lstrip(".") for suffix in sorted(SUPPORTED_UPLOAD_FORMATS)], key="retail_data_upload")
    if uploaded is None:
        current_upload = st.session_state.get("retailiq_uploaded_frame")
        if isinstance(current_upload, pd.DataFrame):
            st.info(f"{st.session_state.get('retailiq_filename', 'Uploaded file')} remains loaded ({len(current_upload):,} rows) and is available from the Active dataset selector.")
        else:
            st.info("Upload a CSV, .xlsx workbook, or structured JSON file to make its original columns available across the analytics pages. Each file may be up to 200 MB.")
        return
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("This file exceeds RetailIQ's 200 MB per-file upload limit. Choose a smaller file.")
        return
    display_filename = safe_upload_filename(uploaded.name)
    with processing_feedback("Preparing the uploaded file…", "File received") as status:
        raw_bytes = uploaded.getvalue()
        status.write("Checking the file content for this session…")
        fingerprint = hashlib.sha256(raw_bytes).hexdigest()
    sheet_name = None
    if Path(display_filename).suffix.casefold() == ".xlsx":
        sheet_cache = st.session_state.get("retailiq_upload_sheet_cache")
        if sheet_cache and sheet_cache.get("fingerprint") == fingerprint:
            sheets = sheet_cache["sheets"]
        else:
            try:
                with processing_feedback("Reading workbook sheets…", "Workbook ready"):
                    sheets = excel_sheet_names(raw_bytes)
                st.session_state["retailiq_upload_sheet_cache"] = {"fingerprint": fingerprint, "sheets": sheets}
            except ValueError as error:
                st.error(str(error))
                return
        if len(sheets) > 1:
            sheet_name = st.selectbox("Excel worksheet", sheets, key=f"upload_sheet_{fingerprint}")
    upload_key = upload_dataset_key(fingerprint, sheet_name)
    parse_cache = st.session_state.get("retailiq_upload_parse_cache")
    newly_loaded = not (parse_cache and parse_cache.get("key") == upload_key)
    if newly_loaded:
        active_name = dataset_choices().get(st.session_state.get("retailiq_active_dataset"), "the current dataset")
        st.info(f"Loading {display_filename}; {active_name} remains selected until this file is ready.")
        try:
            with processing_feedback("Reading your dataset…", "Dataset loaded", expanded=True) as status:
                status.write("Parsing the selected file and preparing a preview…")
                raw_frame, _ = session_cached_load(
                    st.session_state, "retailiq_upload_parse_cache", upload_key,
                    lambda: read_uploaded_dataset(display_filename, raw_bytes, sheet_name=sheet_name),
                )
                status.write(f"Loaded {len(raw_frame):,} rows and {len(raw_frame.columns):,} columns.")
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state["retailiq_uploaded_frame"] = raw_frame
        st.session_state["retailiq_uploaded_dataset_key"] = upload_key
        st.session_state["retailiq_filename"] = display_filename
        st.session_state.pop("retailiq_forecast_preview", None)
        st.session_state["retailiq_pending_dataset_key"] = upload_key
        st.rerun()
    raw_frame, _ = session_cached_load(
        st.session_state, "retailiq_upload_parse_cache", upload_key,
        lambda: read_uploaded_dataset(display_filename, raw_bytes, sheet_name=sheet_name),
    )
    st.session_state["retailiq_uploaded_frame"] = raw_frame
    st.session_state["retailiq_uploaded_dataset_key"] = upload_key
    st.session_state["retailiq_filename"] = display_filename
    format_label = Path(display_filename).suffix.lstrip(".").upper()
    st.success(f"File: {display_filename} · Size: {uploaded.size / (1024 * 1024):.2f} MB · Format: {format_label} · {len(raw_frame):,} rows · {len(raw_frame.columns):,} columns · original data retained for analytics")
    st.dataframe(raw_frame.head(20), hide_index=True, width="stretch")
    mapping = suggest_column_mapping(raw_frame.columns)
    st.subheader("Forecasting-specific validation")
    with st.expander("Map fields for the forecasting copy", expanded=False):
        cols = st.columns(2)
        for i, field in enumerate(("date", "store_id", "product_id", "category", "units_sold")):
            choices = ["(select field)"] + [str(col) for col in raw_frame.columns]
            proposed = mapping.get(field)
            idx = choices.index(proposed) if proposed in choices else 0
            choice = cols[i % 2].selectbox(field, choices, index=idx, key=f"forecast_map_{upload_key}_{field}")
            mapping[field] = None if choice == "(select field)" else choice
        validate_clicked = st.button(
            "Validate forecasting suitability", key=f"validate_{upload_key}",
            disabled=bool(st.session_state.get("retailiq_upload_validation_busy")),
        )
        if validate_clicked:
            st.session_state["retailiq_upload_validation_busy"] = True
            try:
                with processing_feedback("Checking forecasting suitability…", "Validation complete", expanded=True) as status:
                    status.write("Mapping fields, cleaning a forecasting copy, and checking its dated history…")
                    cleaned, summary = prepare_uploaded_dataset(
                        raw_frame, mapping, source_format=Path(uploaded.name).suffix.lstrip(".").casefold()
                    )
                st.session_state["retailiq_forecast_preview"] = {
                    "fingerprint": fingerprint, "dataset_id": upload_key,
                    "cleaned": cleaned, "summary": summary,
                }
            except (ValueError, KeyError, TypeError) as error:
                logger.exception("Uploaded dataset forecasting validation failed")
                st.session_state.pop("retailiq_forecast_preview", None)
                st.warning("We couldn't prepare this dataset for forecasting. Check the selected fields and values; business analytics remain available.")
            finally:
                st.session_state.pop("retailiq_upload_validation_busy", None)
    preview = st.session_state.get("retailiq_forecast_preview")
    if preview and preview.get("dataset_id") == upload_key:
        summary = preview["summary"]
        if summary["forecast_ready"]:
            st.success("Forecasting ready for the current chronological evaluation workflow.")
        else:
            st.warning("Not eligible for ML training: this dataset has too little usable history for the current forecasting split. It remains available for business analytics.")
        st.caption(f"{summary.get('daily_rows_after_cleaning', 0):,} normalized daily records · {summary.get('feature_dates_after_lags', 0):,} dates remain after lag creation.")
        with st.expander("Preview prepared forecasting data", expanded=False):
            st.dataframe(preview["cleaned"].head(20), hide_index=True, width="stretch")


def render_data_quality(frame: pd.DataFrame, dataset_id: str) -> None:
    st.header("Data Quality")
    with st.spinner("Checking data completeness and quality…", show_time=True):
        report = quality_report(frame)
    st.caption("Full-dataset checks use every uploaded column. Forecast checks below apply only to the separate normalized copy.")
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{report['rows']:,}")
    b.metric("Columns", f"{report['columns']:,}")
    c.metric("Missing cells", f"{report['missing_cells']:,}")
    d.metric("Exact duplicate rows", f"{report['duplicate_rows']:,}")
    a.caption("Records provided in the current dataset.")
    b.caption("Original uploaded fields, including fields not used for forecasting.")
    c.caption("Blank cells in any source column; values are not filled in.")
    d.caption("Rows identical across all uploaded columns.")
    quality = pd.DataFrame({"column": list(report["missing_by_column"]), "missing values": list(report["missing_by_column"].values()), "completeness (%)": list(report["completeness_percent"].values())})
    if not quality.empty:
        chart(px.bar(quality.sort_values("completeness (%)"), x="completeness (%)", y="column", orientation="h", title="Column completeness", labels={"column": "Uploaded column", "completeness (%)": "Complete rows (%)"}),
              "A column at 100% has a value in every row; lower values show where more records are incomplete.")
        chart(px.bar(quality, x="column", y="missing values", title="Missing values by column", labels={"column": "Uploaded column", "missing values": "Missing cells"}),
              "Counts show blank cells in the original file. RetailIQ does not replace them with sample values.")
    coverage = report["date_coverage"]
    if coverage:
        st.info(f"Valid date coverage: {coverage['start']} through {coverage['end']} ({coverage['valid_dates']:,} distinct dates).")
        st.caption("Coverage is based only on dates that could be parsed; gaps between dates are not filled.")
    else:
        st.info("Date coverage is unavailable because no recognized date column contains a valid date.")
    if report["invalid_by_column"]:
        st.caption("Invalid counts include nonblank values that could not be interpreted as dates or numbers.")
        st.dataframe(pd.DataFrame([{"column": key, "invalid values": value} for key, value in report["invalid_by_column"].items()]), hide_index=True, width="stretch")
    if report["inconsistent_store_assignments"]:
        st.warning(f"{report['inconsistent_store_assignments']} store IDs map to multiple location values.")
    with st.spinner("Summarizing dated series…", show_time=True):
        series = observations_by_series(frame)
    if not series.empty:
        chart(px.histogram(series, x="observations", nbins=25, title="Historical observations per store-product combination", labels={"observations": "Distinct dated observations", "count": "Store-product combinations"}),
              "Each bar counts how many store-product pairs have that many distinct observed dates.")
        st.dataframe(series.sort_values("observations").head(20), hide_index=True, width="stretch")
    else:
        st.info("History by store and product is unavailable. This view needs recognized date, store, and product columns.")
    forecast = st.session_state.get("retailiq_forecast_preview")
    if forecast and forecast.get("dataset_id") != dataset_id:
        forecast = None
    if forecast:
        st.subheader("Forecasting-specific report")
        st.write(f"Readiness: **{'Ready' if forecast['summary']['forecast_ready'] else 'Not ready'}** · Readiness means the normalized series has enough feature dates for the existing split; it does not guarantee forecast accuracy.")
        summary = forecast["summary"]
        st.caption(f"{summary.get('feature_rows_after_lags', 0):,} usable historical observations remain after required lag fields are created.")


def render_studio_metrics(metrics: dict[str, dict[str, float]], selection_metrics: dict[str, dict[str, float]], selected_model: str) -> None:
    rows = []
    for name, values in metrics.items():
        validation = selection_metrics.get(name, {})
        rows.append({
            "Model": name, "Validation MAE (units)": validation.get("mae"),
            "Holdout MAE (units)": values["mae"], "Holdout RMSE (units)": values["rmse"],
            "Selected": "Yes" if name == selected_model else "",
        })
    results = pd.DataFrame(rows)
    st.dataframe(results.sort_values("Validation MAE (units)"), hide_index=True, width="stretch")
    chart_data = results.melt(
        id_vars="Model", value_vars=["Validation MAE (units)", "Holdout MAE (units)"],
        var_name="Evaluation period", value_name="MAE (units)",
    )
    chart(px.bar(chart_data, x="Model", y="MAE (units)", color="Evaluation period", barmode="group",
                 title="Candidate model comparison", labels={"Model": "Forecasting model"}),
          "Lower MAE means the typical absolute forecast error was smaller. Validation scores selected the model; holdout scores are a separate final evaluation.")


def render_ml_studio() -> None:
    st.header("ML Studio")
    st.caption("Compare forecasting approaches, tune safe settings, and activate a saved model for your current session.")
    owner_id = st.session_state.setdefault("retailiq_studio_owner_id", uuid.uuid4().hex)
    db_path = Path(os.getenv("RETAILIQ_DB_PATH", str(DEFAULT_DB_PATH)))
    choices = dataset_choices()
    current = st.session_state.get("retailiq_active_dataset", "business_demo")
    if current not in choices:
        current = "business_demo"
    dataset_id = st.selectbox(
        "Training dataset", options=list(choices), index=list(choices).index(current),
        format_func=lambda key: choices[key], key="ml_studio_dataset",
    )
    source_frame, dataset_name, source_detail = active_frame(dataset_id)
    st.caption(f"{len(source_frame):,} original rows are available. Training uses a separate normalized copy.")
    if dataset_id == "uci_online_retail_ii":
        uci_metadata = uci_online_retail_ii_metadata()
        st.caption(
            f"{source_detail} · {uci_metadata['license']} · "
            f"{uci_metadata['date_start']} to {uci_metadata['date_end']}"
        )
    suggested = suggest_column_mapping(source_frame.columns)
    mapping: dict[str, str | None] = {}
    with st.form("ml_studio_schema_form"):
        st.subheader("1. Map fields and validate readiness")
        choices_by_field = ["(choose a column)"] + [str(column) for column in source_frame.columns]
        mapping_columns = st.columns(2)
        for index, field in enumerate(("date", "store_id", "product_id", "category", "units_sold")):
            proposed = suggested.get(field)
            position = choices_by_field.index(proposed) if proposed in choices_by_field else 0
            selected = mapping_columns[index % 2].selectbox(
                {
                    "date": "Date",
                    "store_id": "Forecast series" if dataset_id == "uci_online_retail_ii" else "Store",
                    "product_id": "Product", "category": "Category", "units_sold": "Units sold",
                }[field],
                choices_by_field, index=position, key=f"studio_mapping_{dataset_id}_{field}",
            )
            mapping[field] = None if selected == "(choose a column)" else selected
        validate_dataset = st.form_submit_button(
            "Validate dataset", disabled=bool(st.session_state.get("retailiq_studio_validation_busy")),
        )
    if validate_dataset:
        st.session_state["retailiq_studio_validation_busy"] = True
        try:
            with processing_feedback("Checking dataset fields and history…", "Dataset validation complete", expanded=True) as status:
                status.write("Mapping source fields and checking forecasting readiness…")
                normalized, validation = prepare_uploaded_dataset(
                    source_frame, mapping,
                    source_format=Path(st.session_state.get("retailiq_filename", "data.csv")).suffix.lstrip(".").casefold(),
                )
            st.session_state["retailiq_studio_validated"] = {
                "dataset_id": dataset_id, "mapping": mapping, "frame": normalized,
                "summary": validation, "dataset_name": dataset_name,
                "data_source": (
                    "synthetic_demo" if dataset_id in {"business_demo", "forecast_demo"}
                    else "uci_online_retail_ii" if dataset_id == "uci_online_retail_ii"
                    else "uploaded_data"
                ),
                "dataset_metadata": uci_online_retail_ii_metadata() if dataset_id == "uci_online_retail_ii" else {},
            }
        except (ValueError, KeyError, TypeError):
            logger.exception("ML Studio dataset validation failed")
            st.session_state.pop("retailiq_studio_validated", None)
            st.error("This dataset doesn't match the required forecasting fields. Check the selected columns and try again.")
        finally:
            st.session_state.pop("retailiq_studio_validation_busy", None)
    validated = st.session_state.get("retailiq_studio_validated")
    if validated and (validated["dataset_id"] != dataset_id or validated["mapping"] != mapping):
        validated = None
    if validated:
        st.success(f"Dataset fields are mapped. {len(validated['frame']):,} normalized daily records are ready for feature and history checks.")
        st.caption("A dataset is eligible only when its selected features leave enough dated observations for chronological training, validation, and holdout periods.")
        st.subheader("2. Select models, features, and safe settings")
        with st.form("ml_studio_training_form"):
            candidate_models = st.multiselect(
                "Models to compare", MODEL_NAMES, default=list(MODEL_NAMES), key="studio_candidates",
            )
            st.caption("Naive baseline copies the previous observation; KNN compares similar rows; Random Forest combines decision trees; MLP is a small neural network.")
            default_feature_groups = ["Recent sales (lag 1)", "Weekly sales (lag 7)", "Calendar patterns"]
            with st.expander("Advanced settings · features and model hyperparameters"):
                feature_groups = st.multiselect(
                    "Feature groups", list(FEATURE_GROUPS), default=default_feature_groups,
                    key="studio_feature_groups",
                    help="Use store, product, or category identities only when those fields represent real series in your data.",
                )
                st.caption("Lag features use earlier dates only. Identity fields are optional and should reflect source data, not invented stores or products.")
                model_configuration: dict[str, dict[str, object]] = {}
                if "KNeighborsRegressor" in candidate_models:
                    st.markdown("**K-nearest neighbors**")
                    knn_neighbors = st.number_input("Neighbor count", min_value=1, max_value=50, value=8, step=1)
                    knn_weights = st.selectbox("Neighbor weighting", ["distance", "uniform"], help="Distance weighting gives closer historical examples more influence.")
                    knn_metric = st.selectbox("Distance setting", [1, 2], format_func=lambda value: "Manhattan" if value == 1 else "Euclidean")
                    model_configuration["KNeighborsRegressor"] = {
                        "n_neighbors": int(knn_neighbors), "weights": knn_weights, "p": int(knn_metric),
                    }
                if "RandomForestRegressor" in candidate_models:
                    st.markdown("**Random forest**")
                    forest_columns = st.columns(3)
                    forest_trees = forest_columns[0].number_input("Tree count", min_value=20, max_value=300, value=180, step=10, help="More trees can take longer to train.")
                    forest_leaf = forest_columns[1].number_input("Minimum leaf rows", min_value=1, max_value=20, value=2, step=1)
                    unlimited_depth = forest_columns[2].checkbox("No maximum depth", value=True)
                    forest_depth = None if unlimited_depth else st.number_input("Maximum depth", min_value=2, max_value=30, value=12, step=1)
                    model_configuration["RandomForestRegressor"] = {
                        "n_estimators": int(forest_trees), "max_depth": None if forest_depth is None else int(forest_depth),
                        "min_samples_leaf": int(forest_leaf),
                    }
                if "MLPRegressor" in candidate_models:
                    st.markdown("**Neural network**")
                    mlp_columns = st.columns(4)
                    hidden_first = mlp_columns[0].number_input("First layer width", min_value=2, max_value=64, value=8, step=1)
                    hidden_second = mlp_columns[1].number_input("Second layer width (0 skips it)", min_value=0, max_value=64, value=4, step=1)
                    mlp_alpha = mlp_columns[2].number_input("Regularization", min_value=0.0001, max_value=1.0, value=0.1, step=0.01, format="%.4f")
                    mlp_iterations = mlp_columns[3].number_input("Maximum training iterations", min_value=100, max_value=1000, value=800, step=50, help="If the network reaches this limit, its convergence warning remains visible in evaluation.")
                    model_configuration["MLPRegressor"] = {
                        "hidden_layer_sizes": tuple(width for width in (int(hidden_first), int(hidden_second)) if width > 0),
                        "alpha": float(mlp_alpha), "max_iter": int(mlp_iterations),
                    }
            if not feature_groups:
                feature_groups = []
            feature_columns = list(dict.fromkeys(
                column for group in feature_groups for column in FEATURE_GROUPS[group]
            ))
            check_readiness = st.form_submit_button("Check training readiness")
            run_training = st.form_submit_button(
                "Train and compare models", type="primary",
                disabled=bool(st.session_state.get("retailiq_studio_training_busy")),
            )
        if check_readiness:
            try:
                with processing_feedback("Checking training readiness…", "Readiness check complete", expanded=True) as status:
                    status.write("Checking selected features, model settings, and chronological partitions…")
                    readiness = validate_training_readiness(
                        validated["frame"], feature_columns, candidate_models, model_configuration,
                    )
                st.success(
                    f"Ready to train: {readiness['training_rows']:,} training, "
                    f"{readiness['validation_rows']:,} validation, and "
                    f"{readiness['holdout_rows']:,} untouched holdout observations."
                )
                st.caption(f"Validation begins {readiness['validation_start']}; final holdout begins {readiness['holdout_start']}.")
            except ValueError as error:
                st.warning(str(error))
        if run_training:
            if st.session_state.get("retailiq_studio_training_busy"):
                st.info("Training is already running for this session. Please wait for it to finish.")
            else:
                st.session_state["retailiq_studio_training_busy"] = True
                try:
                    with processing_feedback("Preparing model training…", "Training readiness confirmed", expanded=True) as status:
                        status.write("Checking the selected model settings and dated partitions…")
                        readiness = validate_training_readiness(
                            validated["frame"], feature_columns, candidate_models, model_configuration,
                        )
                    total_steps = 2 * len(candidate_models) + 1
                    try:
                        with processing_feedback("Training selected models…", "Training and evaluation complete", expanded=True) as status:
                            status.write("Progress advances after each validation fit, holdout evaluation, and saved result.")
                            progress_bar = st.progress(0.0, text=f"0 of {total_steps} evaluation steps complete")

                            def update_training_progress(message: str, completed: int, total: int) -> None:
                                status.update(label=message, state="running", expanded=True)
                                progress_bar.progress(
                                    completed / total,
                                    text=f"{completed} of {total} evaluation steps complete",
                                )

                            result = train_studio_run(
                                validated["frame"], owner_id=owner_id, dataset_name=validated["dataset_name"],
                                data_source=validated["data_source"], candidate_models=candidate_models,
                                model_configuration=model_configuration, feature_columns=feature_columns, db_path=db_path,
                                dataset_metadata=validated.get("dataset_metadata"),
                                progress_callback=update_training_progress,
                            )
                        st.success(f"Training completed. {result['model_name']} had the lowest validation MAE and is saved in your model registry.")
                    except Exception:
                        logger.exception("ML Studio training failed")
                        st.error("Training couldn't be completed. Your existing saved models remain available.")
                except ValueError as error:
                    st.warning(str(error))
                finally:
                    st.session_state.pop("retailiq_studio_training_busy", None)

    history = studio_history(owner_id, db_path)
    if history:
        st.subheader("Your model registry and training history")
        st.dataframe(pd.DataFrame([{
            "Run date": pd.to_datetime(run["created_at"]).strftime("%Y-%m-%d %H:%M UTC"),
            "Dataset": run["dataset_name"], "Selected model": run["model_name"],
            "Validation MAE": min(value["mae"] for value in run["validation_metrics"].values()),
            "Holdout MAE": run["metrics"][run["model_name"]]["mae"],
            "Holdout RMSE": run["metrics"][run["model_name"]]["rmse"],
            "Active": "Yes" if run["is_active"] else "",
        } for run in history]), hide_index=True, width="stretch")
        active = get_active_studio_run(owner_id, db_path)
        default_run = active["run_id"] if active else history[0]["run_id"]
        run_ids = [run["run_id"] for run in history]
        selected_run_id = st.selectbox(
            "Saved model to activate", run_ids,
            index=run_ids.index(default_run) if default_run in run_ids else 0,
            format_func=lambda run_id: next(
                f"{run['model_name']} · {run['dataset_name']} · {pd.to_datetime(run['created_at']).strftime('%Y-%m-%d')}"
                for run in history if run["run_id"] == run_id
            ),
        )
        selected_record = next(run for run in history if run["run_id"] == selected_run_id)
        loaded_selected = load_studio_artifact(owner_id, selected_run_id, db_path)
        if loaded_selected:
            selected_artifact = loaded_selected[1]
            st.subheader("Interactive model comparison")
            st.caption(f"Selected: {selected_record['model_name']} · dataset: {selected_record['dataset_name']} · final holdout: {selected_artifact['test_rows']:,} observations")
            render_studio_metrics(
                selected_artifact["metrics"], selected_artifact["selection_metrics"], selected_artifact["model_name"],
            )
        with st.expander("Saved model settings and features", expanded=False):
            readable_features = {
                "lag_1": "Previous-day sales", "lag_7": "Previous-week sales",
                "day_of_week_sin": "Day-of-week pattern", "day_of_week_cos": "Day-of-week pattern",
                "day_of_year_sin": "Yearly calendar pattern", "day_of_year_cos": "Yearly calendar pattern",
                "store_id": "Store identity", "product_id": "Product identity", "category": "Product category",
            }
            st.caption("Features used: " + ", ".join(dict.fromkeys(
                readable_features.get(name, name) for name in selected_record["feature_columns"]
            )))
            setting_rows = [
                {"Model": model_name, "Setting": key.replace("_", " ").title(), "Value": str(value)}
                for model_name, settings in selected_record["model_configuration"].items()
                for key, value in settings.items()
            ]
            if setting_rows:
                st.dataframe(pd.DataFrame(setting_rows), hide_index=True, width="stretch")
            else:
                st.caption("The selected baseline copies the previous observed sales value and has no tuning settings.")
        if st.button(
            "Activate saved model for this session", key="activate_studio_model",
            disabled=bool(st.session_state.get("retailiq_studio_activation_busy")),
        ):
            st.session_state["retailiq_studio_activation_busy"] = True
            try:
                with processing_feedback("Preparing the saved model…", "Model activation complete", expanded=True) as status:
                    status.write("Checking the model artifact and its registered training data…")
                    record = activate_studio_model(owner_id, selected_run_id, db_path)
                st.session_state["retailiq_studio_active_run_id"] = selected_run_id
                st.success(f"{record['model_name']} is active for forecasting in this session.")
            except (ValueError, KeyError):
                logger.exception("ML Studio model activation failed")
                st.error("This saved model couldn't be activated. Your current active model is unchanged.")
            finally:
                st.session_state.pop("retailiq_studio_activation_busy", None)


def render_ml_pages(page: str) -> None:
    artifact_path = Path(os.getenv("RETAILIQ_MODEL_PATH", str(DEFAULT_ARTIFACT)))
    db_path = Path(os.getenv("RETAILIQ_DB_PATH", str(DEFAULT_DB_PATH)))
    owner_id = st.session_state.get("retailiq_studio_owner_id")
    active_studio_run = get_active_studio_run(owner_id, db_path) if owner_id else None
    studio_context: dict[str, str] | None = None
    if active_studio_run and owner_id:
        loaded = load_studio_artifact(owner_id, active_studio_run["run_id"], db_path)
        artifact = loaded[1] if loaded else None
        studio_context = {"studio_run_id": active_studio_run["run_id"], "studio_owner_id": owner_id}
    else:
        artifact = load_dashboard_artifact(artifact_path) if artifact_path.exists() else None
    if page == "ML Evaluation":
        st.header("ML Evaluation")
        if artifact is None:
            st.info("Model evaluation isn't available right now. Business analytics remain available.")
            benchmark_path = Path(__file__).parent / "data" / "real_world" / "online_retail_ii_evaluation.json"
            if benchmark_path.is_file():
                benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
                st.subheader("UCI Online Retail II benchmark")
                benchmark_comparison = model_comparison(
                    benchmark["metrics"], benchmark.get("selection_metrics"),
                    benchmark.get("baseline_improvement_pct"), benchmark.get("training_duration"),
                )
                st.dataframe(benchmark_comparison, hide_index=True, width="stretch")
                st.download_button(
                    "Download UCI model comparison (CSV)", dataframe_csv(benchmark_comparison),
                    file_name="retailiq_uci_model_comparison.csv", mime="text/csv",
                )
            return
        st.caption(f"Selected model: {artifact['model_name']} · data: {public_source_label(artifact.get('data_source'))}")
        if artifact.get("validation_cutoff") and artifact.get("training_cutoff"):
            st.caption(
                f"Chronological split: model selection used dates before {artifact['validation_cutoff']}; "
                f"final holdout begins {artifact['training_cutoff']} and was not used for model selection."
            )
        metric_rows = [{
            "Model": name,
            "Validation MAE (units)": artifact.get("selection_metrics", {}).get(name, {}).get("mae"),
            "Validation RMSE (units)": artifact.get("selection_metrics", {}).get(name, {}).get("rmse"),
            "Holdout MAE (units)": values["mae"],
            "Holdout RMSE (units)": values["rmse"],
            "Improvement vs baseline (%)": artifact.get("baseline_improvement_pct", {}).get(name),
            "Fit time (seconds)": artifact.get("training_duration", {}).get(name, {}).get("total_fit_seconds"),
        } for name, values in artifact["metrics"].items()]
        comparison_frame = pd.DataFrame(metric_rows).sort_values("Holdout MAE (units)")
        st.dataframe(comparison_frame, hide_index=True, width="stretch")
        st.download_button(
            "Download model comparison (CSV)", dataframe_csv(comparison_frame),
            file_name="retailiq_model_comparison.csv", mime="text/csv",
        )
        residuals = artifact.get("residual_summary", {})
        if residuals:
            st.subheader("Holdout residual summary")
            residual_rows = [{
                "Model": name,
                "Mean residual (actual − predicted)": values["mean"],
                "Residual standard deviation": values["standard_deviation"],
                "Largest absolute residual": values["maximum_absolute"],
            } for name, values in residuals.items()]
            st.dataframe(pd.DataFrame(residual_rows), hide_index=True, width="stretch")
        diagnostics = artifact.get("training_diagnostics", {}).get("MLPRegressor", {})
        if diagnostics.get("reached_iteration_limit"):
            st.warning(
                f"MLP reached its configured limit ({diagnostics['iterations']:,} of "
                f"{diagnostics['max_iterations']:,} iterations). Treat its score cautiously; "
                "see the real-world evaluation notes for the convergence check."
            )
        metadata = artifact.get("dataset_metadata", {})
        if metadata.get("license"):
            st.caption(f"Dataset license: {metadata['license']} · source: {metadata.get('source_url', 'UCI')}")
        candidate = Path(artifact.get("plot_paths", {}).get(
            "model_comparison", OUTPUTS_DIR / "model_comparison.png"
        ))
        if candidate.exists():
            st.image(str(candidate), caption=f"Model comparison · selected model: {artifact['model_name']}")
        else:
            st.info("The model comparison chart isn't available right now.")
        residual_data = Path(artifact.get("plot_paths", {}).get("residual_data", ""))
        if residual_data.is_file():
            st.download_button(
                "Download holdout residuals (CSV)", residual_data.read_bytes(),
                file_name="retailiq_holdout_residuals.csv", mime="text/csv",
            )
        benchmark_path = Path(__file__).parent / "data" / "real_world" / "online_retail_ii_evaluation.json"
        if benchmark_path.is_file():
            benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
            st.subheader("UCI Online Retail II benchmark")
            benchmark_quality = benchmark["dataset_quality"]
            st.caption(
                f"{benchmark_quality['source_row_count']:,} source transactions · "
                f"{benchmark_quality['retained_transaction_rows']:,} retained transaction rows · "
                f"{benchmark_quality['daily_rows_including_zero_days']:,} daily observations · "
                f"{benchmark_quality['date_start']} to {benchmark_quality['date_end']}"
            )
            st.caption(
                f"Untouched holdout starts {benchmark['training_cutoff']} · "
                f"{benchmark['test_rows']:,} holdout observations · "
                f"[Dataset source]({benchmark_quality['source_url']}) · {benchmark_quality['license']}"
            )
            benchmark_rows = [{
                "Model": name, "Holdout MAE (units)": values["mae"],
                "Holdout RMSE (units)": values["rmse"],
                "Improvement vs naive (%)": benchmark["baseline_improvement_pct"].get(name),
                "Fit time (seconds)": benchmark["training_duration"][name]["total_fit_seconds"],
            } for name, values in benchmark["metrics"].items()]
            st.dataframe(
                pd.DataFrame(benchmark_rows).sort_values("Holdout MAE (units)"),
                hide_index=True, width="stretch",
            )
            st.caption(
                f"Selected on validation: {benchmark['model_name']}. "
                "Residuals are actual minus predicted for the selected holdout model."
            )
            st.dataframe(pd.DataFrame([{
                "Model": benchmark["model_name"], **benchmark["residual_summary"][benchmark["model_name"]],
            }]), hide_index=True, width="stretch")
            residual_path = Path(__file__).parent / benchmark.get("residual_data_path", "")
            if residual_path.is_file():
                st.download_button(
                    "Download UCI holdout residuals (CSV)", residual_path.read_bytes(),
                    file_name="uci_online_retail_ii_holdout_residuals.csv", mime="text/csv",
                )
            if benchmark["training_diagnostics"].get("MLPRegressor", {}).get("reached_iteration_limit"):
                st.warning("The MLP reached its iteration limit in the saved benchmark; its result remains provisional.")
        return
    st.header("Demand Forecasting")
    if artifact is None:
        st.info("Demand forecasting isn't available right now. You can still explore business analytics.")
        return
    st.caption(f"Selected model: {artifact['model_name']} · data: {public_source_label(artifact.get('data_source'))}")
    with st.form("forecast_form"):
        store_options = artifact.get("known_store_ids", [])
        store_label = (
            "Forecast series" if artifact.get("dataset_metadata", {}).get("series_scope")
            else "Store"
        )
        if store_options:
            store_id = st.selectbox(store_label, store_options)
        else:
            store_id = st.text_input(store_label)
        products = artifact.get("known_product_ids", []) or ["all_products"]
        if len(products) > 1:
            product_id = st.selectbox("Product", products)
        else:
            product_id = products[0]
            st.caption(f"Product series: {product_id}")
        categories = artifact.get("product_categories", {}).get(product_id, []) or ["all_products"]
        if len(categories) > 1:
            category = st.selectbox("Category", categories)
        else:
            category = categories[0]
        forecast_date = st.date_input("Forecast date", value=pd.Timestamp.now().date() + pd.Timedelta(days=1))
        manual_override = st.checkbox("Override stored sales history", value=False)
        if manual_override:
            st.caption("Enter both values only when you intentionally want to forecast from values outside the saved store history.")
            left, right = st.columns(2)
            lag_1 = left.number_input("Manual lag 1: units on the previous calendar day", min_value=0.0, value=0.0)
            lag_7 = right.number_input("Manual lag 7: units seven calendar days earlier", min_value=0.0, value=0.0)
        else:
            lag_1 = lag_7 = None
            st.caption("RetailIQ will read the exact prior-day and prior-week values from the saved sales history. Missing dates are reported; they are not filled with zero.")
        submitted = st.form_submit_button(
            "Create forecast", disabled=bool(st.session_state.get("retailiq_forecast_busy")),
        )
    if submitted:
        if st.session_state.get("retailiq_forecast_busy"):
            st.info("Your forecast is already being prepared. Please wait for it to finish.")
        else:
            st.session_state["retailiq_forecast_busy"] = True
            try:
                with processing_feedback("Preparing your forecast…", "Forecast ready", expanded=True) as status:
                    status.write("Sending the request to the forecasting service…")
                    url = os.getenv("RETAILIQ_API_URL", "http://127.0.0.1:8000") + "/predict"
                    request_body = {"date": forecast_date.isoformat(), "store_id": store_id,
                                    "product_id": product_id, "category": category}
                    if studio_context:
                        request_body.update(studio_context)
                    if manual_override:
                        request_body.update(lag_1=lag_1, lag_7=lag_7)
                    api_key = os.getenv("RETAILIQ_API_KEY")
                    headers = {"X-API-Key": api_key} if api_key else {}
                    result = requests.post(url, json=request_body, headers=headers, timeout=5)
                    result.raise_for_status()
                    status.write("Forecast received; updating the result panel…")
                    payload = result.json()
                st.session_state["retailiq_last_prediction"] = {
                    "request": request_body.copy(), "result": payload, "dataset_id": dataset_id,
                }
                st.success(f"Forecast: **{payload['predicted_units']:.1f} units** · model {payload['model_name']}")
                st.caption(f"Data: {public_source_label(payload.get('data_source'))}. Your forecast is ready.")
            except requests.RequestException:
                logger.exception("Demand forecast request failed")
                st.error("We couldn't create the forecast right now. Check the selected store and date, then try again.")
            finally:
                st.session_state.pop("retailiq_forecast_busy", None)
    last_prediction = st.session_state.get("retailiq_last_prediction")
    if last_prediction:
        prediction = last_prediction["result"]
        st.subheader("Most recent forecast")
        st.caption("This report contains the exact request and response from the last successful forecast in this session.")
        st.metric("Predicted units", f"{prediction['predicted_units']:.1f}")
        st.download_button(
            "Download prediction report (CSV)",
            dataframe_csv(prediction_report(prediction, last_prediction["request"])),
            file_name="retailiq_prediction_report.csv", mime="text/csv",
        )


def set_navigation(page: str) -> None:
    st.session_state["retailiq_navigation"] = page


def set_demo_and_open_studio() -> None:
    st.session_state["retailiq_active_dataset"] = "forecast_demo"
    st.session_state["retailiq_navigation"] = "ML Studio"


def _queue_copilot_question(question: str) -> None:
    st.session_state["retailiq_copilot_question"] = question
    st.session_state["retailiq_copilot_mode"] = "Text"
    st.session_state["retailiq_copilot_suggested_submit"] = True


def _clear_copilot_recording_state() -> None:
    """Drop session-held microphone bytes when they are no longer needed."""
    st.session_state.pop("retailiq_voice_audio_expire_key", None)
    st.session_state.pop("retailiq_voice_audio_version", None)
    for key in list(st.session_state):
        if key.startswith("retailiq_copilot_audio_input_"):
            st.session_state.pop(key, None)


def _clear_copilot_conversation(dataset_id: str) -> None:
    st.session_state["retailiq_copilot_history"] = []
    st.session_state["retailiq_copilot_dataset_id"] = dataset_id
    st.session_state["retailiq_copilot_suggested_submit"] = False
    st.session_state.pop("retailiq_copilot_external_consent", None)
    st.session_state.pop("retailiq_voice_transcript", None)
    st.session_state.pop("retailiq_voice_playback", None)
    st.session_state.pop("retailiq_voice_playback_message", None)
    st.session_state.pop("retailiq_voice_notice", None)
    _clear_copilot_recording_state()


def render_help_center(current_page: str, dataset_id: str, frame: pd.DataFrame) -> None:
    st.header("RetailIQ Guide")
    st.caption("Rule-based guidance uses this page and the current session state. It does not use an LLM or connect to live support.")
    selected_help_page = st.selectbox(
        "What are you working on?", list(PAGE_GUIDANCE),
        index=list(PAGE_GUIDANCE).index(current_page) if current_page in PAGE_GUIDANCE else 0,
    )
    guidance = PAGE_GUIDANCE[selected_help_page]
    st.subheader(guidance["purpose"])
    for step in guidance["steps"]:
        st.markdown(f"- {step}")

    owner_id = st.session_state.get("retailiq_studio_owner_id")
    db_path = Path(os.getenv("RETAILIQ_DB_PATH", str(DEFAULT_DB_PATH)))
    active_run = get_active_studio_run(owner_id, db_path) if owner_id else None
    validation = st.session_state.get("retailiq_studio_validated", {})
    forecast_preview = st.session_state.get("retailiq_forecast_preview", {})
    state = {
        "has_upload": bool(st.session_state.get("retailiq_uploaded_dataset_key")) or dataset_id in {
            "business_demo", "forecast_demo", "uci_online_retail_ii",
        },
        "forecast_ready": bool(
            forecast_preview.get("dataset_id") == dataset_id and forecast_preview.get("summary", {}).get("forecast_ready")
        ),
        "studio_validated": bool(validation and validation.get("dataset_id") == dataset_id),
        "has_run": bool(owner_id and studio_history(owner_id, db_path)),
        "has_active_model": bool(active_run),
        "has_prediction": bool(st.session_state.get("retailiq_last_prediction")),
        "row_count": len(frame),
    }
    action_label, action_help = next_action(selected_help_page, state)
    destination = {
        "Upload a dataset": "Dataset Manager", "Validate forecasting fields": "Dataset Manager",
        "Explore the data": "Business Overview", "Open ML Studio": "ML Studio",
        "Review the dataset mapping": "Dataset Manager", "Map and validate fields": "ML Studio",
        "Train and compare": "ML Studio", "Activate a saved model": "ML Studio",
        "Review model evaluation": "ML Evaluation", "Create a forecast": "Demand Forecasting",
        "Export the prediction": "Demand Forecasting", "Open Dataset Manager": "Dataset Manager",
        "Explore data quality": "Data Quality", "Continue your workflow": "Business Overview",
    }.get(action_label, "Business Overview")
    st.info(f"**Suggested next action:** {action_help}")
    st.button(action_label, type="primary", on_click=set_navigation, args=(destination,))

    with st.expander("Frequently asked questions"):
        for question, answer in FAQ:
            st.markdown(f"**{question}**  \n{answer}")
    with st.expander("Troubleshooting"):
        for problem, guidance_text in TROUBLESHOOTING:
            st.markdown(f"**{problem}**  \n{guidance_text}")

    st.divider()
    st.subheader("RetailIQ Assistant")
    st.caption(
        "Ask about KPIs, top products, sales trends, categories, data quality, model comparison, "
        "your latest forecast, or RetailIQ guidance. Results use read-only tools on this active session."
    )
    prior_dataset_id = st.session_state.get("retailiq_copilot_dataset_id")
    history, context_changed = scope_history(
        st.session_state.get("retailiq_copilot_history", []), prior_dataset_id, dataset_id,
    )
    if prior_dataset_id != dataset_id:
        st.session_state["retailiq_copilot_history"] = history
        st.session_state["retailiq_copilot_dataset_id"] = dataset_id
        st.session_state["retailiq_copilot_external_consent"] = False
        st.session_state.pop("retailiq_voice_transcript", None)
        st.session_state.pop("retailiq_voice_playback", None)
        st.session_state.pop("retailiq_voice_playback_message", None)
        st.session_state.pop("retailiq_voice_notice", None)
        _clear_copilot_recording_state()
        if context_changed:
            st.info("The active dataset changed, so the prior assistant conversation was cleared.")
    if st.button("Clear conversation", key="retailiq_copilot_clear", type="secondary"):
        _clear_copilot_conversation(dataset_id)
        st.rerun()
    readiness_state = st.session_state.get("retailiq_forecast_preview", {})
    if readiness_state.get("dataset_id") != dataset_id:
        readiness_state = None
    evaluation = _copilot_evaluation(dataset_id)
    knowledge_index = KnowledgeIndex(os.getenv("RETAILIQ_COPILOT_INDEX_PATH", str(DEFAULT_INDEX_PATH)))
    try:
        knowledge_index.ensure_current()
    except Exception:
        logger.exception("Assistant knowledge index could not be prepared")
    context = build_approved_context(
        frame, dataset_id=dataset_id,
        forecast_readiness=(readiness_state or {}).get("summary"),
        evaluation=evaluation,
    )
    provider_is_configured = configured_provider() is not None
    tool_selection_enabled = (
        provider_is_configured
        and os.getenv("RETAILIQ_COPILOT_LLM_TOOL_SELECTION", "").strip().casefold() == "true"
    )
    if provider_is_configured:
        st.warning(
            "An external AI provider is configured. "
            + ("Tool selection is enabled; with your consent, only your question and public tool schemas are sent. "
               if tool_selection_enabled else "Tool selection is disabled, so this assistant conversation stays local. ")
            + "Active dataset values, raw rows, credentials, and file paths are excluded from tool selection."
        )
    else:
        st.info("Answers stay local. No dataset information is sent to an AI provider by default.")
    external_consent = False
    if provider_is_configured and tool_selection_enabled:
        external_consent = st.checkbox(
            "I consent to sending my question and public tool schemas to the configured provider for tool selection.",
            key="retailiq_copilot_external_consent",
        )
    st.caption("Unavailable values are labeled as unavailable instead of estimated or filled in.")
    st.caption("Suggested questions: top products · monthly sales and units trends · compare categories · what does MAE mean")
    suggestion_cols = st.columns(4)
    suggestions = (
        "Show my top products by revenue",
        "Compare monthly revenue and units trends",
        "Compare category performance and top products",
        "What does MAE mean?",
    )
    for column, suggestion in zip(suggestion_cols, suggestions):
        with column:
            st.button(
                suggestion, key=f"copilot_suggestion_{suggestions.index(suggestion)}",
                on_click=_queue_copilot_question, args=(suggestion,),
            )
    copilot_mode = st.selectbox(
        "Assistant mode", ("Text", "Voice"), key="retailiq_copilot_mode",
        help="Voice recording and playback use local speech components when configured.",
    )
    voice_submit = False
    if copilot_mode == "Text":
        _clear_copilot_recording_state()
        st.session_state.pop("retailiq_voice_notice", None)
        with st.form("retailiq_copilot_form", clear_on_submit=True):
            question = st.text_input(
                "Ask RetailIQ", placeholder="For example: What does MAE mean?",
                max_chars=1000, key="retailiq_copilot_question",
            )
            submitted = st.form_submit_button("Ask assistant", type="primary")
        submitted = submitted or st.session_state.pop("retailiq_copilot_suggested_submit", False)
    else:
        st.caption("Voice clips are processed locally, limited to 30 seconds and 2 MiB, and are not saved as recordings.")
        expired_audio_key = st.session_state.pop("retailiq_voice_audio_expire_key", None)
        if isinstance(expired_audio_key, str):
            st.session_state.pop(expired_audio_key, None)
        audio_version = st.session_state.setdefault("retailiq_voice_audio_version", 0)
        audio_key = f"retailiq_copilot_audio_input_{audio_version}"
        audio = st.audio_input("Record a question", sample_rate=16000, key=audio_key)
        voice_notice = st.session_state.pop("retailiq_voice_notice", None)
        if voice_notice:
            st.info(voice_notice)
        left, right = st.columns([1, 1])
        with left:
            transcribe_clicked = st.button("Transcribe recording", type="secondary", disabled=audio is None,
                                           key="retailiq_voice_transcribe")
        if transcribe_clicked and audio is not None:
            from copilot.voice import VoiceUnavailable, transcribe_wav
            with st.status("Transcribing on this device", expanded=False) as voice_status:
                try:
                    transcript = transcribe_wav(audio.getvalue())
                    st.session_state["retailiq_voice_transcript"] = transcript
                    st.session_state["retailiq_voice_notice"] = "Transcription is ready. Review or edit it before asking the assistant."
                    voice_status.update(label="Transcription ready to review", state="complete")
                except VoiceUnavailable as exc:
                    st.session_state.pop("retailiq_voice_transcript", None)
                    st.session_state["retailiq_voice_notice"] = str(exc)
                    voice_status.update(label="Transcription unavailable", state="error")
                    st.error(str(exc))
                finally:
                    st.session_state["retailiq_voice_audio_expire_key"] = audio_key
                    st.session_state["retailiq_voice_audio_version"] = audio_version + 1
            st.rerun()
        with st.form("retailiq_voice_transcript_form", clear_on_submit=False):
            question = st.text_area(
                "Review or edit the transcript", max_chars=1000,
                key="retailiq_voice_transcript", placeholder="Your transcription will appear here.",
            )
            voice_submit = st.form_submit_button("Ask assistant with transcript", type="primary")
        submitted = voice_submit
        if submitted and not question.strip():
            st.info("Enter a question or transcribe a short recording before submitting.")
    if submitted and question.strip():
        st.session_state.pop("retailiq_voice_playback", None)
        st.session_state.pop("retailiq_voice_playback_message", None)
        prediction_state = st.session_state.get("retailiq_last_prediction", {})
        prediction_result = prediction_state.get("result", {}) if isinstance(prediction_state, dict) else {}
        latest_forecast = {
            key: prediction_result.get(key)
            for key in ("date", "predicted_units", "model_name", "data_source")
            if isinstance(prediction_result, dict) and key in prediction_result
        } if isinstance(prediction_state, dict) and prediction_state.get("dataset_id") == dataset_id else None
        tool_context = ToolContext(
            frame=frame, dataset_id=dataset_id, approved_data=context,
            forecast_readiness=(readiness_state or {}).get("summary"),
            latest_forecast=latest_forecast or None, knowledge_index=knowledge_index,
        )
        provider = configured_provider() if external_consent and tool_selection_enabled else None
        with st.status("Preparing your answer", expanded=True) as status:
            def report_progress(stage: str, detail: str) -> None:
                status.update(label=f"{stage} · {detail}", state="running", expanded=True)

            try:
                result = answer_copilot_question(
                    question, context, knowledge_index,
                    allow_external_context=external_consent,
                    tool_context=tool_context, tool_selector=provider,
                    allow_external_tool_selection=tool_selection_enabled and external_consent,
                    conversation_history=history,
                    progress_callback=report_progress,
                )
            except Exception:
                result = None
            if result is None:
                status.update(label="Request unavailable · please try again", state="error", expanded=False)
            else:
                status.update(label="Answer ready", state="complete", expanded=False)
        if result is None:
            from copilot.service import CopilotAnswer

            result = CopilotAnswer("I couldn't complete that request. Please try again or use a suggested question.", "Unavailable")
        history = st.session_state.setdefault("retailiq_copilot_history", [])
        artifacts = list(result.artifacts)
        tool_names = [item.get("tool_name") for item in artifacts if isinstance(item.get("tool_name"), str)]
        history.append({"question": safe_display_question(question), "text": result.text, "source": result.source,
                        "source_refs": list(result.source_refs), "table": result.table,
                        "chart": result.chart, "tool_name": result.tool_name,
                        "tool_names": tool_names or ([result.tool_name] if result.tool_name else []),
                        "memory_question": result.memory_question or safe_display_question(question),
                        "artifacts": artifacts})
        st.session_state["retailiq_copilot_history"] = history[-40:]
    for message_index, message in enumerate(st.session_state.get("retailiq_copilot_history", [])):
        with st.chat_message("user"):
            st.write(message["question"])
        with st.chat_message("assistant"):
            st.write(message["text"])
            st.caption(message["source"])
            speak_key = f"retailiq_speak_{message_index}"
            if st.button("Speak answer", key=speak_key):
                from copilot.voice import VoiceUnavailable, synthesize_speech
                try:
                    st.session_state["retailiq_voice_playback"] = synthesize_speech(message["text"])
                    st.session_state["retailiq_voice_playback_message"] = message_index
                except VoiceUnavailable as exc:
                    st.error(str(exc))
            if st.session_state.get("retailiq_voice_playback_message") == message_index:
                st.audio(st.session_state["retailiq_voice_playback"], format="audio/wav")
            artifacts = message.get("artifacts") or [{
                "tool_name": message.get("tool_name"), "source": message.get("source"),
                "source_refs": message.get("source_refs"), "table": message.get("table"),
                "chart": message.get("chart"),
            }]
            for artifact in artifacts:
                if artifact.get("tool_name"):
                    st.caption(f"Read-only tool: {artifact['tool_name']} · {artifact.get('source', message['source'])}")
                if artifact.get("source_refs"):
                    st.caption("Sources: " + " · ".join(artifact["source_refs"]))
                if artifact.get("table"):
                    st.dataframe(pd.DataFrame(artifact["table"]), hide_index=True, width="stretch")
                chart_data = artifact.get("chart")
                if isinstance(chart_data, dict) and chart_data.get("data"):
                    chart_frame = pd.DataFrame(chart_data["data"])
                    x_axis, y_axis = chart_data.get("x"), chart_data.get("y")
                    if x_axis in chart_frame and y_axis in chart_frame:
                        st.caption(chart_data.get("title", "Verified data chart"))
                        if chart_data.get("type") == "line":
                            st.line_chart(chart_frame.set_index(x_axis)[[y_axis]])
                        else:
                            st.bar_chart(chart_frame.set_index(x_axis)[[y_axis]])


def _copilot_evaluation(dataset_id: str) -> dict[str, object] | None:
    """Read the current session's evaluation artifact without exposing its path."""
    db_path = Path(os.getenv("RETAILIQ_DB_PATH", str(DEFAULT_DB_PATH)))
    owner_id = st.session_state.get("retailiq_studio_owner_id")
    try:
        active_run = get_active_studio_run(owner_id, db_path) if owner_id else None
        if active_run and owner_id:
            loaded = load_studio_artifact(owner_id, active_run["run_id"], db_path)
            if loaded:
                return {
                    "model_name": loaded[1].get("model_name"),
                    "metrics": loaded[1].get("metrics"),
                }
            return None
        path = Path(os.getenv("RETAILIQ_MODEL_PATH", str(DEFAULT_ARTIFACT)))
        if path.is_file():
            artifact = load_dashboard_artifact(path)
            if artifact:
                return {"model_name": artifact.get("model_name"), "metrics": artifact.get("metrics")}
        benchmark_path = Path(__file__).parent / "data" / "real_world" / "online_retail_ii_evaluation.json"
        if dataset_id == "uci_online_retail_ii" and benchmark_path.is_file():
            benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
            return {"model_name": benchmark.get("model_name"), "metrics": benchmark.get("metrics")}
    except Exception:
        logger.exception("Assistant could not read an evaluation summary")
    return None


GUIDED_STEPS = [
    ("Upload", "Dataset Manager"), ("Validate", "Data Quality"),
    ("Analyze", "Business Overview"), ("Train", "ML Studio"),
    ("Evaluate", "ML Evaluation"), ("Predict", "Demand Forecasting"),
    ("Export", "Demand Forecasting"),
]


def render_guided_navigation(current_page: str) -> None:
    st.caption("Guided workflow · continue at any step")
    columns = st.columns(len(GUIDED_STEPS))
    for column, (label, destination) in zip(columns, GUIDED_STEPS):
        column.button(
            label, key=f"guided_{label.casefold()}",
            type="primary" if destination == current_page else "secondary",
            on_click=set_navigation, args=(destination,),
            help=f"Open {destination}",
        )


st.title("RetailIQ")
st.caption("Retail performance and demand intelligence")
pages = ["Business Overview", "Dataset Manager", "Sales Analytics", "Data Quality", "ML Studio", "ML Evaluation", "Demand Forecasting", "Help Center"]
page = st.sidebar.radio("Navigate", pages, key="retailiq_navigation")
render_guided_navigation(page)
available_datasets = dataset_choices()
pending_dataset = st.session_state.pop("retailiq_pending_dataset_key", None)
if pending_dataset in available_datasets:
    st.session_state["retailiq_active_dataset"] = pending_dataset
if st.session_state.get("retailiq_active_dataset") not in available_datasets:
    st.session_state["retailiq_active_dataset"] = "business_demo"
dataset_id = st.sidebar.selectbox(
    "Active dataset",
    options=list(available_datasets),
    format_func=lambda key: available_datasets[key],
    key="retailiq_active_dataset",
)
try:
    frame, source_name, source_detail = active_frame(dataset_id)
    st.info(f"**Active dataset:** {source_name} · **Source:** {source_detail} · **Records:** {len(frame):,}")
    if page == "Dataset Manager":
        render_dataset_manager()
    elif page == "ML Studio":
        render_ml_studio()
    elif page == "Business Overview":
        st.header("Business Overview")
        st.info("Start with the active dataset, then follow the guided steps above to validate, analyze, train, evaluate, and forecast.")
        st.button(
            "Try the forecasting demo", on_click=set_demo_and_open_studio,
            help="Selects the included synthetic daily-series demo and opens ML Studio. Existing datasets are preserved.",
        )
        with st.spinner("Calculating business insights and rendering charts…", show_time=True):
            render_analytics(frame, source_name, dataset_id)
    elif page == "Sales Analytics":
        st.header("Sales Analytics")
        with st.spinner("Calculating business insights and rendering charts…", show_time=True):
            render_analytics(frame, source_name, dataset_id)
    elif page == "Data Quality":
        render_data_quality(frame, dataset_id)
    elif page == "Help Center":
        render_help_center(page, dataset_id, frame)
    else:
        render_ml_pages(page)
except Exception:
    logger.exception("RetailIQ dashboard page failed to render: %s", page)
    st.error("This page couldn't be loaded right now. Refresh the page or choose another section.")
