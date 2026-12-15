"""Typed, bounded, read-only business tool registry for the active session."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from analytics import (
    calculate_kpis, category_summary, daily_sales, filter_data, infer_columns,
    quality_report,
)
from .knowledge import KnowledgeIndex
from .rag import answer_from_knowledge
from .service import UNSUPPORTED_BREAKDOWN, safe_display_question


MAX_TOOL_ROWS = 10
MAX_CHART_POINTS = 36
MAX_PARAMETER_VALUES = 5
UNSUPPORTED_REQUEST = re.compile(
    r"(?i)(?:\b(?:customer|client|buyer)\s+(?:emails?|names?|phone numbers?|addresses?|records?)\b|"
    r"\barbitrary\s+sql\b|\b(?:run|execute)\s+sql\b|\b(?:execute|run)\s+(?:python|code|scripts?)\b|"
    r"\b(?:read|access)\s+(?:local|internal)\s+files?\b|"
    r"\bwhich products?\b.*\b(?:grew|growth|increased|decreased)\b|"
    r"\b(?:activate|deploy|retrain|delete|update|modify)\b)"
)


class FilterParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_date: date | None = None
    end_date: date | None = None
    categories: list[str] = Field(default_factory=list, max_length=MAX_PARAMETER_VALUES)
    products: list[str] = Field(default_factory=list, max_length=MAX_PARAMETER_VALUES)
    stores: list[str] = Field(default_factory=list, max_length=MAX_PARAMETER_VALUES)

    @model_validator(mode="after")
    def valid_range(self) -> "FilterParameters":
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date")
        for values in (self.categories, self.products, self.stores):
            if any(not value.strip() or len(value) > 120 for value in values):
                raise ValueError("Filter values must be short, non-empty labels")
            if len(values) != len(set(values)):
                raise ValueError("Filter values must be unique")
        return self


class KPIParameters(FilterParameters):
    pass


class TopProductsParameters(FilterParameters):
    metric: Literal["revenue", "quantity"] = "revenue"
    limit: int = Field(default=5, ge=1, le=MAX_TOOL_ROWS)


class SalesTrendParameters(FilterParameters):
    period: Literal["day", "week", "month", "quarter"] = "month"
    metric: Literal["revenue", "quantity"] = "revenue"


class CategoryParameters(FilterParameters):
    metric: Literal["revenue", "quantity"] = "revenue"
    limit: int = Field(default=MAX_TOOL_ROWS, ge=1, le=MAX_TOOL_ROWS)


class QualityParameters(FilterParameters):
    pass


class ModelComparisonParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LatestForecastParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KnowledgeParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


@dataclass(frozen=True)
class ToolContext:
    """The current session's active frame and already-approved session summaries."""

    frame: pd.DataFrame
    dataset_id: str
    approved_data: dict[str, object]
    forecast_readiness: dict[str, object] | None = None
    latest_forecast: dict[str, object] | None = None
    knowledge_index: KnowledgeIndex | None = None


@dataclass(frozen=True)
class ToolCall:
    tool_name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ToolSelection:
    tool_name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    answer: str
    source: str
    table: list[dict[str, object]] | None = None
    chart: dict[str, object] | None = None
    source_refs: tuple[str, ...] = ()


class ToolSelector(Protocol):
    """Optional selector; the registry validates its output before execution."""

    def select_tool(self, question: str, tool_catalog: list[dict[str, object]]) -> ToolSelection: ...


ToolHandler = Any


def parse_tool_selection(raw: object) -> ToolSelection:
    """Parse an exact, bounded tool-call schema from a selector response."""
    import json

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            raise ValueError("Tool selection was not valid JSON.") from None
    if (
        not isinstance(raw, dict) or set(raw) != {"tool_name", "arguments"}
        or not isinstance(raw["tool_name"], str) or len(raw["tool_name"]) > 64
        or not isinstance(raw["arguments"], dict) or len(raw["arguments"]) > 12
    ):
        raise ValueError("Tool selection did not match the approved schema.")
    return ToolSelection(raw["tool_name"], raw["arguments"])


def _unavailable(tool: str, detail: str = "That information is unavailable for the active dataset.") -> ToolResult:
    return ToolResult(tool, detail, "Unavailable")


def _filtered_frame(frame: pd.DataFrame, columns: dict[str, str | None], args: FilterParameters) -> pd.DataFrame | None:
    for key, selected in ("category", args.categories), ("product", args.products), ("store", args.stores):
        if not selected:
            continue
        column = columns.get(key)
        if not column or column not in frame:
            return None
        available = {str(value) for value in frame[column].dropna().unique()}
        if set(selected) - available:
            return None
    return filter_data(
        frame, columns, start_date=args.start_date, end_date=args.end_date,
        categories=args.categories or None, products=args.products or None, stores=args.stores or None,
    )


def _safe_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) and abs(number) != float("inf") else None


def _to_table(frame: pd.DataFrame, *, limit: int = MAX_TOOL_ROWS) -> list[dict[str, object]]:
    table: list[dict[str, object]] = []
    for row in frame.head(min(limit, MAX_CHART_POINTS)).to_dict(orient="records"):
        safe: dict[str, object] = {}
        for key, value in row.items():
            if isinstance(value, (pd.Timestamp, date)):
                safe[str(key)] = value.isoformat()
            elif isinstance(value, bool):
                safe[str(key)] = value
            elif isinstance(value, (int, float)) and pd.notna(value):
                safe[str(key)] = int(value) if isinstance(value, int) else float(value)
            elif isinstance(value, str):
                label = value if safe_display_question(value) == value else "[redacted]"
                safe[str(key)] = label if len(label) <= 160 else label[:157] + "..."
            elif value is None:
                safe[str(key)] = None
        table.append(safe)
    return table


def _filters_caption(args: FilterParameters) -> str:
    filters = []
    if args.start_date or args.end_date:
        filters.append(f"dates {args.start_date or 'start'} to {args.end_date or 'latest'}")
    if args.categories:
        filters.append("selected categories")
    if args.products:
        filters.append("selected products")
    if args.stores:
        filters.append("selected stores")
    return f" Filters: {', '.join(filters)}." if filters else ""


def _run_kpis(context: ToolContext, args: KPIParameters) -> ToolResult:
    columns = infer_columns(context.frame)
    selected = _filtered_frame(context.frame, columns, args)
    if selected is None:
        return _unavailable("business_kpis", "One or more requested filters are not available in this dataset.")
    if selected.empty:
        return _unavailable("business_kpis", "No records match those filters.")
    result = calculate_kpis(selected, columns)
    names = {
        "revenue": "Revenue", "transactions": "Transactions", "units_sold": "Units sold",
        "unique_products": "Unique products", "unique_stores": "Unique stores",
        "average_rating": "Average rating", "return_rate": "Return rate",
    }
    rows = []
    for key, label in names.items():
        value = _safe_float(result.get(key))
        status = result.get("metric_status", {}).get(key, "unavailable")
        if key == "return_rate" and value is not None:
            value *= 100
        rows.append({"metric": label, "value": value, "status": status})
    available = [f"{row['metric']}: {row['value']:,.2f}" for row in rows if row["value"] is not None]
    absent = [row["metric"] for row in rows if row["value"] is None]
    text = "Active dataset KPIs — " + ("; ".join(available) if available else "no supported KPI values")
    if absent:
        text += f". Unavailable: {', '.join(absent)}"
    if result.get("revenue") is not None:
        text += ". Currency is not inferred."
    return ToolResult("business_kpis", text + _filters_caption(args), "Verified application data", rows)


def _value_series(frame: pd.DataFrame, columns: dict[str, str | None], metric: str) -> pd.Series | None:
    if metric == "quantity":
        name = columns.get("units")
        return pd.to_numeric(frame[name], errors="coerce") if name and name in frame else None
    revenue = columns.get("revenue")
    if revenue and revenue in frame:
        return pd.to_numeric(frame[revenue], errors="coerce")
    units, price = columns.get("units"), columns.get("price")
    if units and price and units in frame and price in frame:
        return pd.to_numeric(frame[units], errors="coerce") * pd.to_numeric(frame[price], errors="coerce")
    return None


def _run_top_products(context: ToolContext, args: TopProductsParameters) -> ToolResult:
    columns = infer_columns(context.frame)
    product = columns.get("product")
    selected = _filtered_frame(context.frame, columns, args)
    if selected is None:
        return _unavailable("top_products", "One or more requested filters are not available in this dataset.")
    if not product or product not in selected:
        return _unavailable("top_products", "Product-level performance is unavailable because no product field was found.")
    values = _value_series(selected, columns, args.metric)
    if values is None:
        requested = "quantity" if args.metric == "quantity" else "revenue"
        return _unavailable("top_products", f"Product {requested} is unavailable because the required source fields are missing.")
    work = pd.DataFrame({"product": selected[product].astype("string"), "value": values}, index=selected.index).dropna()
    grouped = work.groupby("product", dropna=True)["value"].sum(min_count=1).sort_values(ascending=False).head(args.limit)
    if grouped.empty:
        return _unavailable("top_products", "No product values are available for those filters.")
    label = "revenue" if args.metric == "revenue" else "quantity"
    result_frame = grouped.rename(label).reset_index()
    table = _to_table(result_frame, limit=args.limit)
    answer = f"Top {len(table)} products by {label} in the active dataset" + _filters_caption(args)
    chart = {"type": "bar", "title": f"Top products by {label}", "x": "product", "y": label, "data": table}
    return ToolResult("top_products", answer, "Verified application data", table, chart)


def _period_rule(period: str) -> str:
    return {"day": "D", "week": "W-SUN", "month": "MS", "quarter": "QS"}[period]


def _run_sales_trends(context: ToolContext, args: SalesTrendParameters) -> ToolResult:
    columns = infer_columns(context.frame)
    selected = _filtered_frame(context.frame, columns, args)
    if selected is None:
        return _unavailable("sales_trends", "One or more requested filters are not available in this dataset.")
    if selected.empty:
        return _unavailable("sales_trends", "No records match those filters.")
    daily = daily_sales(selected, columns)
    value_column = "revenue" if args.metric == "revenue" else "units"
    if "date" not in daily or value_column not in daily:
        label = "revenue" if args.metric == "revenue" else "quantity"
        return _unavailable("sales_trends", f"A dated {label} trend is unavailable in this dataset.")
    daily = daily.dropna(subset=[value_column]).set_index("date")
    grouped = daily[value_column].resample(_period_rule(args.period)).sum(min_count=1).dropna()
    if grouped.empty:
        return _unavailable("sales_trends", "No dated values are available for that trend.")
    trend = grouped.tail(MAX_CHART_POINTS).rename("value").reset_index()
    if len(grouped) > MAX_CHART_POINTS:
        note = f" Showing the latest {MAX_CHART_POINTS} of {len(grouped)} periods."
    else:
        note = ""
    unit = "revenue (currency not inferred)" if args.metric == "revenue" else "units"
    period_label = {"day": "Daily", "week": "Weekly", "month": "Monthly", "quarter": "Quarterly"}[args.period]
    table = _to_table(trend, limit=MAX_CHART_POINTS)
    chart = {"type": "line", "title": f"{period_label} sales trend", "x": "date", "y": "value", "data": table}
    return ToolResult(
        "sales_trends",
        f"{period_label} {unit} trend from {trend['date'].min().date()} to {trend['date'].max().date()}.{note}" + _filters_caption(args),
        "Verified application data", table, chart,
    )


def _run_category_performance(context: ToolContext, args: CategoryParameters) -> ToolResult:
    columns = infer_columns(context.frame)
    selected = _filtered_frame(context.frame, columns, args)
    if selected is None:
        return _unavailable("category_performance", "One or more requested filters are not available in this dataset.")
    category_column = columns.get("category")
    if not category_column or category_column not in selected:
        return _unavailable("category_performance", "Category comparisons are unavailable because no category field was found.")
    summary = category_summary(selected, columns)
    value_column = "revenue" if args.metric == "revenue" else "units"
    if value_column not in summary:
        return _unavailable("category_performance", f"Category {args.metric} is unavailable in this dataset.")
    result = summary.rename(columns={"category": "category"})[["category", value_column]].dropna()
    result = result.sort_values(value_column, ascending=False).head(args.limit).reset_index(drop=True)
    if result.empty:
        return _unavailable("category_performance", "No category values are available for those filters.")
    label = "revenue" if args.metric == "revenue" else "quantity"
    table = _to_table(result.rename(columns={value_column: label}), limit=args.limit)
    chart = {"type": "bar", "title": f"Category comparison by {label}", "x": "category", "y": label, "data": table}
    return ToolResult("category_performance", f"Category comparison by {label}" + _filters_caption(args), "Verified application data", table, chart)


def _run_quality(context: ToolContext, args: QualityParameters) -> ToolResult:
    columns = infer_columns(context.frame)
    selected = _filtered_frame(context.frame, columns, args)
    if selected is None:
        return _unavailable("dataset_quality", "One or more requested filters are not available in this dataset.")
    quality = quality_report(selected, columns)
    readiness = context.forecast_readiness
    forecast_state = (
        "ready" if readiness and readiness.get("forecast_ready") is True
        else "not ready" if readiness and readiness.get("forecast_ready") is False
        else "not checked"
    )
    coverage = quality.get("date_coverage")
    coverage_text = (
        f"{coverage['start']} to {coverage['end']} ({coverage['valid_dates']} valid dates)"
        if isinstance(coverage, dict) else "unavailable"
    )
    rows = [
        {"check": "Rows", "value": int(quality["rows"])},
        {"check": "Columns", "value": int(quality["columns"])},
        {"check": "Missing cells", "value": int(quality["missing_cells"])},
        {"check": "Duplicate rows", "value": int(quality["duplicate_rows"])},
        {"check": "Date coverage", "value": coverage_text},
        {"check": "Forecast readiness", "value": forecast_state},
    ]
    return ToolResult(
        "dataset_quality",
        f"Dataset quality: {len(selected):,} rows, {quality['missing_cells']:,} missing cells, "
        f"{quality['duplicate_rows']:,} duplicate rows; date coverage {coverage_text}; "
        f"forecast readiness {forecast_state}." + _filters_caption(args),
        "Verified application data", rows,
    )


def _run_model_comparison(context: ToolContext, _: ModelComparisonParameters) -> ToolResult:
    evaluation = context.approved_data.get("model_evaluation")
    if not isinstance(evaluation, dict):
        return _unavailable("model_comparison", "Model comparison is unavailable because no valid evaluation is loaded.")
    metrics = evaluation.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return _unavailable("model_comparison", "Model comparison metrics are unavailable.")
    allowed_models = {"Naive lag_1", "KNeighborsRegressor", "RandomForestRegressor", "MLPRegressor"}
    selected = evaluation.get("selected_model")
    if selected not in allowed_models:
        selected = None
    rows = []
    for model, values in metrics.items():
        if model not in allowed_models or not isinstance(values, dict):
            continue
        mae, rmse = _safe_float(values.get("mae")), _safe_float(values.get("rmse"))
        rows.append({"model": str(model), "holdout_mae": mae, "holdout_rmse": rmse, "selected": model == selected})
    rows = sorted(rows, key=lambda row: row["holdout_mae"] if row["holdout_mae"] is not None else float("inf"))[:MAX_TOOL_ROWS]
    if not rows:
        return _unavailable("model_comparison", "Model comparison metrics are unavailable.")
    table = _to_table(pd.DataFrame(rows))
    best = next((row for row in rows if row["selected"]), rows[0])
    chart_rows = [{"model": row["model"], "MAE": row["holdout_mae"], "RMSE": row["holdout_rmse"]} for row in rows]
    chart = {"type": "bar", "title": "Model holdout error comparison", "x": "model", "y": "MAE", "data": chart_rows}
    return ToolResult(
        "model_comparison",
        f"Holdout comparison for {len(rows)} models. Model shown: {best['model']}; "
        f"MAE {_format(best['holdout_mae'])}, RMSE {_format(best['holdout_rmse'])} units.",
        "Verified model evaluation", table, chart,
    )


def _format(value: float | None) -> str:
    return f"{value:,.2f}" if value is not None else "unavailable"


def _run_latest_forecast(context: ToolContext, _: LatestForecastParameters) -> ToolResult:
    result = context.latest_forecast
    if not isinstance(result, dict):
        return _unavailable("latest_forecast", "No forecast result is available in the current session.")
    date_value = result.get("date")
    units = _safe_float(result.get("predicted_units"))
    model = result.get("model_name")
    allowed_models = {"Naive lag_1", "KNeighborsRegressor", "RandomForestRegressor", "MLPRegressor"}
    if not isinstance(date_value, str) or units is None or model not in allowed_models:
        return _unavailable("latest_forecast", "The current session forecast result is incomplete.")
    try:
        date_value = pd.Timestamp(date_value).date().isoformat()
    except (TypeError, ValueError):
        return _unavailable("latest_forecast", "The current session forecast result is incomplete.")
    row = {"date": date_value, "predicted_units": units, "model": model}
    return ToolResult("latest_forecast", f"Latest session forecast: {units:,.2f} units for {date_value}, using {model}.", "Verified session forecast", [row])


def _run_knowledge(context: ToolContext, args: KnowledgeParameters) -> ToolResult:
    if context.knowledge_index is None:
        return _unavailable("knowledge_search", "Approved RetailIQ guidance is unavailable right now.")
    answer = answer_from_knowledge(args.question, context.knowledge_index)
    return ToolResult("knowledge_search", answer.text, "RetailIQ documentation" if answer.source_refs else "Unavailable", source_refs=answer.source_refs)


@dataclass(frozen=True)
class _ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler


class ToolRegistry:
    """Fixed allowlist with schema validation and one-call bounded execution."""

    def __init__(self):
        self._specs = {
            spec.name: spec for spec in (
                _ToolSpec("business_kpis", "Summarize supported business KPIs for the active dataset.", KPIParameters, _run_kpis),
                _ToolSpec("top_products", "Rank up to ten active-dataset products by recorded revenue or quantity.", TopProductsParameters, _run_top_products),
                _ToolSpec("sales_trends", "Aggregate active-dataset sales by day, week, month, or quarter.", SalesTrendParameters, _run_sales_trends),
                _ToolSpec("category_performance", "Compare up to ten active-dataset categories by revenue or quantity.", CategoryParameters, _run_category_performance),
                _ToolSpec("dataset_quality", "Summarize data quality and current forecasting readiness.", QualityParameters, _run_quality),
                _ToolSpec("model_comparison", "Compare recorded model holdout MAE and RMSE.", ModelComparisonParameters, _run_model_comparison),
                _ToolSpec("latest_forecast", "Read the most recent forecast result in this session.", LatestForecastParameters, _run_latest_forecast),
                _ToolSpec("knowledge_search", "Retrieve a cited excerpt from approved RetailIQ guidance.", KnowledgeParameters, _run_knowledge),
            )
        }

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def catalog(self) -> list[dict[str, object]]:
        return [
            {"name": spec.name, "description": spec.description, "parameters": spec.args_model.model_json_schema()}
            for spec in self._specs.values()
        ]

    def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        spec = self._specs.get(call.tool_name)
        if spec is None:
            return _unavailable("unavailable", "That request is outside the approved read-only Copilot tools.")
        try:
            params = spec.args_model.model_validate(call.arguments)
        except (ValidationError, TypeError, ValueError):
            return _unavailable(spec.name, "I couldn't apply those filters. Check the dates and choose supported filter values.")
        try:
            return spec.handler(context, params)
        except Exception:
            # Tool failures are isolated; internal paths and exception text stay server-side.
            return _unavailable(spec.name, "That result is temporarily unavailable. Try again or open the matching RetailIQ page.")


def _find_filter_values(frame: pd.DataFrame, column: str | None, question: str) -> list[str]:
    if not column or column not in frame:
        return []
    values = frame[column].dropna().astype(str).unique().tolist()
    if len(values) > 2000:
        return []
    normalized = question.casefold()
    found = [
        value for value in values
        if len(value) <= 120 and re.search(
            rf"(?<![\w]){re.escape(value.casefold())}(?![\w])", normalized,
        )
    ]
    return sorted(set(found), key=lambda value: (-len(value), value))[:MAX_PARAMETER_VALUES]


def _date_filters(question: str) -> dict[str, object]:
    matches = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", question)
    if len(matches) >= 2:
        return {"start_date": matches[0], "end_date": matches[1]}
    if len(matches) == 1:
        if re.search(r"\b(before|until|through|to)\b", question, re.I):
            return {"end_date": matches[0]}
        return {"start_date": matches[0]}
    now = pd.Timestamp.now().normalize()
    if re.search(r"\byesterday\b", question, re.I):
        yesterday = (now - pd.Timedelta(days=1)).date().isoformat()
        return {"start_date": yesterday, "end_date": yesterday}
    if re.search(r"\blast week\b", question, re.I):
        start = (now - pd.Timedelta(days=now.weekday() + 7)).date()
        return {"start_date": start.isoformat(), "end_date": (start + timedelta(days=6)).isoformat()}
    if re.search(r"\blast month\b", question, re.I):
        first_this_month = now.replace(day=1)
        last_month_end = first_this_month - pd.Timedelta(days=1)
        return {"start_date": last_month_end.replace(day=1).date().isoformat(), "end_date": last_month_end.date().isoformat()}
    return {}


def _period(question: str) -> str:
    text = question.casefold()
    if re.search(r"quarter|quarterly", text):
        return "quarter"
    if re.search(r"week|weekly", text):
        return "week"
    if re.search(r"day|daily|each date", text):
        return "day"
    return "month"


def route_intent(question: str, context: ToolContext) -> ToolCall | None:
    """Conservative phrase/alias router. Unknown requests don't execute tools."""
    text = question.casefold()
    if re.search(r"\bwhich products?\b.*\b(?:grew|growth|increased|decreased)\b", text):
        return None
    columns = infer_columns(context.frame)
    categories = _find_filter_values(context.frame, columns.get("category"), question)
    products = _find_filter_values(context.frame, columns.get("product"), question)
    stores = _find_filter_values(context.frame, columns.get("store"), question)
    filters = {**_date_filters(question), "categories": categories, "products": products, "stores": stores}
    quantity = bool(re.search(r"\b(quantity|quantities|units|volume|items sold)\b", text))
    metric = "quantity" if quantity else "revenue"

    if re.search(r"\b(top|most|best(?:[- ]selling)?|leading|leads?|highest(?: performing)?|lowest|rank|ranked|profitable|winner|winners)\b", text) and re.search(r"\b(product|products|sku|skus|item|items)\b", text):
        return ToolCall("top_products", {**filters, "metric": metric, "limit": 5})
    if re.search(r"\b(category|categories)\b", text) and re.search(r"\b(compare|comparison|performance|perform(?:ed|ance|ing)?|top|best|rank|versus|vs\.?|against|by|most|biggest|outsold|winner|winners)\b", text):
        return ToolCall("category_performance", {**filters, "metric": metric, "limit": 10})
    if categories and re.search(r"\b(compare|comparison|versus|vs\.?|against)\b", text):
        return ToolCall("category_performance", {**filters, "metric": metric, "limit": 10})
    if re.search(r"\b(trend|trends|over time|change|changed|growth|grew|month over month|month by month|each month|by month|by week|by day|by quarter|fiscal quarter|monthly|weekly|daily|quarterly|last week|last month|last year)\b", text):
        return ToolCall("sales_trends", {**filters, "period": _period(text), "metric": metric})
    if re.search(r"\b(data quality|quality report|(?:is|are) .{0,20}\bclean\b|missing cells|duplicate rows?|duplicates?|forecast readiness|forecast(?:ing)?[- ]ready|ready to (?:forecast|predict)|can .*forecast|predict(?:ion)? ready)\b", text):
        return ToolCall("dataset_quality", filters)
    if re.search(r"\b(model comparison|compare models|compare model|models compare|model performance|model score|holdout comparison|compare .*\bmodels?\b|which model .*\b(best|better|holdout|mae|rmse)\b)\b", text) or (
        re.search(r"\bmodel\b", text) and re.search(r"\b(holdout|mae|rmse)\b", text)
    ):
        return ToolCall("model_comparison", {})
    if re.search(r"\b(latest forecast|last forecast|current forecast|my forecast|forecast result|my (?:last )?prediction|last prediction|most recent forecast|what did .* predict)\b", text):
        return ToolCall("latest_forecast", {})
    if re.search(r"\b(kpi|kpis|revenue|sales(?: amount| value| total)?|takings|turnover|transactions|orders|units (?:were )?sold|quantity sold|items? (?:did we )?sell|items? sold|return rate|average rating|how many stores|how many products)\b", text):
        return ToolCall("business_kpis", filters)
    if re.search(r"\b(dataset|data)\b", text) and re.search(r"\b(rows|records|columns|size|how many)\b", text):
        return ToolCall("business_kpis", filters)
    return None


def selection_from_question(
    question: str,
    context: ToolContext,
    registry: ToolRegistry,
    *,
    selector: ToolSelector | None = None,
    allow_external_selection: bool = False,
) -> ToolCall | None:
    """Use optional structured selection, then fall back to deterministic routing."""
    deterministic = route_intent(question, context)
    if deterministic is not None:
        return deterministic
    if safe_display_question(question) != question or UNSUPPORTED_BREAKDOWN.search(question) or UNSUPPORTED_REQUEST.search(question):
        return None
    if selector is not None and allow_external_selection:
        try:
            proposed = selector.select_tool(question, registry.catalog())
            if not isinstance(proposed, ToolSelection):
                proposed = parse_tool_selection(proposed)
            if proposed.tool_name in registry.tool_names:
                # Validate without running, then let registry execute the same approved schema.
                call = ToolCall(proposed.tool_name, proposed.arguments)
                spec = registry._specs[call.tool_name]
                spec.args_model.model_validate(call.arguments)
                return call
        except Exception:
            pass
    return None
