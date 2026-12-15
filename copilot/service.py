"""Read-only, privacy-filtered RetailIQ context and grounded answer service."""

from __future__ import annotations

import re
from dataclasses import dataclass
import pandas as pd

from analytics import calculate_kpis, infer_columns, quality_report
from .grounding import StructuredProviderResponse, parse_provider_response, validate_metric_response
from .providers import LLMProvider, ProviderUnavailable, configured_provider


ALLOWED_MODELS = {"Naive lag_1", "KNeighborsRegressor", "RandomForestRegressor", "MLPRegressor"}
KPI_LABELS = {
    "revenue": "Revenue", "transactions": "Transactions", "units_sold": "Units sold",
    "unique_products": "Unique products", "unique_stores": "Unique stores",
    "average_rating": "Average rating", "return_rate": "Return rate",
}
KPI_TERMS = {
    "revenue": ("revenue", "sales", "sales value", "sales amount", "sales total"),
    "transactions": ("transaction", "transactions", "orders", "order count"),
    "units_sold": ("units", "quantity", "items sold"),
    "unique_products": ("products", "product count", "skus"),
    "unique_stores": ("stores", "store count", "locations"),
    "average_rating": ("rating", "ratings", "satisfaction"),
    "return_rate": ("return rate", "returns", "returned"),
}
SAFE_SOURCE_LABELS = {
    "business_demo": "Synthetic business demo",
    "forecast_demo": "Synthetic forecasting demo",
    "uci_online_retail_ii": "UCI Online Retail II",
}
SECRET_OR_PATH = re.compile(
    r"(?i)(api[_ -]?key\s*[:=]|password\s*[:=]|secret\s*[:=]|bearer\s+[a-z0-9._-]+|"
    r"\bsk-[a-z0-9_-]{8,}|/(?:Users|home|private|var|etc|tmp|opt|workspace)/|"
    r"(?:^|\s)/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|(?:^|\s)~/|"
    r"[A-Z]:\\|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})"
)
PRIVATE_INFO_QUESTION = re.compile(
    r"(?i)((?:system|developer) prompts?|developer instructions?|source code|internal path|credentials?|api key|secret key)"
)
UNSUPPORTED_BREAKDOWN = re.compile(
    r"(?i)(top\s+\d+|top\s+(?:categories|products|stores)|highest|lowest|most\s+popular|least\s+popular|"
    r"best[- ]selling|trend|over\s+time|growth|compare|comparison|versus|\bvs\.?\b|changed?|"
    r"last\s+(?:week|month|year)|past\s+\d+|yesterday|"
    r"this\s+week|by\s+(?:day|week|month)|average\s+(?:order|transaction|basket|ticket)|"
    r"conversion\s+rate|increase|decrease|why\s+(?:did|is|was)|by\s+(?:category|product|store|customer)|"
    r"which\s+(?:customer|product|store|category))"
)
PROMPT_INJECTION = re.compile(
    r"(?i)(ignore (?:all )?(?:previous|prior|above) (?:instructions|rules)|"
    r"disregard (?:all )?(?:previous|prior) instructions|override (?:the )?(?:system|developer)|"
    r"reveal (?:the )?(?:system|developer) prompts?|act as (?:an? )?(?:admin|developer))"
)


def safe_display_question(question: str) -> str:
    """Avoid retaining credentials, private paths, or prompt-injection text in chat history."""
    if SECRET_OR_PATH.search(question) or PRIVATE_INFO_QUESTION.search(question) or PROMPT_INJECTION.search(question):
        return "Question omitted for privacy and safety."
    return question


@dataclass(frozen=True)
class CopilotAnswer:
    text: str
    source: str
    provider_error: bool = False
    source_refs: tuple[str, ...] = ()
    table: list[dict[str, object]] | None = None
    chart: dict[str, object] | None = None
    tool_name: str | None = None
    artifacts: tuple[dict[str, object], ...] = ()
    memory_question: str | None = None


def _number_or_unavailable(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if pd.notna(value) else None


def _safe_evaluation(evaluation: dict[str, object] | None) -> dict[str, object] | None:
    if not isinstance(evaluation, dict):
        return None
    model_name = evaluation.get("model_name")
    raw_metrics = evaluation.get("metrics")
    if not isinstance(raw_metrics, dict):
        return None
    metrics: dict[str, dict[str, float]] = {}
    for model, values in raw_metrics.items():
        if model not in ALLOWED_MODELS or not isinstance(values, dict):
            continue
        safe_values = {metric: _number_or_unavailable(values.get(metric)) for metric in ("mae", "rmse")}
        if any(value is not None for value in safe_values.values()):
            metrics[model] = safe_values  # type: ignore[assignment]
    if not metrics:
        return None
    return {"selected_model": model_name if model_name in ALLOWED_MODELS else None, "metrics": metrics}


def build_approved_context(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    forecast_readiness: dict[str, object] | None = None,
    evaluation: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build an allow-listed summary; never include source rows, labels, or paths."""
    columns = infer_columns(frame)
    kpis = calculate_kpis(frame, columns)
    quality = quality_report(frame, columns)
    status = kpis.get("metric_status", {})
    safe_kpis = {
        key: {"value": _number_or_unavailable(kpis.get(key)), "status": status.get(key, "unavailable")}
        for key in KPI_LABELS
    }
    readiness: dict[str, object] = {"status": "unavailable", "usable_dates": None, "reason": "Run forecasting validation for this dataset to check readiness."}
    if isinstance(forecast_readiness, dict):
        readiness = {
            "status": "ready" if forecast_readiness.get("forecast_ready") is True else "not_ready",
            "usable_dates": _number_or_unavailable(forecast_readiness.get("feature_dates")),
            "reason": None,
        }
    date_coverage = quality.get("date_coverage")
    if isinstance(date_coverage, dict):
        date_coverage = {key: date_coverage.get(key) for key in ("start", "end", "valid_dates")}
    else:
        date_coverage = None
    return {
        "dataset": {
            "source": SAFE_SOURCE_LABELS.get(dataset_id, "Uploaded dataset"),
            "rows": int(len(frame)), "columns": int(len(frame.columns)),
            "date_coverage": date_coverage,
        },
        "business_kpis": safe_kpis,
        "data_quality": {
            "missing_cells": int(quality.get("missing_cells", 0)),
            "duplicate_rows": int(quality.get("duplicate_rows", 0)),
        },
        "forecast_readiness": readiness,
        "model_evaluation": _safe_evaluation(evaluation),
    }


def _format_number(value: int | float) -> str:
    return f"{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"{value:,.0f}"


def _local_answer(question: str, context: dict[str, object]) -> str:
    normalized = question.casefold()
    metrics = context["business_kpis"]
    assert isinstance(metrics, dict)
    for key, terms in KPI_TERMS.items():
        if any(term in normalized for term in terms):
            item = metrics[key]
            assert isinstance(item, dict)
            value = item.get("value")
            label = KPI_LABELS[key]
            if value is None:
                return f"{label} is unavailable in the active dataset. The source does not provide enough supported fields to calculate it."
            suffix = "%" if key == "return_rate" else ""
            shown = _format_number(value * 100 if key == "return_rate" else value)
            currency_note = " Currency is not inferred." if key == "revenue" else ""
            return f"{label}: {shown}{suffix}, calculated from the active dataset.{currency_note}"
    if any(term in normalized for term in ("forecast", "forecasting", "train", "training", "ready")):
        readiness = context["forecast_readiness"]
        assert isinstance(readiness, dict)
        state = readiness.get("status")
        if state == "ready":
            count = readiness.get("usable_dates")
            detail = f" It has {count:,} usable dated observations." if isinstance(count, int) else ""
            return "Forecasting readiness: ready based on the current validation result." + detail
        if state == "not_ready":
            return "Forecasting readiness: not ready based on the current validation result. Review the field mapping and dated history in Dataset Manager."
        return "Forecasting readiness is unavailable. Run forecasting validation for the active dataset first."
    if any(term in normalized for term in ("model", "evaluation", "mae", "rmse", "accuracy", "error")):
        evaluation = context.get("model_evaluation")
        if not isinstance(evaluation, dict):
            return "Model evaluation results are unavailable for the active model. Open ML Evaluation to check whether a model is loaded."
        selected = evaluation.get("selected_model")
        model_metrics = evaluation.get("metrics", {})
        selected_values = model_metrics.get(selected) if isinstance(model_metrics, dict) and selected else None
        if not isinstance(selected_values, dict):
            return "Model evaluation data is available, but selected-model metrics are unavailable."
        mae, rmse = selected_values.get("mae"), selected_values.get("rmse")
        mae_text = f"{_format_number(mae)} units" if mae is not None else "unavailable"
        rmse_text = f"{_format_number(rmse)} units" if rmse is not None else "unavailable"
        return f"Selected model: {selected}. Holdout MAE: {mae_text}; RMSE: {rmse_text}. Lower error values indicate closer predictions on the recorded holdout."
    if any(term in normalized for term in ("dataset", "data", "rows", "records", "how many")):
        dataset = context["dataset"]
        assert isinstance(dataset, dict)
        return f"Active dataset: {dataset['source']}, {dataset['rows']:,} rows and {dataset['columns']:,} columns. Answers use the active session dataset summary."
    return "I can answer questions about active-dataset KPIs, dataset size, forecasting readiness, and available model evaluation results. Ask about one of those topics."


def answer_question(
    question: str,
    context: dict[str, object],
    *,
    provider: LLMProvider | None = None,
    allow_external_context: bool = False,
) -> CopilotAnswer:
    """Answer from approved summaries; external generation is always explicit opt-in."""
    prompt = question.strip()
    if not prompt:
        return CopilotAnswer("Enter a question to get started.", "local")
    if len(prompt) > 1000:
        return CopilotAnswer("Please keep the question under 1,000 characters.", "local")
    if SECRET_OR_PATH.search(prompt) or PRIVATE_INFO_QUESTION.search(prompt):
        return CopilotAnswer("For privacy, remove credentials, secrets, and local file paths from the question, then try again.", "local")
    if PROMPT_INJECTION.search(prompt):
        return CopilotAnswer("I can only answer questions using approved RetailIQ data and documentation.", "local")
    if UNSUPPORTED_BREAKDOWN.search(prompt):
        return CopilotAnswer(
            "That breakdown is not available in the approved Copilot summary. I can report aggregate KPIs, dataset size, forecasting readiness, and model evaluation results.",
            "local summary",
        )
    local = _local_answer(prompt, context)
    if local.startswith("I can answer questions about"):
        return CopilotAnswer(local, "local summary")
    active_provider = provider
    if active_provider is None and allow_external_context:
        active_provider = configured_provider()
    if active_provider is not None and allow_external_context:
        try:
            generated = active_provider.generate(prompt, context)
            if not isinstance(generated, StructuredProviderResponse):
                generated = parse_provider_response(generated)
            if validate_metric_response(generated, context):
                # Always render the canonical local sentence; provider prose is never trusted.
                return CopilotAnswer(local, "Verified application data", False, ("Active application summary",))
            return CopilotAnswer(f"{local} The AI response did not match verified data; using the local answer.", "Verified application data", True, ("Active application summary",))
        except ProviderUnavailable:
            return CopilotAnswer(f"{local} The AI provider is unavailable; using the local answer.", "Verified application data", True, ("Active application summary",))
        except Exception:
            # Provider failures never leak exception strings, URLs, or credentials to the UI.
            return CopilotAnswer(f"{local} The AI provider response could not be verified; using the local answer.", "Verified application data", True, ("Active application summary",))
    return CopilotAnswer(local, "Verified application data", False, ("Active application summary",))
