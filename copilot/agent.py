"""Small local state machine for bounded, read-only Copilot turns.

LangGraph is intentionally not required: the existing environment has no
LangGraph installation, and this workflow has a fixed, auditable sequence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from analytics import infer_columns
from .service import CopilotAnswer, safe_display_question
from .tools import ToolCall, ToolContext, ToolRegistry, route_intent


MAX_AGENT_STEPS = 3
MAX_HISTORY_TURNS = 8
MAX_HISTORY_QUESTION_CHARS = 1000
MAX_CONTEXT_CHARS = 4000


@dataclass(frozen=True)
class AgentPlan:
    question: str
    calls: tuple[ToolCall, ...]
    unavailable: bool = False
    wants_knowledge: bool = False
    truncated: bool = False


def scope_history(
    history: list[dict[str, object]], previous_dataset_id: str | None, active_dataset_id: str,
) -> tuple[list[dict[str, object]], bool]:
    """Keep local conversation turns only while their active dataset is unchanged."""
    if not isinstance(history, list):
        history = []
    if previous_dataset_id != active_dataset_id:
        return [], previous_dataset_id is not None
    safe: list[dict[str, object]] = []
    for item in history[-MAX_HISTORY_TURNS:]:
        question = item.get("question") if isinstance(item, dict) else None
        memory_question = item.get("memory_question", question) if isinstance(item, dict) else None
        names = item.get("tool_names", []) if isinstance(item, dict) else []
        if not isinstance(question, str) or len(question) > MAX_HISTORY_QUESTION_CHARS:
            continue
        if not isinstance(memory_question, str) or len(memory_question) > MAX_HISTORY_QUESTION_CHARS:
            memory_question = question
        if safe_display_question(question) != question or safe_display_question(memory_question) != memory_question:
            continue
        safe_names = [name for name in names if isinstance(name, str) and name in ToolRegistry().tool_names] if isinstance(names, list) else []
        safe.append({"question": question, "memory_question": memory_question, "tool_names": safe_names})
    return safe, False


def resolve_follow_up(question: str, history: list[dict[str, object]], context: ToolContext) -> str:
    """Resolve a narrow follow-up from the last user question, never assistant prose."""
    if not history or len(question) > MAX_HISTORY_QUESTION_CHARS:
        return question
    prior = history[-1].get("memory_question", history[-1].get("question"))
    prior_tools = history[-1].get("tool_names", [])
    if not isinstance(prior, str) or not isinstance(prior_tools, list):
        return question
    text = question.strip().casefold()
    if re.fullmatch(r"(?:and )?(?:what|how) about (?:quantity|units)(?: sold)?\??", text):
        if "top_products" in prior_tools:
            return "Top products by quantity"
        if "sales_trends" in prior_tools:
            if re.search(r"\b(month|monthly|week|weekly|day|daily|quarter|quarterly)\b", prior, re.I):
                prior_base = re.sub(r"\brevenue\b", "", prior, flags=re.I)
                return f"{prior_base} quantity"
            return "Sales trend by quantity"
        if "business_kpis" in prior_tools:
            return "Units sold KPI"
    if re.fullmatch(r"(?:and )?(?:what|how) about (?:revenue|sales)(?: instead)?\??", text):
        if "top_products" in prior_tools:
            return "Top products by revenue"
        if "sales_trends" in prior_tools:
            prior_base = re.sub(r"\b(quantity|units)\b", "", prior, flags=re.I)
            return f"{prior_base} revenue"
        if "business_kpis" in prior_tools:
            return "Revenue KPI"
    if "sales_trends" in prior_tools and re.search(r"\b(?:compare .* )?(?:to )?(?:the )?(?:prior|previous|last) month\b", text):
        return f"{prior} by month"
    if re.match(r"^(?:and )?(?:what about |how about |and in |for )", text):
        # Only exact active dataset labels are eligible for a context follow-up.
        suffix = question.strip()
        if route_intent(prior, context) is not None and _mentions_active_label(suffix, context):
            return f"{prior} {suffix}"
    return question


def _mentions_active_label(text: str, context: ToolContext) -> bool:
    inferred = infer_columns(context.frame)
    values: set[str] = set()
    for column in (inferred.get("category"), inferred.get("product"), inferred.get("store")):
        if not column:
            continue
        if column in context.frame:
            values.update(str(value) for value in context.frame[column].dropna().unique() if len(str(value)) <= 120)
    return any(re.search(rf"(?<![\w]){re.escape(value)}(?![\w])", text, re.I) for value in values)


def plan_turn(
    question: str,
    approved_context: dict[str, object],
    tool_context: ToolContext,
    history: list[dict[str, object]] | None = None,
) -> AgentPlan:
    """Build a deterministic plan of no more than three allowlisted calls."""
    raw = question.strip()[:MAX_HISTORY_QUESTION_CHARS]
    resolved = resolve_follow_up(raw, history or [], tool_context)
    if safe_display_question(resolved) != resolved:
        return AgentPlan(resolved, (), unavailable=True)

    base = route_intent(resolved, tool_context)
    explicit_knowledge = _is_documentation_request(resolved)
    wants_knowledge = explicit_knowledge
    calls: list[ToolCall] = []
    text = resolved.casefold()
    trend_signal = bool(re.search(r"\b(trends?|over time|month over month|month by month|each month|by (?:day|week|month|quarter)|daily|weekly|monthly|quarterly|last (?:week|month|year))\b", text))
    asks_both_measures = bool(re.search(r"\brevenue\b", text) and re.search(r"\b(quantity|units|volume)\b", text))
    metric = "quantity" if re.search(r"\b(quantity|units|volume)\b", text) else "revenue"

    if base is not None:
        calls.append(base)
    if trend_signal and asks_both_measures:
        args = dict(base.arguments) if base and base.tool_name == "sales_trends" else {}
        period = args.get("period", "month")
        calls = [
            ToolCall("sales_trends", {**args, "period": period, "metric": "revenue"}),
            ToolCall("sales_trends", {**args, "period": period, "metric": "quantity"}),
        ]
    elif re.search(r"\b(top|leading|best(?:[- ]selling)?|highest|winner|winners)\b", text) and re.search(r"\bproducts?\b", text) and re.search(r"\bcategor(?:y|ies)\b", text):
        shared = dict(base.arguments) if base else {}
        calls = [
            ToolCall("top_products", {**shared, "metric": metric}),
            ToolCall("category_performance", {**shared, "metric": metric}),
        ]
    elif trend_signal and re.search(r"\bcategor(?:y|ies)\b", text) and base and base.tool_name == "category_performance":
        trend_args = {key: value for key, value in base.arguments.items() if key in {"categories", "products", "stores", "start_date", "end_date"}}
        calls = [base, ToolCall("sales_trends", {**trend_args, "period": "month", "metric": metric})]
    elif trend_signal and re.search(r"\b(total|overall|kpis?|summary)\b", text) and base and base.tool_name == "sales_trends":
        filters = {key: value for key, value in base.arguments.items() if key in {"start_date", "end_date", "categories", "products", "stores"}}
        calls.append(ToolCall("business_kpis", filters))

    if wants_knowledge:
        calls.append(ToolCall("knowledge_search", {"question": _knowledge_question(resolved)}))

    unique: list[ToolCall] = []
    seen: set[tuple[str, str]] = set()
    for call in calls:
        signature = (call.tool_name, repr(sorted(call.arguments.items())))
        if signature not in seen:
            seen.add(signature)
            unique.append(call)
    return AgentPlan(
        resolved, tuple(unique[:MAX_AGENT_STEPS]), wants_knowledge=wants_knowledge,
        truncated=len(unique) > MAX_AGENT_STEPS,
    )


def _is_documentation_request(question: str) -> bool:
    return bool(re.search(
        r"(?i)\b(define\b|what does .+? (?:mean|stand for)|what is (?:the )?(?:mae|rmse|mean absolute error|root mean squared error)\b|"
        r"how .+? (?:calculated|computed)|guide to .{0,40}upload\w*|where do i find|what .{0,30} means\??|"
        r"explain(?:\s|$)|how do i\b|how can i\b|how to\b|"
        r"which file formats|what formats|where can i learn|workflow steps|guided workflow|which models can|"
        r"what models can|synthetic data|privacy|login|tenant identity|customer rows)\b",
        question,
    ))


def _knowledge_question(question: str) -> str:
    match = re.search(
        r"(?i)(what does .+? (?:mean|stand for)\??|what (?:is )?(?:the )?(?:mae|rmse) mean\??|"
        r"what is (?:the )?(?:mae|rmse)\??|how .{0,30}\b(?:mae|rmse)\b.{0,30}calculated\??|define (?:mae|rmse))",
        question,
    )
    if match:
        return match.group(0)[:1000]
    if re.search(r"(?i)guide to .{0,40}upload|upload(?:ing)? (?:a )?(?:csv|excel|workbook)", question):
        return "Which file formats can I upload?"
    return question[:1000]


def synthesize_results(question: str, results: list[object], *, truncated: bool = False) -> CopilotAnswer:
    """Join verified tool outputs without adding new numerical claims."""
    if not results:
        return CopilotAnswer(
            "I couldn't match that to an approved RetailIQ tool or guidance source. Try a KPI, product ranking, sales trend, category comparison, dataset quality check, model comparison, forecast, or Help Center question.",
            "Unavailable",
        )
    artifacts: list[dict[str, object]] = []
    sections: list[str] = []
    sources: list[str] = []
    refs: list[str] = []
    for result in results:
        tool_name = getattr(result, "tool_name", "unavailable")
        answer = str(getattr(result, "answer", "That result is unavailable."))[:MAX_CONTEXT_CHARS]
        source = str(getattr(result, "source", "Unavailable"))[:160]
        sources.append(source)
        refs.extend(ref for ref in getattr(result, "source_refs", ()) if isinstance(ref, str))
        sections.append(f"{answer}")
        artifacts.append({
            "tool_name": tool_name,
            "answer": answer,
            "source": source,
            "source_refs": list(getattr(result, "source_refs", ()))[:5],
            "table": getattr(result, "table", None),
            "chart": getattr(result, "chart", None),
        })
    successful = [source for source in sources if source != "Unavailable"]
    source_label = " · ".join(dict.fromkeys(successful)) if successful else "Unavailable"
    answer = "\n\n".join(sections)[:MAX_CONTEXT_CHARS]
    if truncated:
        answer = (answer + "\n\nI limited this request to the first three approved read-only steps.")[:MAX_CONTEXT_CHARS]
    first = artifacts[0]
    return CopilotAnswer(
        answer, source_label, False, tuple(dict.fromkeys(refs))[:10],
        first.get("table"), first.get("chart"), first.get("tool_name"), tuple(artifacts), question[:MAX_HISTORY_QUESTION_CHARS],
    )


def report_stage(callback: Callable[[str, str], None] | None, stage: str, detail: str) -> None:
    if callback is not None:
        try:
            callback(stage, detail[:160])
        except Exception:
            # UI progress reporting must not disrupt local answer generation.
            return
