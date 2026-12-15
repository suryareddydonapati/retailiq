"""Route live data, approved documentation, and unsupported requests separately."""

from __future__ import annotations

from collections.abc import Callable

from .agent import MAX_AGENT_STEPS, plan_turn, report_stage, synthesize_results
from .knowledge import KnowledgeIndex
from .providers import LLMProvider
from .rag import answer_from_knowledge, should_use_knowledge
from .service import CopilotAnswer, _local_answer, answer_question, safe_display_question
from .tools import (
    UNSUPPORTED_REQUEST, ToolContext, ToolRegistry, ToolSelector,
    selection_from_question,
)


def answer_copilot_question(
    question: str,
    approved_context: dict[str, object],
    knowledge_index: KnowledgeIndex,
    *,
    provider: LLMProvider | None = None,
    allow_external_context: bool = False,
    tool_context: ToolContext | None = None,
    tool_selector: ToolSelector | None = None,
    allow_external_tool_selection: bool = False,
    conversation_history: list[dict[str, object]] | None = None,
    progress_callback: Callable[[str, str], None] | None = None,
) -> CopilotAnswer:
    """Run a bounded local workflow; optionally ask the provider to select one tool."""
    safe_question = safe_display_question(question)
    if safe_question != question:
        return CopilotAnswer(safe_question, "Unavailable")
    candidate = _local_answer(question.strip(), approved_context) if question.strip() else ""
    documentation_question = should_use_knowledge(question, candidate)

    if tool_context is not None:
        registry = ToolRegistry()
        report_stage(progress_callback, "Planning", "Interpreting the question and selecting approved tools")
        plan = plan_turn(question, approved_context, tool_context, conversation_history)
        if plan.unavailable:
            return CopilotAnswer(safe_display_question(question), "Unavailable")
        calls = list(plan.calls[:MAX_AGENT_STEPS])
        if not calls and not plan.wants_knowledge and not UNSUPPORTED_REQUEST.search(question):
            selected = selection_from_question(
                plan.question, tool_context, registry, selector=tool_selector,
                allow_external_selection=allow_external_context and allow_external_tool_selection,
            )
            if selected is not None:
                calls = [selected]
        if UNSUPPORTED_REQUEST.search(question):
            return CopilotAnswer("That request is outside the approved read-only Copilot capabilities.", "Unavailable")
        if not calls:
            return CopilotAnswer(
                "I couldn't match that to an approved RetailIQ tool or guidance source. Try one of the suggested questions below.",
                "Unavailable",
            )
        results = []
        for index, call in enumerate(calls, start=1):
            report_stage(progress_callback, "Running approved tool", f"Step {index} of {len(calls)}: {call.tool_name}")
            results.append(registry.execute(call, tool_context))
        report_stage(progress_callback, "Grounding answer", "Combining verified results and source references")
        return synthesize_results(plan.question, results, truncated=plan.truncated)
    elif documentation_question:
        result = answer_from_knowledge(
            question, knowledge_index, provider=provider,
            allow_external_context=allow_external_context,
        )
        source = "RetailIQ documentation" if result.status == "documentation" else "Unavailable"
        if result.provider_error:
            source = "RetailIQ documentation · verified local fallback"
        return CopilotAnswer(result.text, source, result.provider_error, result.source_refs)

    if UNSUPPORTED_REQUEST.search(question):
        return CopilotAnswer("That request is outside the approved read-only Copilot capabilities.", "Unavailable")
    return answer_question(
        question, approved_context, provider=provider,
        allow_external_context=allow_external_context,
    )
