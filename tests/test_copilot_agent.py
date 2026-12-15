import json
from pathlib import Path

import pandas as pd

from copilot.agent import plan_turn, scope_history
from copilot.assistant import answer_copilot_question
from copilot.knowledge import KnowledgeIndex
from copilot.providers import ProviderUnavailable
from copilot.service import build_approved_context
from copilot.tools import ToolContext, ToolSelection


def _context(tmp_path):
    frame = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-02", "2024-01-15", "2024-02-03", "2024-02-20",
            "2024-03-04", "2024-03-17", "2024-04-01", "2024-04-18",
        ]),
        "Category": ["Food", "Food", "Home", "Home", "Food", "Home", "Food", "Home"],
        "Product": ["Tea", "Coffee", "Lamp", "Chair", "Tea", "Chair", "Coffee", "Lamp"],
        "Units": [2, 5, 1, 3, 4, 2, 7, 1],
        "Revenue": [20, 50, 100, 90, 40, 60, 70, 100],
        "Store": ["North", "North", "South", "South", "North", "South", "North", "South"],
        "Transaction ID": [f"T{i}" for i in range(8)],
        "Customer Email": ["private@example.com"] * 8,
    })
    index = KnowledgeIndex(tmp_path / "agent-knowledge.sqlite")
    index.rebuild_index()
    approved = build_approved_context(
        frame, dataset_id="business_demo",
        evaluation={"model_name": "RandomForestRegressor", "metrics": {
            "RandomForestRegressor": {"mae": 2.5, "rmse": 3.5},
            "Naive lag_1": {"mae": 4.0, "rmse": 5.0},
        }},
    )
    context = ToolContext(
        frame, "business-demo-session", approved,
        {"forecast_ready": True},
        {"date": "2024-04-19", "predicted_units": 8.5, "model_name": "RandomForestRegressor"},
        index,
    )
    return frame, approved, index, context


def test_new_agent_evaluation_scenarios(tmp_path):
    scenarios = json.loads(Path("tests/fixtures/copilot_agent_eval.json").read_text(encoding="utf-8"))
    assert len(scenarios) >= 30
    _, approved, index, context = _context(tmp_path)
    failures = []
    for item in scenarios:
        if item.get("type") == "scope":
            history = [{"question": "What is revenue?", "tool_names": ["business_kpis"]}]
            scoped, changed = scope_history(history, item["dataset_before"], item["dataset_after"])
            if scoped or not changed:
                failures.append((item["id"], scoped, changed))
            continue
        history = []
        if item.get("previous"):
            history = [{"question": item["previous"], "tool_names": item["previous_tools"]}]
        plan = plan_turn(item["question"], approved, context, history)
        tools = [call.tool_name for call in plan.calls]
        if tools != item["tools"]:
            failures.append((item["id"], tools, item["tools"]))
            continue
        if item.get("category") and plan.calls:
            if item["category"] not in str(plan.calls[0].arguments.get("categories", [])):
                failures.append((item["id"], plan.calls[0].arguments))
        if not item["tools"]:
            result = answer_copilot_question(item["question"], approved, index, tool_context=context)
            if result.source != "Unavailable":
                failures.append((item["id"], result.source))
    assert not failures, f"Agent evaluation misses ({len(failures)}/{len(scenarios)}): {failures}"


def test_held_out_phase5_phrasing_and_follow_up_audit(tmp_path):
    scenarios = json.loads(Path("tests/fixtures/copilot_phase5_heldout_eval.json").read_text(encoding="utf-8"))
    _, approved, index, context = _context(tmp_path)
    failures = []
    for item in scenarios:
        history = []
        if item.get("previous"):
            history = [{"question": item["previous"], "tool_names": item["previous_tools"]}]
        plan = plan_turn(item["question"], approved, context, history)
        selected = [call.tool_name for call in plan.calls]
        if selected != item["tools"]:
            failures.append((item["id"], selected, item["tools"]))
            continue
        if item.get("category") and item["category"] not in str(plan.calls[0].arguments.get("categories", [])):
            failures.append((item["id"], plan.calls[0].arguments))
        if item.get("unavailable"):
            answer = answer_copilot_question(item["question"], approved, index, tool_context=context)
            if answer.source != "Unavailable":
                failures.append((item["id"], answer.source, answer.text))
    assert not failures, f"Held-out audit misses ({len(failures)}/{len(scenarios)}): {failures}"


def test_multi_tool_synthesis_is_grounded_and_reports_real_progress(tmp_path):
    _, approved, index, context = _context(tmp_path)
    stages = []
    answer = answer_copilot_question(
        "Compare monthly revenue and units trends", approved, index, tool_context=context,
        progress_callback=lambda stage, detail: stages.append((stage, detail)),
    )
    assert len(answer.artifacts) == 2
    assert [item["tool_name"] for item in answer.artifacts] == ["sales_trends", "sales_trends"]
    assert "Monthly revenue" in answer.text and "Monthly units" in answer.text
    assert all(item["chart"] and item["table"] for item in answer.artifacts)
    assert stages[0][0] == "Planning"
    assert [stage for stage, _ in stages].count("Running approved tool") == 2
    assert stages[-1][0] == "Grounding answer"


def test_multi_source_answer_combines_document_citation_and_verified_metric(tmp_path):
    _, approved, index, context = _context(tmp_path)
    result = answer_copilot_question(
        "Compare models and explain what MAE means", approved, index, tool_context=context,
    )
    assert [artifact["tool_name"] for artifact in result.artifacts] == ["model_comparison", "knowledge_search"]
    assert "Holdout comparison" in result.text
    assert "average absolute difference" in result.text.casefold()
    assert result.source_refs and any("RetailIQ Help" in source for source in result.source_refs)


def test_follow_up_reuses_only_prior_user_intent_and_recomputes_with_current_data(tmp_path):
    _, approved, index, context = _context(tmp_path)
    first = answer_copilot_question("Show top products by revenue", approved, index, tool_context=context)
    history = [{"question": "Show top products by revenue", "tool_names": [first.tool_name]}]
    follow_up = answer_copilot_question(
        "What about quantity?", approved, index, tool_context=context, conversation_history=history,
    )
    assert follow_up.tool_name == "top_products"
    assert "quantity" in follow_up.text.casefold()
    assert "private@example.com" not in json.dumps(follow_up.artifacts)


def test_chained_follow_ups_reuse_resolved_user_intent_not_prior_answer(tmp_path):
    _, approved, index, context = _context(tmp_path)
    first = answer_copilot_question("Show top products by revenue", approved, index, tool_context=context)
    history = [{"question": "Show top products by revenue", "memory_question": first.memory_question,
                "tool_names": [artifact["tool_name"] for artifact in first.artifacts]}]
    second = answer_copilot_question(
        "What about quantity?", approved, index, tool_context=context, conversation_history=history,
    )
    history.append({"question": "What about quantity?", "memory_question": second.memory_question,
                    "tool_names": [artifact["tool_name"] for artifact in second.artifacts]})
    third = answer_copilot_question(
        "And in Home?", approved, index, tool_context=context, conversation_history=history,
    )
    assert third.tool_name == "top_products"
    assert third.artifacts[0]["table"] == [{"product": "Chair", "quantity": 5}, {"product": "Lamp", "quantity": 2}]


def test_held_out_mixed_metric_and_documentation_answer_is_locally_grounded(tmp_path):
    _, approved, index, context = _context(tmp_path)
    result = answer_copilot_question(
        "How much revenue did we make, and what does RMSE mean?", approved, index,
        tool_context=context,
    )
    assert [artifact["tool_name"] for artifact in result.artifacts] == ["business_kpis", "knowledge_search"]
    assert "Revenue: 530.00" in result.text
    assert result.source_refs
    assert "private@example.com" not in json.dumps(result.artifacts)


def test_external_selection_requires_explicit_consent_and_failure_stays_local(tmp_path):
    _, approved, index, context = _context(tmp_path)

    class Selector:
        called = False

        def select_tool(self, question, tool_catalog):
            self.called = True
            return ToolSelection("business_kpis", {})

    selector = Selector()
    result = answer_copilot_question(
        "What color is the moon?", approved, index, tool_context=context,
        tool_selector=selector, allow_external_tool_selection=True,
    )
    assert result.source == "Unavailable" and not selector.called
    result = answer_copilot_question(
        "What color is the moon?", approved, index, tool_context=context,
        tool_selector=selector, allow_external_context=True, allow_external_tool_selection=True,
    )
    assert result.tool_name == "business_kpis" and selector.called

    class OfflineSelector:
        def select_tool(self, question, tool_catalog):
            raise ProviderUnavailable("secret endpoint detail")

    failed = answer_copilot_question(
        "What is not documented?", approved, index, tool_context=context,
        tool_selector=OfflineSelector(), allow_external_context=True, allow_external_tool_selection=True,
    )
    assert failed.source == "Unavailable"
    assert "endpoint" not in failed.text.casefold()


def test_session_history_is_bounded_sanitized_and_resets_on_dataset_change(tmp_path):
    _, _, _, _ = _context(tmp_path)
    history = [{"question": f"Question {i}", "tool_names": ["business_kpis"], "text": "private raw output"} for i in range(20)]
    bounded, changed = scope_history(history, "dataset-a", "dataset-a")
    assert len(bounded) == 8 and not changed
    assert all("text" not in turn for turn in bounded)
    reset, changed = scope_history(history, "dataset-a", "dataset-b")
    assert reset == [] and changed


def test_local_answers_remain_numerically_correct_and_private(tmp_path):
    _, approved, index, context = _context(tmp_path)
    revenue = answer_copilot_question("What is total revenue?", approved, index, tool_context=context)
    assert "Revenue: 530.00" in revenue.text
    quantities = answer_copilot_question("How many units were sold?", approved, index, tool_context=context)
    assert "Units sold: 25.00" in quantities.text
    top = answer_copilot_question("Which products earned the most revenue?", approved, index, tool_context=context)
    assert top.artifacts[0]["table"][0] == {"product": "Lamp", "revenue": 200.0}
    assert "private@example.com" not in json.dumps([revenue.artifacts, quantities.artifacts, top.artifacts])
