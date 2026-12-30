"""AR-03 deterministic checks for the currently implemented routing rules."""

import json

import pandas as pd
import pytest

from backend import agent, session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.fixture
def chat():
    frame = pd.DataFrame({
        "Product": ["A", "B", "A", "B"],
        "Revenue": [10, 20, 30, 40],
        "Units": [1, 2, 3, 4],
        "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-01", "2025-02-02"]),
        "Region": ["East", "West", "East", "West"],
        "Price Each": [5, 10, 15, 20],
    })
    value = session.new_chat()
    value.update(df=frame, profile=profile_dataset(frame), analysis=analyze_dataset(frame), dataset_name="routing.csv")
    return value


DIRECT_CASES = (
    ("What is the relationship between Revenue and Units?", "relationships", "analyze_relationships"),
    ("What is driving Revenue?", "drivers", "analyze_drivers"),
    ("What are the key insights in this dataset?", "insights", "dataset_insights"),
    ("Which products contribute most to revenue?", "product_revenue", "dataset_insights"),
    ("Are there unusual product prices?", "price_anomalies", "dataset_insights"),
    ("Can you forecast revenue?", "unsupported", "unsupported_analysis"),
)


@pytest.mark.parametrize(("question", "intent", "tool"), DIRECT_CASES)
def test_explicit_analytical_routes(question, intent, tool):
    assert planner.analytical_intent(question) == intent
    assert planner.analytical_action(question) == {"tool": tool, "arguments": {}}


@pytest.mark.parametrize(("question", "expected"), [
    ("Can you forecast the relationship between Revenue and Units?", "unsupported"),
    ("What is the relationship between unusual Price Each values and Revenue?", "relationships"),
    ("What drives these unusual product prices?", "price_anomalies"),
    ("What drives product revenue?", "drivers"),
    ("What are the key insights about products contributing most to revenue?", "product_revenue"),
    ("What should I know about this dataset?", "insights"),
])
def test_existing_routing_priority(question, expected):
    assert planner.analytical_intent(question) == expected


@pytest.mark.parametrize("question", [
    "Rank products by revenue in 2025.",
    "Rank products by revenue for each region.",
    "What is the total revenue?",
    "Create a scatter plot of Revenue versus Units.",
])
def test_general_planner_retains_scoped_calculation_and_chart_requests(question):
    assert planner.analytical_intent(question) is None
    assert planner.analytical_action(question) is None


def test_overview_is_deterministic_and_bypasses_model(chat, monkeypatch):
    question = "What does this data represent?"
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **k: pytest.fail("Overview should bypass the LLM"))
    assert planner.plan_next_action(question, chat["profile"]) == {
        "tool": "dataset_overview", "arguments": {}}
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    assert "4 rows and 6 columns" in reply["content"]
    assert "Revenue" in reply["content"]
    assert reply["image"] is None


@pytest.mark.parametrize(("question", "tool", "handler"), [
    ("What is the relationship between Revenue and Units?", "analyze_relationships", "relationship"),
    ("What is driving Revenue?", "analyze_drivers", "drivers"),
    ("What are the key insights in this dataset?", "dataset_insights", "insights"),
    ("Which products contribute most to revenue?", "dataset_insights", "insights"),
    ("Are there unusual product prices?", "dataset_insights", "insights"),
])
def test_answer_question_dispatches_to_selected_text_analysis(chat, monkeypatch, question, tool, handler):
    calls = []
    monkeypatch.setattr(agent, "plan_next_action", lambda *a, **k: pytest.fail("Explicit route should bypass planner"))

    def record(name):
        def invoke(*args, **kwargs):
            calls.append((name, args[-1]))
            return {"route": name}
        return invoke

    monkeypatch.setattr(agent, "relationship_analysis", record("relationship"))
    monkeypatch.setattr(agent, "driver_analysis", record("drivers"))
    monkeypatch.setattr(agent, "dataset_insights", record("insights"))
    monkeypatch.setattr(agent, "format_relationships", lambda result: result["route"])
    monkeypatch.setattr(agent, "format_insights", lambda result: result["route"])

    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    assert reply["content"] == handler
    assert calls == [(handler, question)]
    assert chat["last_insight"] == {"route": handler}
    assert reply["image"] is None
    assert tool == planner.analytical_action(question)["tool"]


@pytest.mark.parametrize("question", [
    "Can you forecast revenue?",
    "Did discounts cause revenue to increase?",
    "Were the sales increases caused by discounts?",
])
def test_unsupported_route_does_not_run_analysis(chat, monkeypatch, question):
    assert planner.analytical_action(question)["tool"] == "unsupported_analysis"
    monkeypatch.setattr(agent, "plan_next_action", lambda *a, **k: pytest.fail("Unsupported route is deterministic"))
    monkeypatch.setattr(agent, "dataset_insights", lambda *a: pytest.fail("Must not run insights"))
    monkeypatch.setattr(agent, "relationship_analysis", lambda *a: pytest.fail("Must not run relationships"))
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    assert "provide a validated forecast" in reply["content"]
    assert chat.get("last_insight") is None


def test_ambiguous_request_uses_planner_clarification(chat, monkeypatch):
    question = "What is the total?"
    prompts = []
    monkeypatch.setattr(planner, "ask_llm", lambda prompt, **kwargs: (
        prompts.append(prompt) or json.dumps({"tool": "clarify", "arguments": {}})))
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    assert len(prompts) == 1 and question in prompts[0]
    assert "Could you specify the column, measure, or filter" in reply["content"]
    assert chat.get("last_query") is None
    assert chat.get("last_insight") is None


def test_scoped_revenue_question_stays_with_query_planner(chat, monkeypatch):
    question = "Rank products by revenue in 2025."
    arguments = {
        "filters": [{"column": "Date", "op": "between", "value": ["2025-01-01", "2025-12-31"]}],
        "group_by": ["Product"],
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "revenue"}],
        "sort": {"column": "revenue", "direction": "desc"},
        "limit": 3,
    }
    calls = []
    monkeypatch.setattr(planner, "ask_llm", lambda prompt, **kwargs: (
        calls.append(prompt) or json.dumps({"tool": "query_dataset", "arguments": arguments})))
    monkeypatch.setattr(agent, "dataset_insights", lambda *a: pytest.fail("Scoped query must not use unfiltered insight"))
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    assert len(calls) == 1 and question in calls[0]
    assert chat["last_query"]["spec"] == arguments
    assert chat["last_query"]["rows"]
    assert "couldn't calculate" not in reply["content"]


def test_explicit_chart_stays_out_of_text_relationship_workflow(chat, monkeypatch):
    question = "Create a scatter plot of Revenue versus Units."
    chart_calls = []
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **k: json.dumps({
        "tool": "create_chart", "arguments": {
            "chart_type": "scatter", "x_column": "Revenue", "y_column": "Units"}}))
    monkeypatch.setattr(agent, "relationship_analysis", lambda *a: pytest.fail("Chart must not invoke relationship analysis"))
    monkeypatch.setattr(agent, "create_chart", lambda data, **kwargs: (
        chart_calls.append(kwargs) or {"path": "chart.png", "chart_type": "scatter",
                                       "x_column": "Revenue", "y_column": "Units"}))
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    assert len(chart_calls) == 1
    assert chart_calls[0]["chart_type"] == "scatter"
    assert reply["image"] == "chart.png"
    assert "Scatter chart" in reply["content"]
