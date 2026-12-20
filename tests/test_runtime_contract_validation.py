"""Runtime boundary checks for contract-mappable planner decisions/results."""

import pandas as pd

from backend import agent, session
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


def make_chat():
    df = pd.DataFrame({"Region": ["North", "South", "North"], "Revenue": [10, 20, 5]})
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="runtime-sales")
    return chat


def ask(chat, monkeypatch, arguments):
    monkeypatch.setattr(agent, "analytical_action", lambda _question: None)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: {
        "tool": "query_dataset", "arguments": arguments,
    })
    agent.add_user_message(chat, "Show revenue by region")
    return agent.answer_question(chat, "Show revenue by region")


def test_valid_runtime_plan_and_result_are_contract_validated(monkeypatch):
    chat = make_chat()
    reply = ask(chat, monkeypatch, {
        "group_by": ["Region"],
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "revenue"}],
    })
    assert "North" in reply["content"] and "South" in reply["content"]
    assert chat["last_query"]["rows"] == [
        {"Region": "North", "revenue": 15}, {"Region": "South", "revenue": 20},
    ]


def test_scalar_aggregation_runs_through_runtime_contract_validation(monkeypatch):
    chat = make_chat()
    reply = ask(chat, monkeypatch, {
        "filters": [{"column": "Region", "op": "eq", "value": "North"}],
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}],
    })
    assert "15" in reply["content"]
    assert chat["last_query"]["rows"] == [{"total": 15}]


def test_scalar_row_count_runs_through_runtime_contract_validation(monkeypatch):
    chat = make_chat()
    reply = ask(chat, monkeypatch, {"aggregations": [{"op": "count", "alias": "record_count"}]})
    assert "record_count: 3" in reply["content"]
    assert chat["last_query"]["rows"] == [{"record_count": 3}]


def test_multiple_metrics_run_through_runtime_contract_validation(monkeypatch):
    chat = make_chat()
    reply = ask(chat, monkeypatch, {
        "aggregations": [
            {"op": "sum", "column": "Revenue", "alias": "total"},
            {"op": "mean", "column": "Revenue", "alias": "average"},
        ],
    })
    assert "total: 35" in reply["content"] and "average:" in reply["content"]


def test_row_selection_runs_through_runtime_contract_validation(monkeypatch):
    chat = make_chat()
    reply = ask(chat, monkeypatch, {
        "select": ["Region", "Revenue"],
        "filters": [{"column": "Revenue", "op": "gte", "value": 10}],
        "sort": {"column": "Revenue", "direction": "asc"},
        "limit": 2,
    })
    assert "North" in reply["content"] and "South" in reply["content"]
    assert [row["Revenue"] for row in chat["last_query"]["rows"]] == [10, 20]


def test_invalid_runtime_plan_fails_before_query_execution(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "execute_query", lambda *_args: (_ for _ in ()).throw(
        AssertionError("invalid plan reached execution")
    ))
    reply = ask(chat, monkeypatch, {
        "group_by": ["Missing"],
        "aggregations": [{"op": "sum", "column": "Revenue"}],
    })
    assert reply["content"] == agent.CONTRACT_ERROR_MESSAGE
    assert chat.get("last_query") is None


def test_invalid_runtime_result_fails_without_returning_it(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "execute_query", lambda *_args: {
        "operation": "query_dataset", "spec": {}, "matched_rows": 1,
        "rows": [{"Region": "North", "revenue": 15, "unexpected": 1}],
    })
    reply = ask(chat, monkeypatch, {
        "group_by": ["Region"],
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "revenue"}],
    })
    assert reply["content"] == agent.CONTRACT_ERROR_MESSAGE
    assert chat.get("last_query") is None
