"""Error categories at the user-facing answer_question boundary."""

import json

import pandas as pd
import pytest

from backend import agent, session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.analytical_validation import ContractError
from tools.dataset_loader import profile_dataset
from tools.llm_client import LLMError
from tools.planner import PlannerResponseError


def make_chat():
    df = pd.DataFrame({"Revenue": [10, 20, 30], "Units": [1, 2, 3]})
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="errors.csv")
    return chat


def ask(chat, question="analyze this"):
    agent.add_user_message(chat, question)
    return agent.answer_question(chat, question)


def use_planner(monkeypatch, *, tool="query_dataset", arguments=None):
    monkeypatch.setattr(agent, "analytical_action", lambda _question: None)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: {
        "tool": tool, "arguments": arguments or {},
    })


def test_planner_response_error_has_planner_specific_message(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "analytical_action", lambda _question: None)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: (_ for _ in ()).throw(
        PlannerResponseError("private parse detail")
    ))
    reply = ask(chat)
    assert reply["content"] == agent.PLANNER_ERROR_MESSAGE
    assert "private parse detail" not in reply["content"]


def test_malformed_llm_planner_text_raises_sanitized_planner_error(monkeypatch):
    raw_reply = "malformed private planner response"
    monkeypatch.setattr(planner, "ask_llm", lambda *_args, **_kwargs: raw_reply)
    with pytest.raises(PlannerResponseError) as captured:
        planner.plan_next_action("Hello, can you help?", {"columns_profile": []})
    assert raw_reply not in str(captured.value)


@pytest.mark.parametrize("tool", ["unknown_tool", "", None, 7, [], {}])
def test_unknown_or_malformed_planner_tool_is_rejected_at_planner_boundary(monkeypatch, tool):
    monkeypatch.setattr(planner, "ask_llm", lambda *_args, **_kwargs: json.dumps({
        "tool": tool, "arguments": {},
    }))
    with pytest.raises(PlannerResponseError, match="unsupported tool"):
        planner.plan_next_action("Show transactions with Revenue above 100", {"columns_profile": []})


def test_unknown_planner_tool_returns_sanitized_planner_error_to_user(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "analytical_action", lambda _question: None)
    monkeypatch.setattr(planner, "ask_llm", lambda *_args, **_kwargs: '{"tool":"invented_tool","arguments":{}}')
    reply = ask(chat)
    assert reply["content"] == agent.PLANNER_ERROR_MESSAGE
    assert "invented_tool" not in reply["content"]


def test_llm_provider_error_keeps_busy_message(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "analytical_action", lambda _question: None)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: (_ for _ in ()).throw(
        LLMError("private provider detail")
    ))
    reply = ask(chat)
    assert reply["content"] == agent.BUSY_MESSAGE
    assert "private provider detail" not in reply["content"]


def test_query_validation_error_keeps_actionable_calculation_response(monkeypatch):
    chat = make_chat()
    use_planner(monkeypatch, arguments={"group_by": ["Missing"],
                                       "aggregations": [{"op": "invalid_op", "column": "Revenue"}]})
    reply = ask(chat)
    assert reply["content"].startswith("I couldn't calculate that result.")
    assert "Unknown column" in reply["content"]
    assert "interpret the analysis plan" not in reply["content"]


def test_contract_validation_error_is_classified_separately(monkeypatch):
    chat = make_chat()
    use_planner(monkeypatch)
    monkeypatch.setattr(agent, "map_runtime_plan", lambda *_args: (_ for _ in ()).throw(
        ContractError("internal contract detail")
    ))
    reply = ask(chat)
    assert reply["content"] == agent.CONTRACT_ERROR_MESSAGE
    assert "internal contract detail" not in reply["content"]


def test_analytical_value_error_is_not_mislabeled_as_planner_error(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "analytical_action", lambda _question: {
        "tool": "analyze_relationships", "arguments": {},
    })
    monkeypatch.setattr(agent, "relationship_analysis", lambda *_args: (_ for _ in ()).throw(
        ValueError("private calculation detail")
    ))
    reply = ask(chat, "What is the relationship between Revenue and Units?")
    assert reply["content"] == agent.ANALYSIS_ERROR_MESSAGE
    assert "private calculation detail" not in reply["content"]
    assert "interpret the analysis plan" not in reply["content"]


def test_unexpected_exception_is_not_mislabeled_or_exposed(monkeypatch):
    chat = make_chat()
    monkeypatch.setattr(agent, "analytical_action", lambda _question: {
        "tool": "analyze_relationships", "arguments": {},
    })
    monkeypatch.setattr(agent, "relationship_analysis", lambda *_args: (_ for _ in ()).throw(
        RuntimeError("private unexpected detail")
    ))
    reply = ask(chat, "What is the relationship between Revenue and Units?")
    assert reply["content"] == agent.UNEXPECTED_ERROR_MESSAGE
    assert "private unexpected detail" not in reply["content"]
    assert "interpret the analysis plan" not in reply["content"]
