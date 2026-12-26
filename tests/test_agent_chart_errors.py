from pathlib import Path

import pandas as pd
import pytest

from backend import agent
from tools import chart_tools


@pytest.fixture
def chart_chat(tmp_path, monkeypatch):
    monkeypatch.setattr(chart_tools, "CHARTS_DIR", tmp_path)
    return {
        "df": pd.DataFrame({"Sales Amount": [10, 20], "Sales Units": [1, 2], "Region": ["A", "B"]}),
        "profile": {},
        "messages": [],
    }


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        ("Missing", ["not found", "Sales Amount"]),
        ("Sales", ["Ambiguous", "Sales Amount", "Sales Units"]),
        ("Region", ["no usable numeric", "Region"]),
    ],
)
def test_agent_chart_validation(chart_chat, monkeypatch, column, expected):
    monkeypatch.setattr(agent, "plan_next_action", lambda *_: {
        "tool": "create_chart", "arguments": {"chart_type": "histogram", "x_column": column},
    })
    reply = agent.answer_question(chart_chat, "Plot the requested column")
    assert reply["image"] is None
    assert all(part in reply["content"] for part in expected)
    assert chart_chat["messages"][-1] == reply


def test_agent_successful_chart(chart_chat, monkeypatch):
    monkeypatch.setattr(agent, "plan_next_action", lambda *_: {
        "tool": "create_chart", "arguments": {"chart_type": "bar", "x_column": "Region", "y_column": "Sales Amount"},
    })
    reply = agent.answer_question(chart_chat, "Chart sales by region")
    assert Path(reply["image"]).is_file()
    assert "Bar chart" in reply["content"]


def test_chart_storage_failure_returns_safe_user_message(chart_chat, monkeypatch):
    monkeypatch.setattr(agent, "plan_next_action", lambda *_: {
        "tool": "create_chart", "arguments": {"chart_type": "bar", "x_column": "Region",
                                                   "y_column": "Sales Amount"},
    })
    monkeypatch.setattr(agent, "create_chart", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        OSError("private storage path detail")
    ))
    reply = agent.answer_question(chart_chat, "Chart sales by region")
    assert reply["image"] is None
    assert "I couldn't create a chart" in reply["content"]
    assert "private storage path detail" not in reply["content"]
