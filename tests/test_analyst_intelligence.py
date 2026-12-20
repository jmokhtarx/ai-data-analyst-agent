import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import agent, session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.fixture
def chat():
    df = pd.DataFrame({
        "Revenue": [10, 20, 30, 40, 50, 60, 70, 80],
        "Units": [2, 4, 6, 8, 10, 12, 14, 16],
        "Region": ["East", "East", "West", "West", "East", "East", "West", "West"],
        "Channel": ["Online", "Online", "Store", "Store", "Store", "Store", "Online", "Online"],
        "Date": ["2025-01-01", "2025-01-15", "2025-02-01", "2025-02-15",
                 "2025-03-01", "2025-03-15", "2025-04-01", "2025-04-15"],
    })
    result = session.new_chat()
    result.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="sample.csv")
    return result


def ask(chat, question):
    agent.add_user_message(chat, question)
    return agent.answer_question(chat, question)["content"]


def test_overview_and_insights(chat):
    overview = ask(chat, "What does this data represent?")
    assert "8 rows" in overview and "Revenue" in overview
    text = ask(chat, "What are the key insights?")
    assert "Key Findings" in text and "recorded revenue" in text
    assert any(e["method"] == "regional_revenue" for e in chat["last_insight"]["evidence"])


@pytest.mark.parametrize(("question", "method", "expected"), [
    ("What is the relationship between Revenue and Units?", "correlation", "Pearson r=1.000"),
    ("How is Revenue related to Region?", "group_means", "mean 55"),
    ("What is the association between Region and Channel?", "contingency", "Cramér's V="),
    ("What is the relationship between Date and Revenue?", "monthly_mean", "2025-04"),
    ("What is the relationship between Date and Channel?", "monthly_category", "2025-01"),
])
def test_relationship_methods(chat, question, method, expected):
    text = ask(chat, question)
    finding = chat["last_insight"]["findings"][0]
    assert finding["method"] == method
    assert finding["n"] == 8
    assert expected in text
    assert "do not establish causation" in text
    if method == "correlation":
        assert finding["pearson"] == pytest.approx(1)
        assert finding["spearman"] == pytest.approx(1)
    elif method == "group_means":
        assert {g["name"]: g["mean"] for g in finding["groups"]} == {"East": 35, "West": 55}
    elif method == "contingency":
        assert finding["cramers_v"] == pytest.approx(0)
    elif method == "monthly_mean":
        assert [p["mean"] for p in finding["periods"]] == [15, 35, 55, 75]


def test_mixed_relationship_in_streamlit(chat):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    app.chat_input[0].set_value("What is the relationship between the columns?").run()
    assert not app.exception
    state = app.session_state["chats"]["test"]
    methods = {f["method"] for f in state["last_insight"]["findings"]}
    assert {"correlation", "group_means", "contingency", "monthly_mean", "monthly_category"} <= methods
    assert not state["messages"][-1]["image"]
    assert "Pearson" in state["messages"][-1]["content"]
    assert "Cramér" in state["messages"][-1]["content"]


def test_business_comparison(chat, monkeypatch):
    spec = {"group_by": ["Region"], "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}],
            "sort": {"column": "total", "direction": "desc"}}
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **kw: json.dumps({"tool": "query_dataset", "arguments": spec}))
    text = ask(chat, "Which region has the highest total revenue?")
    assert chat["last_query"]["rows"] == [{"Region": "West", "total": 220}, {"Region": "East", "total": 140}]
    assert "West has the highest total (220)" in text


def test_missing_and_invalid_pairs(chat):
    chat["df"]["Revenue"] = chat["df"]["Revenue"].astype(float)
    chat["df"].loc[0, "Revenue"] = np.inf
    chat["df"].loc[1, "Units"] = np.nan
    text = ask(chat, "What is the relationship between Revenue and Units?")
    finding = chat["last_insight"]["findings"][0]
    assert finding["n"] == 6 and finding["excluded"] == 2
    assert "n=6" in text and "excluded 2" in text


def test_ambiguous_and_unsupported(chat):
    assert "other column" in ask(chat, "What is the relationship between Revenue and Profit?")
    assert "cannot establish causation" in ask(chat, "Can you predict next year's revenue?")


def test_possible_drivers_are_associations(chat):
    text = ask(chat, "What is driving Revenue?")
    findings = chat["last_insight"]["findings"]
    assert any(f["method"] == "correlation" and f["pearson"] == pytest.approx(1) for f in findings)
    assert "cannot establish causes" in text
    assert "do not establish causation" in text
