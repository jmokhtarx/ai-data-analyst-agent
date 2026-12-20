import json
from collections import Counter, defaultdict
from statistics import mean

import pandas as pd
import pytest

from backend import agent, session
from tools import chart_tools, planner
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.fixture
def transactions():
    return pd.DataFrame([
        {"Customer": f"C{i % 12:02}", "Revenue": (i + 1) * 10,
         "Region": ["Cairo", "Giza", "Alexandria"][i % 3],
         "Date": f"2025-{1 + i // 8:02}-{1 + i % 8:02}",
         "Status": "Completed" if i % 4 else "Pending"}
        for i in range(24)
    ])


def make_chat(df):
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="test.csv")
    return chat


CASES = [
    ("What is the total revenue?", {"aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}]}),
    ("What is the average transaction amount?", {"aggregations": [{"op": "mean", "column": "Revenue", "alias": "average"}]}),
    ("Show the top 10 customers by total spending.", {
        "group_by": ["Customer"], "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}],
        "sort": {"column": "total", "direction": "desc"}, "limit": 10}),
    ("Compare revenue across regions.", {
        "group_by": ["Region"], "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}]}),
    ("Show monthly sales for January through February.", {
        "filters": [{"column": "Date", "op": "between", "value": ["2025-01-01", "2025-02-28"]}],
        "date_group": {"column": "Date", "frequency": "month"},
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}]}),
    ("What percentage of transactions are completed?", {
        "aggregations": [{"op": "percentage", "column": "Status", "value": "Completed", "alias": "percentage"}]}),
]


@pytest.mark.parametrize(("question", "spec"), CASES)
def test_analytical_questions(transactions, monkeypatch, question, spec):
    # Exercise the actual planner JSON parsing and agent dispatch with a local model response.
    def model_response(prompt, **kwargs):
        assert question in prompt
        return json.dumps({"tool": "query_dataset", "arguments": spec})

    monkeypatch.setattr(planner, "ask_llm", model_response)
    chat = make_chat(transactions)
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)
    rows = chat["last_query"]["rows"]
    records = transactions.to_dict("records")
    if question == CASES[0][0]:
        assert rows[0]["total"] == sum(r["Revenue"] for r in records)
    elif question == CASES[1][0]:
        assert rows[0]["average"] == mean(r["Revenue"] for r in records)
    elif question == CASES[2][0]:
        totals = defaultdict(int)
        for row in records:
            totals[row["Customer"]] += row["Revenue"]
        assert [(r["Customer"], r["total"]) for r in rows] == sorted(totals.items(), key=lambda x: -x[1])[:10]
    elif question == CASES[3][0]:
        totals = Counter()
        for row in records:
            totals[row["Region"]] += row["Revenue"]
        assert {r["Region"]: r["total"] for r in rows} == dict(totals)
    elif question == CASES[4][0]:
        totals = Counter()
        for row in records:
            if row["Date"] <= "2025-02-28":
                totals[row["Date"][:7]] += row["Revenue"]
        assert {r["Date"]: r["total"] for r in rows} == dict(totals)
    else:
        expected = sum(r["Status"] == "Completed" for r in records) / len(records) * 100
        assert rows[0]["percentage"] == pytest.approx(expected)
    assert reply["content"] and "couldn't calculate" not in reply["content"]
    assert reply["content"] == agent.format_query_result(chat["last_query"])


def test_agent_invalid_and_clarify(transactions, monkeypatch):
    chat = make_chat(transactions)
    responses = iter([
        {"tool": "query_dataset", "arguments": {"aggregations": [{"op": "sum", "column": "Missing"}]}},
        {"tool": "clarify", "arguments": {}},
    ])
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **kw: json.dumps(next(responses)))
    assert "Unknown column" in agent.answer_question(chat, "Total missing")["content"]
    assert "Could you specify" in agent.answer_question(chat, "What is the total?")["content"]


def test_chart_from_query(transactions, monkeypatch, tmp_path):
    monkeypatch.setattr(chart_tools, "CHARTS_DIR", tmp_path)
    responses = iter([
        {"tool": "query_dataset", "arguments": CASES[3][1]},
        {"tool": "create_chart", "arguments": {"use_last_query": True, "chart_type": "bar",
                                                "x_column": "Region", "y_column": "total"}},
    ])
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **kw: json.dumps(next(responses)))
    chat = make_chat(transactions)
    agent.answer_question(chat, "Compare revenue across regions")
    from pathlib import Path

    assert Path(agent.answer_question(chat, "Chart that result")["image"]).is_file()


def test_model_claim_is_not_used_as_calculation(transactions, monkeypatch):
    chat = make_chat(transactions)
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **kw: json.dumps({
        "tool": "query_dataset", "arguments": CASES[0][1], "answer": "The total is 999999.",
    }))
    reply = agent.answer_question(chat, "What is the total revenue?")
    assert "999999" not in reply["content"]
    assert str(sum(transactions["Revenue"])) in reply["content"].replace(",", "")
    assert chat["last_query"]["rows"][0]["total"] == sum(transactions["Revenue"])


def test_reset_clears_previous_query(transactions):
    chat = make_chat(transactions)
    chat["last_query"] = {"rows": [{"total": 123}]}
    session.reset_dataset(chat)
    assert chat["last_query"] is None
