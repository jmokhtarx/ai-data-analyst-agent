from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.analyst_insights import is_product_revenue_question
from tools.dataset_loader import profile_dataset


@pytest.mark.parametrize("question", [
    "Which products contribute the most to estimated revenue, and what percentage of total revenue do the top three products represent?",
    "What are the top 3 products by revenue?",
    "What percentage of revenue does each product contribute?",
    "Rank products by estimated revenue.",
    "Show the top 2 products by revenue and their contribution percentage.",
    "For the current dataset, show which Products contribute most to estimated revenue.",
])
def test_product_revenue_in_streamlit(monkeypatch, question):
    df = pd.DataFrame({"Product": ["A", "B", "A", "C", "D", None, "B"],
                       "Quantity Ordered": ["4", "3", "2", "1", "1", "2", "bad"],
                       "Price Each": [10, 10, 10, 15, 5, 20, 10]})
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="sales.csv")
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **kw: '{"tool":"clarify","arguments":{}}')
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    state = app.session_state["chats"]["test"]
    reply = state["messages"][-1]["content"]
    assert "Could you specify" not in reply
    assert any(item.value == reply for item in app.markdown)
    result = state["last_insight"]["product_revenue"]
    revenue = pd.to_numeric(df["Quantity Ordered"], errors="coerce") * df["Price Each"]
    grouped = revenue.groupby(df["Product"]).sum().sort_values(ascending=False)
    assert result["categorized_total"] == pytest.approx(grouped.sum())
    assert result["all_valid_total"] == pytest.approx(revenue.sum())
    assert result["top_share"] == pytest.approx(grouped.iloc[:3].sum() / grouped.sum())
    expected_count = 2 if "top 2" in question else len(grouped) if "each" in question or "Rank" in question else 3
    assert len(result["products"]) == expected_count
    if "top 2" in question:
        assert f"{grouped.iloc[:2].sum() / grouped.sum():.1%}" in reply
    for row, (name, value) in zip(result["products"], grouped.items(), strict=False):
        assert row["product"] == name
        assert row["revenue"] == pytest.approx(value)
        assert row["share"] == pytest.approx(value / grouped.sum())
        assert name in reply
        assert f"{value / grouped.sum():.1%}" in reply
    assert "categorized" in reply and "estimated line revenue" in reply.lower()


@pytest.mark.parametrize("question", [
    "Which are the top 3 products by revenue in 2025?",
    "Rank products by revenue for each region.",
    "What is the total revenue?",
])
def test_scoped_or_nonranking_questions_remain_with_query_planner(question):
    assert not is_product_revenue_question(question)
    assert planner.analytical_action(question) is None


def test_key_insights_still_uses_existing_action():
    assert planner.analytical_action("What are the key insights in this dataset?")["tool"] == "dataset_insights"
