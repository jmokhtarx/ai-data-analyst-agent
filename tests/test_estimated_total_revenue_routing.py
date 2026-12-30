"""Runtime regression coverage for total revenue on quantity/price datasets."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import agent, session
from tools.analysis_tools import analyze_dataset
from tools.analyst_insights import (
    is_estimated_total_revenue_question,
    total_revenue_analysis,
)
from tools.dataset_loader import load_dataset_with_quality, profile_dataset
from tools.planner import analytical_action


@pytest.fixture
def sales_frame():
    return pd.DataFrame({
        "Product": ["A", "A", "B", "B", "C"],
        "Quantity Ordered": ["2", "3", "1", "bad", None],
        "Price Each": ["10.00", "5.00", "20.00", "7.00", "3.00"],
        "Order Date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03",
                                      "2025-04-04", "2025-04-05"]),
    })


def make_chat(df):
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="sales.csv")
    return chat


@pytest.mark.parametrize("question", [
    "What is the total revenue?",
    "Calculate overall sales.",
    "How much revenue is represented in this data?",
])
def test_total_revenue_uses_quantity_times_price_without_llm(sales_frame, monkeypatch, question):
    monkeypatch.setattr("tools.planner.ask_llm", lambda *a, **k: pytest.fail("Must use deterministic route"))
    chat = make_chat(sales_frame)
    agent.add_user_message(chat, question)
    reply = agent.answer_question(chat, question)

    usable = pd.to_numeric(sales_frame["Quantity Ordered"], errors="coerce") * pd.to_numeric(
        sales_frame["Price Each"], errors="coerce")
    expected = usable.sum()
    assert "Could you specify" not in reply["content"]
    assert "estimated line revenue" in reply["content"].lower()
    assert "Quantity Ordered" in reply["content"] and "Price Each" in reply["content"]
    assert "3 valid rows" in reply["content"]
    assert "2 rows" in reply["content"]
    assert f"Total: {expected:,.0f}." in reply["content"]
    assert chat["last_insight"]["total_revenue"]["value"] == pytest.approx(expected)
    assert chat["last_insight"]["total_revenue"]["valid_rows"] == 3


def test_streamlit_total_revenue_path_returns_grounded_professional_answer(sales_frame, monkeypatch):
    monkeypatch.setattr("tools.planner.ask_llm", lambda *a, **k: pytest.fail("Must use deterministic route"))
    chat = make_chat(sales_frame)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    app.chat_input[0].set_value("What is the total revenue?").run()

    assert not app.exception
    reply = app.session_state["chats"]["test"]["messages"][-1]["content"]
    assert "### Total Estimated Line Revenue" in reply
    assert "Total: 55." in reply
    assert "Could you specify" not in reply
    assert any(item.value == reply for item in app.markdown)


def test_recorded_revenue_and_filtered_revenue_stay_with_query_planner():
    assert analytical_action("What is the total revenue?") is None
    assert analytical_action("What is the total revenue during April?") is None


@pytest.mark.parametrize("question", [
    "What is the total revenue for completed orders?",
    "What is the total revenue in April?",
    "What is the total revenue with status completed?",
    "What is the total revenue and average price?",
])
def test_scoped_requests_do_not_use_unfiltered_estimate(sales_frame, question):
    assert not is_estimated_total_revenue_question(question, profile_dataset(sales_frame))


def test_ambiguous_recorded_revenue_does_not_use_estimate(sales_frame):
    df = sales_frame.assign(Revenue=10, **{"Total Revenue": 20})
    profile = profile_dataset(df)
    assert not is_estimated_total_revenue_question("What is the total revenue?", profile)
    assert "Multiple revenue columns" in total_revenue_analysis(df, profile)["total_revenue_error"]


def test_local_april_csv_total_revenue(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "data" / "Sales_April_2019.csv"
    if not path.is_file():
        pytest.skip("Optional local April sales dataset is unavailable")
    raw = pd.read_csv(path, usecols=["Quantity Ordered", "Price Each"], skip_blank_lines=False)
    values = pd.to_numeric(raw["Quantity Ordered"], errors="coerce") * pd.to_numeric(raw["Price Each"], errors="coerce")
    assert values.count() == 18289
    assert values.sum() == pytest.approx(3396059.11)
    df = load_dataset_with_quality(path).data
    monkeypatch.setattr("tools.planner.ask_llm", lambda *a, **k: pytest.fail("Must use deterministic route"))
    chat = make_chat(df)
    reply = agent.answer_question(chat, "What is the total revenue?")
    result = chat["last_insight"]["total_revenue"]
    assert result["estimated"] is True
    assert result["valid_rows"] == values.count()
    assert result["value"] == pytest.approx(values.sum())
    assert "3,396,059.11" in reply["content"]
