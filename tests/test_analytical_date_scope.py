"""End-to-end checks for explicit date scopes on relationship and price routes."""

import pandas as pd
import pytest

from backend import agent, session
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


def make_chat(df):
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="dated.csv")
    return chat


@pytest.fixture
def relationships():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03",
                                "2025-02-01", "2025-02-02", "2025-02-03"]),
        "Revenue": [1, 2, 3, 100, 200, 300],
        "Units": [1, 3, 2, 300, 100, 200],
    })


@pytest.fixture
def prices():
    return pd.DataFrame({
        "Order Date": pd.to_datetime(
            ["2025-01-01"] * 10 + ["2025-02-01"] + ["2025-01-01"] * 10),
        "Product": ["Cable"] * 11 + ["Laptop"] * 10,
        "Price Each": list(range(10, 20)) + [500] + list(range(1000, 1010)),
    })


def ask(chat, question, monkeypatch):
    monkeypatch.setattr(agent, "plan_next_action", lambda *a, **k: pytest.fail("Explicit route should remain deterministic"))
    agent.add_user_message(chat, question)
    return agent.answer_question(chat, question)


def test_filtered_relationship_uses_date_subset(relationships, monkeypatch):
    chat = make_chat(relationships)
    question = "What is the relationship between Revenue and Units between 2025-01-01 and 2025-01-03?"
    reply = ask(chat, question, monkeypatch)
    subset = relationships[relationships["Date"].between("2025-01-01", "2025-01-03")]
    finding = chat["last_insight"]["findings"][0]
    assert finding["n"] == len(subset) == 3
    assert finding["pearson"] == pytest.approx(subset["Revenue"].corr(subset["Units"]))
    assert finding["spearman"] == pytest.approx(subset["Revenue"].rank().corr(subset["Units"].rank()))
    assert finding["pearson"] != pytest.approx(relationships["Revenue"].corr(relationships["Units"]))
    assert "Date from 2025-01-01 through 2025-01-03" in reply["content"]


def test_unmentioned_date_column_is_selected_automatically(relationships, monkeypatch):
    chat = make_chat(relationships)
    reply = ask(
        chat,
        "What is the relationship between Revenue and Units between 2025-01-01 and 2025-01-03?",
        monkeypatch,
    )
    assert chat["last_insight"]["findings"][0]["n"] == 3
    assert "Date from 2025-01-01 through 2025-01-03" in reply["content"]


@pytest.mark.parametrize("filter_phrase", [
    "using Revenue between",
    "filter by Revenue between",
    "filtering data by Revenue between",
    "using date column Revenue between",
    "apply filter to Revenue between",
    "apply a filter to Revenue between",
])
def test_explicit_non_date_filter_column_clarifies(relationships, filter_phrase, monkeypatch):
    chat = make_chat(relationships)
    reply = ask(
        chat,
        f"What is the relationship between Revenue and Units {filter_phrase} "
        "2025-01-01 and 2025-01-03?",
        monkeypatch,
    )
    assert "couldn't identify one date column" in reply["content"].lower()
    assert chat.get("last_insight") is None


def test_date_filter_with_no_matching_rows_does_not_analyze_full_data(relationships, monkeypatch):
    chat = make_chat(relationships)
    reply = ask(
        chat,
        "What is the relationship between Revenue and Units during 2024?",
        monkeypatch,
    )
    assert "no records matched" in reply["content"].lower()
    assert chat.get("last_insight") is None


def test_filtered_price_analysis_uses_date_subset(prices, monkeypatch):
    chat = make_chat(prices)
    reply = ask(chat, "Are there unusual product prices during January 2025?", monkeypatch)
    subset = prices[prices["Order Date"].between("2025-01-01", "2025-01-31")]
    result = chat["last_insight"]["price_analysis"]
    cable = next(group for group in result["groups"] if group["product"] == "Cable")
    cable_values = pd.to_numeric(subset.loc[subset["Product"] == "Cable", "Price Each"])
    q1, q3 = cable_values.quantile([0.25, 0.75])
    assert result["n"] == len(subset) == 20
    assert cable["n"] == 10
    assert cable["median"] == pytest.approx(cable_values.median())
    assert cable["upper"] == pytest.approx(q3 + 1.5 * (q3 - q1))
    assert cable["anomalies"] == []
    assert "Date from 2025-01-01 through 2025-01-31" in reply["content"]
    assert "500" not in reply["content"]


@pytest.mark.parametrize(("question", "columns"), [
    ("What is the relationship between Revenue and Units during January?", ("Date",)),
    ("Are there unusual prices in the last month?", ("Order Date",)),
    ("What is the relationship between Revenue and Units between 2025-01-01 and 2025-01-31?",
     ("Date", "Order Date")),
])
def test_unsupported_or_ambiguous_date_scope_clarifies(relationships, prices, question, columns, monkeypatch):
    frame = relationships.copy()
    if "Order Date" in columns:
        frame["Order Date"] = prices["Order Date"].iloc[:len(frame)].to_numpy()
    chat = make_chat(frame)
    reply = ask(chat, question, monkeypatch)
    assert "couldn't" in reply["content"].lower() or "please specify" in reply["content"].lower()
    assert chat.get("last_insight") is None


def test_unfiltered_relationship_keeps_full_dataset(relationships, monkeypatch):
    chat = make_chat(relationships)
    reply = ask(chat, "What is the relationship between Revenue and Units?", monkeypatch)
    finding = chat["last_insight"]["findings"][0]
    assert finding["n"] == len(relationships)
    assert finding["pearson"] == pytest.approx(relationships["Revenue"].corr(relationships["Units"]))
    assert "For Date from" not in reply["content"]


def test_unfiltered_price_analysis_keeps_full_dataset(prices, monkeypatch):
    chat = make_chat(prices)
    reply = ask(chat, "Are there unusual product prices?", monkeypatch)
    result = chat["last_insight"]["price_analysis"]
    cable = next(group for group in result["groups"] if group["product"] == "Cable")
    assert result["n"] == prices["Price Each"].count()
    assert cable["n"] == 11
    assert any(candidate["price"] == 500 for candidate in cable["anomalies"])
    assert "For Order Date from" not in reply["content"]


def test_invalid_dates_do_not_fall_back_to_full_dataset(relationships, monkeypatch):
    frame = pd.concat([relationships] * 4, ignore_index=True)
    frame["Date"] = frame["Date"].astype(object)
    frame.loc[0, "Date"] = "not-a-date"
    chat = make_chat(frame)
    reply = ask(chat, "What is the relationship between Revenue and Units on 2025-01-02?", monkeypatch)
    assert "couldn't safely apply that date filter" in reply["content"]
    assert chat.get("last_insight") is None
