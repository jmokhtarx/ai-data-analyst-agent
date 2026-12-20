from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.fixture
def prices():
    return pd.DataFrame({"Product": ["Cable"] * 15 + ["Laptop"] * 10,
                         "Price Each": [str(n) for n in range(10, 20)] + ["999", "-5", "0", "bad", "inf"]
                         + [str(n) for n in range(1000, 1010)]})


def ask_in_streamlit(df, question, monkeypatch):
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="sales.csv")
    monkeypatch.setattr(planner, "ask_llm", lambda *a, **kw: '{"tool":"analyze_dataset","arguments":{}}')
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    state = app.session_state["chats"]["test"]
    reply = state["messages"][-1]["content"]
    assert any(item.value == reply for item in app.markdown)
    return reply, state["last_insight"]


@pytest.mark.parametrize("question", [
    "Are there unusual product prices? Distinguish legitimate expensive products from potential data errors.",
    "Are there any unusual prices?",
    "Which products have suspicious prices?",
    "Identify potential price errors.",
    "Are expensive products genuine outliers?",
])
def test_price_anomalies_in_streamlit(prices, question, monkeypatch):
    reply, result = ask_in_streamlit(prices, question, monkeypatch)
    assert "Please specify the measure" not in reply
    analysis = result["price_analysis"]
    cable = next(g for g in analysis["groups"] if g["product"] == "Cable")
    values = pd.to_numeric(prices.loc[prices["Product"] == "Cable", "Price Each"], errors="coerce")
    values = values[values > 0].replace(float("inf"), float("nan")).dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    assert cable["n"] == len(values)
    assert cable["median"] == pytest.approx(values.median())
    assert cable["upper"] == pytest.approx(q3 + 1.5 * (q3 - q1))
    assert any(a["price"] == 999 for a in cable["anomalies"])
    assert analysis["invalid"] == 2 and analysis["nonpositive"] == 2
    assert "Laptop" in reply and "999" in reply and "not confirmed errors" in reply


def test_april_prices_in_streamlit(monkeypatch):
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "Sales_April_2019.csv")
    reply, result = ask_in_streamlit(df, "Which products have suspicious prices?", monkeypatch)
    analysis = result["price_analysis"]
    values = pd.to_numeric(df["Price Each"], errors="coerce").dropna()
    assert analysis["n"] == len(values)
    assert analysis["median"] == pytest.approx(values.median())
    assert analysis["invalid"] == 35
    assert analysis["repeated_headers"] == 35
    assert "Macbook Pro Laptop" in reply


def test_zero_iqr_deviation_is_only_a_candidate(monkeypatch):
    df = pd.DataFrame({"Product": ["Cable"] * 11, "Price Each": [5] * 10 + [500]})
    reply, result = ask_in_streamlit(df, "Identify potential price errors.", monkeypatch)
    group = result["price_analysis"]["groups"][0]
    assert group["zero_iqr"] and group["lower"] == group["upper"] == 5
    assert group["anomalies"] == [{"price": 500.0, "count": 1}]
    assert "IQR is zero" in reply and "not confirmed errors" in reply


def test_missing_product_information_is_explicit(monkeypatch):
    df = pd.DataFrame({"Price Each": [1, 2, 3]})
    reply, _ = ask_in_streamlit(df, "Are there any unusual prices?", monkeypatch)
    assert "within-product comparisons cannot be made" in reply
