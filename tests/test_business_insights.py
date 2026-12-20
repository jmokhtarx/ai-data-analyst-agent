from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import session
from tools.analysis_tools import analyze_dataset
from tools.analyst_insights import (
    dataset_insights,
    format_insights,
    format_relationships,
    relationship_analysis,
)
from tools.dataset_loader import profile_dataset


def insights(df, question=""):
    return dataset_insights(df, profile_dataset(df), question)


def evidence(result, method):
    return next(e for e in result["evidence"] if e["method"] == method)


@pytest.fixture
def sales():
    return pd.DataFrame({
        "Order ID": [1, 1, 2, 3, 4, 4],
        "Product": ["A", "B", "A", "A", "A", "B"],
        "Quantity Ordered": [5, 1, 4, 4, 3, 1],
        "Price Each": [10, 2, 10, 10, 10, 2],
        "Order Date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-02-01", "2025-02-02", "2025-02-03"],
        "Region": ["East", "West", "East", "West", "East", "West"],
    })


def test_business_findings_and_order_grain(sales):
    result = insights(sales)
    revenue = evidence(result, "product_revenue")
    assert revenue["estimated"] and revenue["product"] == "A"
    assert revenue["top"] == 160 and revenue["total"] == 164
    assert revenue["share"] == pytest.approx(160 / 164)
    assert evidence(result, "product_quantity")["quantity"] == 16
    assert evidence(result, "orders") == {"method": "orders", "records": 6, "orders": 4}
    monthly = evidence(result, "monthly_revenue")
    assert monthly["start"] == 92 and monthly["end"] == 72
    assert evidence(result, "regional_revenue")["top"] == 120
    text = format_insights(result)
    assert text.index("Key Findings") < text.index("What This Means") < text.index("Recommended Next Steps")
    assert "estimated line revenue" in text and "could" in text
    assert "review" in text.lower()


def test_recorded_revenue_and_invalid_numeric(sales):
    sales["Revenue"] = [50, 2, "bad", 40, 30, 2]
    result = insights(sales)
    revenue = evidence(result, "product_revenue")
    assert not revenue["estimated"] and revenue["total"] == 124
    assert "Revenue contains 1 invalid numeric values" in format_insights(result)


def test_product_price_variation_is_not_an_error():
    df = pd.DataFrame({"Product": ["Cable"] * 10 + ["Laptop"] * 10,
                       "Price Each": list(range(10, 20)) + list(range(1000, 1010)),
                       "Quantity Ordered": [1] * 20})
    result = insights(df, "What outliers are present?")
    assert evidence(result, "within_product_iqr")["flagged"] == 0
    assert evidence(result, "within_product_iqr")["n"] == 20
    assert "legitimate variation or data-entry issues" in format_insights(result)
    assert not result["next_steps"]


def test_product_mix_can_reverse_relationship():
    df = pd.DataFrame({"Product": ["A"] * 10 + ["B"] * 10,
                       "Price Each": list(range(10, 20)) + list(range(100, 110)),
                       "Quantity Ordered": list(range(20, 30)) + list(range(1, 11))})
    result = relationship_analysis(df, profile_dataset(df), "Relationship between Price Each and Quantity Ordered?")
    context = result["findings"][0]["product_context"]
    assert context["pooled"] < 0 and context["centered"] == pytest.approx(1)
    text = format_relationships(result)
    assert "After subtracting each product's mean, r=1.000" in text
    assert "do not establish causation" in text


def test_decline_and_no_unsupported_recommendation():
    df = pd.DataFrame({"Product": ["A", "B"], "Revenue": [100, 100],
                       "Order Date": ["2025-01-01", "2025-02-01"]})
    result = insights(df)
    assert evidence(result, "monthly_revenue")["change"] == 0
    assert not result["next_steps"]
    df.loc[1, "Revenue"] = 50
    result = insights(df)
    assert evidence(result, "monthly_revenue")["change"] == pytest.approx(-0.5)
    assert "coverage" in format_insights(result)


def test_tied_products_do_not_get_a_false_leader():
    df = pd.DataFrame({"Product": ["A", "B"], "Revenue": [100, 100], "Quantity": [2, 2]})
    result = insights(df)
    assert evidence(result, "product_revenue")["product"] is None
    assert evidence(result, "product_quantity")["product"] is None
    assert "same recorded revenue" in format_insights(result)
    assert not result["next_steps"]


def test_business_insights_render_in_streamlit(sales):
    chat = session.new_chat()
    chat.update(df=sales, profile=profile_dataset(sales), analysis=analyze_dataset(sales), dataset_name="sales.csv")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    app.chat_input[0].set_value("What are the key insights in this dataset?").run()
    assert not app.exception
    state = app.session_state["chats"]["test"]
    text = state["messages"][-1]["content"]
    assert "A leads estimated line revenue" in text and "4 distinct nonmissing order IDs" in text
    assert any(item.value == text for item in app.markdown)
    assert not state["messages"][-1].get("image")
