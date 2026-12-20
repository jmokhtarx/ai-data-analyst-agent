from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import agent, session
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.mark.parametrize("legacy_planner", [False, True], ids=["current", "legacy"])
@pytest.mark.parametrize("question", [
    "What are the key insights in this dataset?",
    "What is the relationship between Price Each and Quantity Ordered?",
])
def test_text_analysis_in_streamlit(monkeypatch, legacy_planner, question):
    df = pd.DataFrame({
        "Product": ["A", "B", "A", "B", "A", "B"],
        "Price Each": [10, 20, 30, 40, 50, 60],
        "Quantity Ordered": [1, 2, 1, 4, 3, 5],
    })
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="sales.csv")
    if legacy_planner:
        # Reproduce the two reported misroutes without calling an external model.
        tool = "dataset_overview" if "insights" in question else "create_chart"
        monkeypatch.setattr(agent, "plan_next_action", lambda *args: {"tool": tool, "arguments": {}})
    monkeypatch.setattr(agent, "create_chart", lambda *args, **kwargs: pytest.fail("Text request dispatched to chart"))

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    state = app.session_state["chats"]["test"]
    reply = state["messages"][-1]
    assert not reply.get("image")
    assert any(item.value == reply["content"] for item in app.markdown)
    if "insights" in question:
        assert "estimated line revenue" in reply["content"]
        assert any(e["method"] == "product_revenue" for e in state["last_insight"]["evidence"])
    else:
        finding = state["last_insight"]["findings"][0]
        expected = df["Price Each"].corr(df["Quantity Ordered"])
        expected_rank = df["Price Each"].rank().corr(df["Quantity Ordered"].rank())
        assert finding["pearson"] == pytest.approx(expected)
        assert finding["spearman"] == pytest.approx(expected_rank)
        assert f"Pearson r={expected:.3f}" in reply["content"]
        assert f"Spearman rho={expected_rank:.3f}" in reply["content"]
