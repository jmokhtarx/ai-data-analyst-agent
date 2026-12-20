from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend import agent, session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.mark.parametrize("legacy_action", [False, True])
def test_streamlit_overview(monkeypatch, legacy_action):
    df = pd.DataFrame({
        "Order ID": [101, 102, 103],
        "Product": ["Cable", "Monitor", "Cable"],
        "Quantity Ordered": [2, 1, 3],
        "Price Each": [12.0, 100.0, 12.0],
        "Order Date": ["04/01/19 09:00", "04/02/19 10:00", "04/03/19 11:00"],
        "Purchase Address": ["Dallas", "Austin", "Dallas"],
    })
    chat = session.new_chat()
    chat.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df), dataset_name="sales.csv")
    if legacy_action:
        # Exercise the dispatch path that produced the reported clarification.
        monkeypatch.setattr(agent, "plan_next_action", lambda *args: {"tool": "analyze_dataset", "arguments": {}})
    else:
        monkeypatch.setattr(planner, "ask_llm", lambda *args, **kwargs: pytest.fail("Unexpected model call"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["chats"] = {"test": chat}
    app.session_state["active_chat_id"] = "test"
    app.run()
    assert not app.exception
    app.chat_input[0].set_value("What does this data represent?").run()
    assert not app.exception
    response = app.session_state["chats"]["test"]["messages"][-1]["content"]
    assert "3 rows" in response
    assert "Product" in response
    assert "Please specify the measure" not in response
    assert any("3 rows" in item.value for item in app.markdown)
