import json

import pandas as pd
import pytest

from backend import agent, session
from tools import planner
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset


@pytest.fixture
def chat():
    df = pd.DataFrame({"Item": ["Pen", "Book", "Pen"], "Units": [2, 4, 6], "Area": ["A", None, "A"]})
    result = session.new_chat()
    result.update(df=df, profile=profile_dataset(df), analysis=analyze_dataset(df))
    return result


@pytest.mark.parametrize("question", [
    "What does this data represent?",
    "Describe this dataset.",
    "What information does this dataset contain?",
    "Give me an overview of the data.",
    "What can I learn from this data?",
])
def test_overview_questions(chat, monkeypatch, question):
    def unexpected_model_call(*args, **kwargs):
        pytest.fail("Overview should use the available dataset context")

    monkeypatch.setattr(planner, "ask_llm", unexpected_model_call)
    reply = agent.answer_question(chat, question)
    assert "3 rows" in reply["content"]
    assert "3 columns" in reply["content"]
    assert "Item" in reply["content"] and "Pen" in reply["content"]
    assert "Units" in reply["content"] and "2.00 to 6.00" in reply["content"]
    assert "Area" in reply["content"] and "1 missing" in reply["content"]
    assert "Please specify" not in reply["content"]


def test_aggregation_still_uses_query_planner(chat, monkeypatch):
    calls = []

    def model(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps({"tool": "query_dataset", "arguments": {
            "aggregations": [{"op": "sum", "column": "Units"}],
        }})

    monkeypatch.setattr(planner, "ask_llm", model)
    reply = agent.answer_question(chat, "What is the total Units?")
    assert calls
    assert "sum(Units): 12" in reply["content"]
