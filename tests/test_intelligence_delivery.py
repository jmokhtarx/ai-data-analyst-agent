from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from docx import Document

from backend import agent, session
from backend.preparation import apply_preparation_to_chat
from backend.reports import build_report
from tools import chart_tools, report_generator


def test_analysis_history_serialization_bounds_arrays_and_normalizes_nonfinite_values():
    safe = agent._json_safe({"values": np.arange(125), "invalid": np.inf})
    assert len(safe["values"]) == 100
    assert safe["values"][-1] == 99
    assert safe["invalid"] is None


def test_upload_to_preparation_query_chart_and_report_are_grounded(monkeypatch, tmp_path):
    csv_bytes = (
        b"Region,Amount,Date\n"
        b"East,10,2025-01-01\nEast,20,2025-01-02\nEast,,2025-01-03\n"
        b"West,5,2025-01-01\nWest,15,2025-01-02\nWest,25,2025-01-03\n"
    )
    chat = session.new_chat()
    agent.load_dataset_into_chat(chat, "sample.csv", csv_bytes)
    assert chat["profile"]["rows"] == 6
    assert chat["quality_assessment"] is not None

    preparation = apply_preparation_to_chat(chat, "drop_missing_rows", columns="Amount")
    assert preparation.after_rows == 5

    plan = {
        "group_by": ["Region"],
        "aggregations": [{"op": "sum", "column": "Amount", "alias": "Total Amount"}],
    }
    decisions = iter([
        {"tool": "query_dataset", "arguments": plan},
        {"tool": "create_chart", "arguments": {
            "use_last_query": True, "chart_type": "bar", "x_column": "Region", "y_column": "Total Amount",
        }},
    ])
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: next(decisions))
    monkeypatch.setattr(chart_tools, "CHARTS_DIR", tmp_path / "charts")
    monkeypatch.setattr(report_generator, "REPORTS_DIR", tmp_path / "reports")

    question = "Compare total amount by region."
    agent.add_user_message(chat, question)
    answer = agent.answer_question(chat, question)
    expected = chat["df"].groupby("Region", dropna=True)["Amount"].sum().to_dict()
    assert {row["Region"]: row["Total Amount"] for row in answer["table"]["rows"]} == expected
    assert answer["table"]["total_rows"] == 2
    assert chat["analysis_history"][-1]["question"] == question
    assert "East" in answer["content"] and "West" in answer["content"]

    agent.add_user_message(chat, "Chart that result.")
    chart = agent.answer_question(chat, "Chart that result.")
    assert chart["image"] and Path(chart["image"]).is_file()

    pdf_path, _ = build_report(chat, "pdf")
    docx_path, _ = build_report(chat, "docx")
    with fitz.open(pdf_path) as pdf:
        pdf_text = "\n".join(page.get_text() for page in pdf)
    docx_text = "\n".join(paragraph.text for paragraph in Document(docx_path).paragraphs)
    for text in ("Verified Analytical Results", "Total Amount", "Preparation History", "East", "West"):
        assert text in pdf_text
        assert text in docx_text
    assert len(Document(docx_path).inline_shapes) == 1


def test_followup_planning_receives_bounded_previous_analysis_context(monkeypatch):
    df = pd.DataFrame({"Region": ["East", "West"], "Amount": [12, 8]})
    chat = session.new_chat()
    chat.update(df=df, profile={"rows": 2, "columns": 2, "duplicate_rows": 0,
                                "columns_profile": []}, analysis={}, dataset_name="sample.csv")
    chat["last_analysis_context"] = {
        "question": "Compare amount by region", "tool": "query_dataset",
        "answer": "East: 12; West: 8", "columns": ["Region", "Amount"],
        "table_preview": [{"Region": "East", "Total": 12}], "preparation_steps": 0,
    }
    observed = {}

    def planner(question, profile, history):
        observed.update(profile=profile, history=history)
        return {"tool": "chat", "arguments": {}}

    monkeypatch.setattr(agent, "plan_next_action", planner)
    agent.answer_question(chat, "Which region led the previous comparison?")
    assert observed["profile"]["previous_analysis"]["question"] == "Compare amount by region"
    assert observed["profile"]["previous_analysis"]["table_preview"][0]["Total"] == 12
