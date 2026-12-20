from pathlib import Path

import fitz
import pytest
from docx import Document

from backend.reports import build_report
from tools import report_generator
from tools.query_engine import format_query_result


@pytest.fixture
def report_data(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator, "REPORTS_DIR", tmp_path)
    profile = {"rows": 3, "columns": 3, "duplicate_rows": 0}
    analysis = {
        "amount": {"type": "numerical", "stats": {
            "mean": 20, "median": 20, "min": 10, "max": 30, "std": 10, "sum": 60,
        }},
        "group": {"type": "categorical", "stats": {"mode": "A", "top_values": {"A": 2, "B": 1}}},
        "date": {"type": "datetime", "stats": {
            "min_date": "2024-01-01", "max_date": "2024-01-03", "range_days": 2,
        }},
    }
    return profile, analysis


def test_pdf_report_multiple_stat_lines(report_data):
    profile, analysis = report_data
    path = Path(report_generator.generate_pdf_report("sample.csv", profile, analysis, []))
    assert path.read_bytes().startswith(b"%PDF-")
    assert path.stat().st_size > 0


def test_pdf_report_long_answers_and_missing_stats(report_data):
    profile, analysis = report_data
    analysis["amount"]["stats"]["mean"] = None
    messages = [
        {"role": "user", "content": "Summarize the data. " * 30},
        {"role": "assistant", "content": "The values vary. " * 80},
    ]
    path = Path(report_generator.generate_pdf_report("long.csv", profile, analysis, messages))
    assert path.read_bytes().startswith(b"%PDF-")
    assert path.stat().st_size > 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sales increased", "Sales increased"),
        ("مرحبا", "?????"),
        ("Sales مبيعات", "Sales ??????"),
        ("Café £ 25° → ∑ €", "Café £ 25° ? ? ?"),
    ],
)
def test_pdf_helvetica_text(report_data, text, expected):
    profile, analysis = report_data
    assert report_generator._helvetica_text(text) == expected
    analysis[text] = {"type": "categorical", "stats": {"mode": text, "top_values": {text: 1}}}
    messages = [{"role": "user", "content": text}, {"role": "assistant", "content": text}]
    path = Path(report_generator.generate_pdf_report(f"{text}.csv", profile, analysis, messages))
    assert path.read_bytes().startswith(b"%PDF-")
    assert path.stat().st_size > 0


def test_pdf_unsupported_glyphs_use_question_marks(report_data):
    profile, analysis = report_data
    assert report_generator._helvetica_text("🙂漢") == "??"
    messages = [{"role": "user", "content": "🙂漢"}, {"role": "assistant", "content": "OK"}]
    path = Path(report_generator.generate_pdf_report("unsupported.csv", profile, analysis, messages))
    assert path.read_bytes().startswith(b"%PDF-")
    assert path.stat().st_size > 0


def test_report_exports_preserve_runtime_answer_and_labels(report_data):
    profile, analysis = report_data
    source_result = {
        "matched_rows": 3,
        "spec": {"aggregations": [{"op": "sum", "column": "Line Revenue", "alias": "Revenue (USD)"}],
                 "group_by": ["Region"]},
        "rows": [{"Region": "West", "Revenue (USD)": 1250}, {"Region": "East", "Revenue (USD)": 750}],
    }
    answer = format_query_result(source_result)
    chat = {
        "dataset_name": "sales.csv",
        "profile": profile,
        "analysis": analysis,
        "messages": [
            {"role": "user", "content": "Compare estimated revenue by region."},
            {"role": "assistant", "content": answer},
        ],
    }

    pdf_path, pdf_mime = build_report(chat, "pdf")
    docx_path, docx_mime = build_report(chat, "docx")
    with fitz.open(pdf_path) as pdf:
        pdf_text = "\n".join(page.get_text() for page in pdf)
    docx_text = "\n".join(paragraph.text for paragraph in Document(docx_path).paragraphs)

    assert pdf_mime == "application/pdf"
    assert docx_mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    for evidence in ("Revenue (USD)", "West", "1,250", "East", "750"):
        assert evidence in pdf_text
        assert evidence in docx_text


def test_report_handles_missing_and_empty_evidence_without_inventing_values(report_data):
    profile, _ = report_data
    analysis = {
        "amount": {"type": "numerical", "stats": {"mean": None}},
        "segment": {"type": "categorical", "stats": {}},
        "event_date": {"type": "datetime", "stats": {}},
    }
    messages = [
        {"role": "user", "content": "  "},
        {"role": "assistant", "content": "  "},
        {"role": "user", "content": "What is missing?"},
        {"role": "assistant", "content": ""},
    ]
    pdf_path = Path(report_generator.generate_pdf_report("empty-evidence.csv", profile, analysis, messages))
    docx_path = Path(report_generator.generate_docx_report("empty-evidence.csv", profile, analysis, messages))

    assert pdf_path.stat().st_size > 0
    assert docx_path.stat().st_size > 0
    with fitz.open(pdf_path) as pdf:
        pdf_text = "\n".join(page.get_text() for page in pdf)
    docx_text = "\n".join(paragraph.text for paragraph in Document(docx_path).paragraphs)
    for text in (pdf_text, docx_text):
        assert "Mean: N/A" in text
        assert "Median: N/A" in text
        assert "Most common: N/A" in text
        assert "Range: N/A to N/A (N/A days)" in text
        assert "Questions & Answers" not in text
        assert "What is missing?" not in text
