"""
report_generator.py

Step 26 of the AI Data Analyst Agent project.

Generates a downloadable report (PDF or Word) summarizing a chat
session: dataset overview, column statistics, any charts created
during the conversation, and the Q&A exchanged with the user.

This is pure Python (fpdf2 for PDF, python-docx for Word) - no LLM
calls happen here. It only formats data that was already computed
elsewhere in the pipeline.
"""

import uuid
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.shared import Inches
from fpdf import FPDF

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _helvetica_text(text: str) -> str:
    """Replace characters outside the core font's Latin-1 encoding with '?'.

    Helvetica does not provide Arabic shaping or general Unicode coverage.
    """
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _format_column_stats(col_name: str, result: dict) -> list:
    """
    Turn one column's analyze_dataset() result into a list of plain
    text lines, formatted based on its type.
    """
    col_type = result.get("type")
    stats = result.get("stats")
    lines = [f"{col_name} ({col_type})"]

    if stats is None:
        lines.append("  No detailed statistics available for this column type.")
        return lines

    if col_type == "numerical":
        def number(value):
            return "N/A" if value is None else f"{value:.2f}"

        lines.append(f"  Mean: {number(stats.get('mean'))}   Median: {number(stats.get('median'))}")
        lines.append(f"  Min: {number(stats.get('min'))}   Max: {number(stats.get('max'))}   Std Dev: {number(stats.get('std'))}")
        lines.append(f"  Sum: {number(stats.get('sum'))}")
    elif col_type == "categorical":
        top_values = stats.get("top_values")
        if top_values is not None:
            top_values = ", ".join(f"{k} ({v})" for k, v in top_values.items()) or "N/A"
        lines.append(f"  Most common: {stats.get('mode', 'N/A')}")
        lines.append(f"  Top values: {top_values if top_values is not None else 'N/A'}")
    elif col_type == "datetime":
        min_date = stats.get("min_date", "N/A")
        max_date = stats.get("max_date", "N/A")
        range_days = stats.get("range_days", "N/A")
        lines.append(f"  Range: {min_date} to {max_date} ({range_days} days)")

    return lines


def _extract_qa_pairs(messages: list) -> list:
    """
    Pull out (question, answer) pairs from the conversation history,
    skipping system-style messages (dataset loaded confirmation,
    automatic insights) that have no preceding user question.
    """
    pairs = []
    pending_question = None

    for msg in messages:
        if msg["role"] == "user":
            pending_question = msg.get("content")
            if not pending_question or not pending_question.strip():
                pending_question = None
        elif msg["role"] == "assistant" and pending_question is not None:
            answer = msg.get("content")
            if answer and answer.strip():
                pairs.append((pending_question, answer))
            pending_question = None

    return pairs


def _collect_chart_paths(messages: list) -> list:
    """Pull out every chart image path generated during the conversation."""
    return list(dict.fromkeys(msg["image"] for msg in messages if msg.get("image")))


def _quality_findings(quality) -> list[str]:
    if quality is None:
        return []
    if hasattr(quality, "to_dict"):
        quality = quality.to_dict()
    elif hasattr(quality, "findings"):
        quality = {"findings": [vars(item) for item in quality.findings]}
    findings = quality.get("findings", []) if isinstance(quality, dict) else []
    lines = []
    for item in findings:
        if not isinstance(item, dict):
            continue
        explanation = str(item.get("explanation", item))
        recommendation = item.get("recommendation")
        lines.append(f"{explanation} Recommendation: {recommendation}" if recommendation else explanation)
    return lines


def _analysis_record_lines(record: dict) -> list[str]:
    lines = []
    question = record.get("question")
    if question:
        lines.append(f"Question: {question}")
    scope = record.get("result") or {}
    if isinstance(scope, dict):
        spec = scope.get("spec") if isinstance(scope.get("spec"), dict) else {}
        columns = list(scope.get("columns") or spec.get("group_by", []))
        columns.extend(metric.get("column") for metric in spec.get("aggregations", [])
                       if metric.get("column") and metric.get("column") not in columns)
        columns.extend(spec.get("select", []))
        date_group = spec.get("date_group") or {}
        if date_group.get("column"):
            columns.append(date_group["column"])
        if columns:
            lines.append("Columns: " + ", ".join(map(str, columns)))
        filters = scope.get("filters") or spec.get("filters")
        if filters:
            lines.append("Filters: " + str(filters))
        method = scope.get("aggregation") or "; ".join(
            f"{metric.get('op')}({metric.get('column') or 'rows'})"
            for metric in spec.get("aggregations", [])
        )
        if method:
            lines.append("Method: " + str(method))
        if scope.get("missing_handling"):
            lines.append("Missing-value handling: " + str(scope["missing_handling"]))
        for key in ("assumptions", "limitations"):
            if scope.get(key):
                lines.append(key.capitalize() + ": " + "; ".join(map(str, scope[key])))
    if record.get("answer"):
        lines.append("Verified answer: " + str(record["answer"]))
    table = record.get("table")
    if isinstance(table, dict):
        for row in table.get("rows", [])[:100]:
            if isinstance(row, dict):
                lines.append("Evidence: " + "; ".join(f"{key}: {value}" for key, value in row.items()))
        if table.get("truncated"):
            lines.append(f"Evidence table limited to 100 of {table.get('total_rows', 0)} rows.")
    if record.get("rows_at_execution") is not None:
        lines.append(f"Rows at execution: {record['rows_at_execution']:,}.")
    for key, label in (("rows_input", "Input rows"), ("rows_after_filters", "Rows after filters"),
                       ("rows_analyzed", "Rows analyzed"), ("rows_excluded", "Rows excluded")):
        if isinstance(scope, dict) and scope.get(key) is not None:
            lines.append(f"{label}: {scope[key]:,}.")
    if isinstance(scope, dict) and scope.get("matched_rows") is not None:
        lines.append(f"Rows matching filters: {scope['matched_rows']:,}.")
    if record.get("preparation_steps"):
        lines.append(f"Preparation steps completed before this analysis: {record['preparation_steps']}.")
    return lines


def _report_sections(dataset_name, profile, analysis, messages, analytical_results, quality, preparation_history):
    """Build shared PDF/DOCX section content from the same verified inputs."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    sections = [
        ("Executive Summary", [
            f"Dataset {dataset_name} contains {profile['rows']:,} rows and {profile['columns']:,} columns.",
            *[str(item.get("answer", "")) for item in analytical_results[-3:] if item.get("answer")],
        ]),
        ("Dataset Overview", [
            f"Rows: {profile['rows']}   Columns: {profile['columns']}   Duplicate rows: {profile['duplicate_rows']}",
            f"Generated: {now}",
        ]),
        ("Data Quality", _quality_findings(quality)),
        ("Column Details", [line for col_name, result in analysis.items()
                             for line in _format_column_stats(col_name, result)]),
        ("Preparation History", [
            f"{item.get('operation', 'operation')}: {item.get('summary', '')} "
            f"({item.get('before_rows', '?')} to {item.get('after_rows', '?')} rows)"
            for item in preparation_history
        ]),
        ("Verified Analytical Results", [line for record in analytical_results
                                           for line in _analysis_record_lines(record)]),
    ]
    ingestion = profile.get("ingestion_quality") or {}
    ingestion_lines = []
    if ingestion:
        ingestion_lines.append(
            f"Source rows: {ingestion.get('original_row_count', 'N/A')}; "
            f"valid analysis rows: {ingestion.get('valid_data_rows', profile['rows'])}; "
            f"empty rows excluded: {ingestion.get('completely_empty_rows', 0)}; "
            f"repeated headers excluded: {ingestion.get('repeated_header_rows', 0)}."
        )
        for column in ingestion.get("columns", []):
            if any(column.get(key, 0) for key in ("missing_values", "invalid_numeric_values", "invalid_date_values")):
                ingestion_lines.append(
                    f"{column.get('column')}: missing={column.get('missing_values', 0)}, "
                    f"invalid numeric={column.get('invalid_numeric_values', 0)}, "
                    f"invalid dates={column.get('invalid_date_values', 0)}."
                )
    if ingestion_lines:
        for index, (heading, lines) in enumerate(sections):
            if heading == "Data Quality":
                sections[index] = (heading, [*ingestion_lines, *lines])
                break
    qa = [line for question, answer in _extract_qa_pairs(messages)
          for line in (f"Q: {question}", f"A: {answer}")]
    sections.append(("Questions & Answers", qa))
    return [(title, lines) for title, lines in sections if lines]


def _output_path(dataset_name: str, extension: str) -> Path:
    safe_name = "".join(c if c.isalnum() else "_" for c in dataset_name).strip("_") or "dataset"
    suffix = f"_{uuid.uuid4().hex[:8]}.{extension}"
    budget = max(8, min(80, 230 - len(str(REPORTS_DIR)) - len(suffix) - len("report_")))
    safe_name = safe_name[:budget].rstrip("_") or "dataset"
    return REPORTS_DIR / f"report_{safe_name}{suffix}"


def generate_pdf_report(
    dataset_name: str,
    profile: dict,
    analysis: dict,
    messages: list,
    analytical_results: list | None = None,
    quality=None,
    preparation_history: list | None = None,
) -> str:
    """
    Build a PDF report and return the path to the saved file.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Data Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 8, _helvetica_text(f"Dataset: {dataset_name}"), new_x="LMARGIN", new_y="NEXT")
    sections = _report_sections(dataset_name, profile, analysis, messages,
                                analytical_results or [], quality, preparation_history or [])
    for heading, lines in sections:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 14)
        pdf.multi_cell(0, 9, _helvetica_text(heading), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for line in lines:
            pdf.multi_cell(0, 6, _helvetica_text(str(line)), new_x="LMARGIN", new_y="NEXT")

    chart_paths = _collect_chart_paths(messages)
    if chart_paths:
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "Charts", new_x="LMARGIN", new_y="NEXT")
        for chart_path in chart_paths:
            if Path(chart_path).exists():
                pdf.image(chart_path, w=170)
                pdf.ln(4)

    qa_pairs = _extract_qa_pairs(messages)
    if qa_pairs:
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "Questions & Answers", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for question, answer in qa_pairs:
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(0, 6, _helvetica_text(f"Q: {question}"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, _helvetica_text(f"A: {answer}"), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

    output_path = _output_path(dataset_name, "pdf")
    try:
        pdf.output(str(output_path))
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return str(output_path)


def generate_docx_report(
    dataset_name: str,
    profile: dict,
    analysis: dict,
    messages: list,
    analytical_results: list | None = None,
    quality=None,
    preparation_history: list | None = None,
) -> str:
    """
    Build a Word (.docx) report and return the path to the saved file.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    doc = Document()

    doc.add_heading("Data Analysis Report", level=1)
    doc.add_paragraph(f"Dataset: {dataset_name}")
    sections = _report_sections(dataset_name, profile, analysis, messages,
                                analytical_results or [], quality, preparation_history or [])
    for heading, lines in sections:
        doc.add_heading(heading, level=2)
        for line in lines:
            doc.add_paragraph(str(line))

    chart_paths = _collect_chart_paths(messages)
    if chart_paths:
        doc.add_heading("Charts", level=2)
        for chart_path in chart_paths:
            if Path(chart_path).exists():
                doc.add_picture(chart_path, width=Inches(6))

    output_path = _output_path(dataset_name, "docx")
    try:
        doc.save(str(output_path))
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return str(output_path)
