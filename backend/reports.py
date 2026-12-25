"""
backend/reports.py

Builds a downloadable report for a chat. No Streamlit imports.
"""

from tools.report_generator import generate_docx_report, generate_pdf_report

PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def build_report(chat: dict, fmt: str):
    """
    Generate a report for `chat` in the given format ("pdf" or "docx").

    Returns
    -------
    tuple[str, str]
        (path to the report file, its MIME type)
    """
    args = (chat["dataset_name"], chat["profile"], chat["analysis"], chat["messages"])
    context = {
        "analytical_results": chat.get("analysis_history", []),
        "quality": chat.get("quality_assessment"),
        "preparation_history": chat.get("preparation_history", []),
    }
    if fmt == "pdf":
        return generate_pdf_report(*args, **context), PDF_MIME
    if fmt == "docx":
        return generate_docx_report(*args, **context), DOCX_MIME
    raise ValueError(f"Unknown report format: {fmt}")
