"""
backend/reports.py

Builds a downloadable report for a chat. No Streamlit imports.
"""

from tools.report_generator import generate_pdf_report, generate_docx_report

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
    if fmt == "pdf":
        return generate_pdf_report(*args), PDF_MIME
    if fmt == "docx":
        return generate_docx_report(*args), DOCX_MIME
    raise ValueError(f"Unknown report format: {fmt}")
