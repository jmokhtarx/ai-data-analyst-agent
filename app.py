"""
app.py

Streamlit front end for the AI Data Analyst Agent.

This file only handles presentation: theme, sidebar, chat rendering and
UI state (which chat is active, which one is being renamed). All the
data and agent logic lives in backend/ (session, agent, reports), which
has no Streamlit dependency.

Base colours, font and corner radius come from .streamlit/config.toml;
the CSS below only adds what the theme config can't express.
"""

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from backend import session
from backend.agent import (
    add_overview,
    add_user_message,
    answer_question,
    load_dataset_into_chat,
)
from backend.preparation import (
    apply_preparation_to_chat,
    restore_canonical_dataset,
    undo_preparation,
)
from backend.reports import build_report
from tools.data_preparation import PreparationError
from tools.dataset_loader import DatasetLoadError

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Palette (kept in sync with .streamlit/config.toml) ---
BG = "#0b0f14"
SURFACE = "#131922"
SURFACE_RAISED = "#18202b"
BORDER = "#232b36"
TEXT = "#e6e9ef"
MUTED = "#8a94a6"
ACCENT = "#14b8a6"
ACCENT_SOFT = "rgba(20, 184, 166, 0.12)"

EXAMPLE_QUESTIONS = [
    "What does this data represent?",
    "Are there any missing values?",
    "What are the key statistics?",
    "Show me a chart of the main trend",
]

st.markdown(f"""
<style>
    /* Hide Streamlit chrome that doesn't belong in a product UI */
    [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {{
        display: none !important;
    }}
    [data-testid="stMainBlockContainer"] {{
        max-width: 880px;
        padding-top: 2.5rem;
        padding-bottom: 6rem;
    }}

    /* --- Sidebar --- */
    .brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin: -0.5rem 0 1rem 0;
    }}
    .brand-mark {{
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background: linear-gradient(135deg, {ACCENT}, #0e7490);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
        color: #fff;
        letter-spacing: 0.02em;
    }}
    .brand-name {{
        font-weight: 600;
        font-size: 1rem;
        color: {TEXT};
        line-height: 1.2;
    }}
    .brand-tagline {{
        font-size: 0.75rem;
        color: {MUTED};
    }}
    .section-label {{
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {MUTED};
        margin: 0.75rem 0 0.4rem 0;
    }}

    /* Chat list: left-aligned, single-line titles */
    .st-key-chat_list button {{
        min-height: 2.1rem;
    }}
    .st-key-chat_list [data-testid="stColumn"]:first-child button {{
        justify-content: flex-start;
    }}
    .st-key-chat_list [data-testid="stColumn"]:first-child button p {{
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }}

    /* Dataset card */
    .dataset-card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    }}
    .dataset-name {{
        font-weight: 600;
        font-size: 0.9rem;
        color: {TEXT};
        margin-bottom: 12px;
        word-break: break-all;
    }}
    .stat-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin-bottom: 12px;
    }}
    .stat {{
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 8px;
    }}
    .stat-value {{
        font-weight: 600;
        font-size: 0.95rem;
        color: {TEXT};
        font-variant-numeric: tabular-nums;
    }}
    .stat-label {{
        font-size: 0.68rem;
        color: {MUTED};
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .chips {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
    }}
    .chip {{
        font-size: 0.72rem;
        color: {MUTED};
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER};
        border-radius: 999px;
        padding: 2px 9px;
    }}

    /* --- Main area --- */
    .page-header {{
        margin-bottom: 1rem;
    }}
    .eyebrow {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {ACCENT};
        margin-bottom: 4px;
    }}
    .page-title {{
        font-size: 1.6rem;
        font-weight: 600;
        color: {TEXT};
        margin: 0;
        line-height: 1.25;
        word-break: break-word;
    }}
    .page-meta {{
        font-size: 0.88rem;
        color: {MUTED};
        margin-top: 4px;
    }}

    /* Empty state */
    .hero {{
        text-align: center;
        padding: 4rem 0 2rem 0;
    }}
    .hero-mark {{
        width: 52px;
        height: 52px;
        margin: 0 auto 1.25rem auto;
        border-radius: 14px;
        background: linear-gradient(135deg, {ACCENT}, #0e7490);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        color: #fff;
    }}
    .hero h1 {{
        font-size: 2.1rem;
        font-weight: 600;
        margin: 0 0 0.5rem 0;
        padding: 0;
    }}
    .hero p {{
        color: {MUTED};
        font-size: 1rem;
        max-width: 480px;
        margin: 0 auto;
    }}
    .steps {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 12px;
        margin-top: 1.5rem;
    }}
    .step {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 16px;
    }}
    .step-num {{
        width: 24px;
        height: 24px;
        border-radius: 999px;
        background: {ACCENT_SOFT};
        color: {ACCENT};
        font-size: 0.78rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 10px;
    }}
    .step-title {{
        font-weight: 600;
        font-size: 0.92rem;
        color: {TEXT};
        margin-bottom: 4px;
    }}
    .step-text {{
        font-size: 0.83rem;
        color: {MUTED};
        line-height: 1.45;
    }}

    /* Chat messages */
    [data-testid="stChatMessage"] {{
        background: transparent;
        padding: 0.9rem 0.25rem;
        gap: 0.9rem;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }}
    [data-testid="stChatMessageAvatarAssistant"] {{
        background: {ACCENT_SOFT};
        color: {ACCENT};
    }}
    [data-testid="stChatMessageAvatarUser"] {{
        background: {SURFACE_RAISED};
        color: {MUTED};
    }}
    [data-testid="stChatMessageContent"] p {{
        line-height: 1.6;
    }}
    [data-testid="stChatMessage"] img {{
        border-radius: 10px;
        border: 1px solid {BORDER};
    }}
    .suggestions-label {{
        font-size: 0.8rem;
        color: {MUTED};
        margin: 1rem 0 0.5rem 0;
    }}
</style>
""", unsafe_allow_html=True)


def section_label(text: str):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def render_message(message: dict):
    with st.chat_message(message["role"]):
        # "$" would otherwise start a LaTeX block (prices are common in data)
        st.markdown(message["content"].replace("$", "\\$"))
        if message.get("image"):
            st.image(message["image"])
        if message.get("table"):
            render_result_table(message["table"])


def render_result_table(table: dict):
    """Render bounded, already-calculated result rows in the existing chat UI."""
    rows = table.get("rows") or []
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if table.get("truncated"):
        st.caption(f"Showing 100 of {table.get('total_rows', len(rows)):,} result rows.")


def render_dataset_card(name: str, profile: dict):
    chips = "".join(
        f'<span class="chip">{html.escape(str(c["name"]))}</span>' for c in profile["columns_profile"]
    )
    st.markdown(f"""
<div class="dataset-card">
<div class="dataset-name">{html.escape(name)}</div>
<div class="stat-grid">
<div class="stat"><div class="stat-value">{profile['rows']:,}</div><div class="stat-label">Rows</div></div>
<div class="stat"><div class="stat-value">{profile['columns']:,}</div><div class="stat-label">Columns</div></div>
<div class="stat"><div class="stat-value">{profile['duplicate_rows']:,}</div><div class="stat-label">Duplicates</div></div>
</div>
<div class="chips">{chips}</div>
</div>
""", unsafe_allow_html=True)


def render_welcome():
    st.markdown("""
<div class="hero">
<div class="hero-mark">AI</div>
<h1>What's in your data?</h1>
<p>Upload a CSV or Excel file and ask questions in plain English. Every number is computed with pandas, never guessed.</p>
</div>
<div class="steps">
<div class="step"><div class="step-num">1</div><div class="step-title">Upload a dataset</div><div class="step-text">Add a CSV or Excel file from the sidebar to get an instant profile and key insights.</div></div>
<div class="step"><div class="step-num">2</div><div class="step-title">Ask questions</div><div class="step-text">Request statistics, comparisons or charts. Follow-up questions keep their context.</div></div>
<div class="step"><div class="step-num">3</div><div class="step-title">Export a report</div><div class="step-text">Download the full session, including charts and answers, as a PDF or Word document.</div></div>
</div>
""", unsafe_allow_html=True)


# --- Multi-chat session state setup ---
if "chats" not in st.session_state:
    st.session_state.chats = {}
    st.session_state.active_chat_id = None

if "renaming_chat_id" not in st.session_state:
    st.session_state.renaming_chat_id = None


def create_new_chat():
    st.session_state.active_chat_id = session.create_chat(st.session_state.chats)
    st.session_state.renaming_chat_id = None


def switch_chat(chat_id):
    st.session_state.active_chat_id = chat_id
    st.session_state.renaming_chat_id = None


def delete_chat(chat_id):
    st.session_state.active_chat_id = session.delete_chat(
        st.session_state.chats, chat_id, st.session_state.active_chat_id
    )
    st.session_state.renaming_chat_id = None


def start_rename(chat_id):
    st.session_state.renaming_chat_id = chat_id


def save_rename(chat_id, new_title):
    session.rename_chat(st.session_state.chats[chat_id], new_title)
    st.session_state.renaming_chat_id = None


def clear_active_chat():
    session.clear_messages(st.session_state.chats[st.session_state.active_chat_id])


def reset_active_dataset():
    session.reset_dataset(st.session_state.chats[st.session_state.active_chat_id])


def render_data_preparation(chat: dict, chat_id: str):
    """Expose deterministic quality review and explicit preparation controls."""
    key = f"prepare_{chat_id}"
    with st.expander("Data quality & preparation", expanded=False):
        assessment = chat.get("quality_assessment")
        if assessment and assessment.findings:
            for finding in assessment.findings[:12]:
                message = f"{finding.rule_id} — {finding.explanation} ({finding.scope})"
                if finding.severity == "error":
                    st.error(message)
                elif finding.severity == "warning":
                    st.warning(message)
                else:
                    st.caption(message)
        elif assessment is not None:
            st.success("No quality findings were detected by the configured checks.")

        notice = chat.pop("preparation_notice", None)
        if notice:
            st.success(notice)

        columns = [item["name"] for item in chat["profile"]["columns_profile"]]
        choices = {
            "Drop rows with missing values": "drop_missing_rows",
            "Drop columns by missingness": "drop_missing_columns",
            "Impute missing values": "impute",
            "Remove duplicate rows": "drop_duplicates",
            "Convert a column type": "convert_type",
            "Detect outliers": "detect_outliers",
            "Treat outliers (explicit confirmation required)": "treat_outliers",
            "Normalize string values": "normalize_strings",
            "Select columns": "select_columns",
            "Rename a column": "rename_columns",
            "Create a derived numeric column": "derive_column",
            "Filter rows": "filter_rows",
            "Sort rows": "sort_rows",
        }
        label = st.selectbox("Operation", list(choices), key=f"{key}_operation")
        operation = choices[label]
        params = {}
        selected_columns = []
        if operation in {"drop_missing_rows", "impute", "normalize_strings", "select_columns",
                         "detect_outliers", "treat_outliers"}:
            selected_columns = st.multiselect("Columns", columns, key=f"{key}_columns")
        elif operation == "drop_duplicates":
            selected_columns = st.multiselect(
                "Duplicate key columns (leave empty for full rows)", columns,
                key=f"{key}_duplicate_columns",
            )
        elif operation in {"convert_type", "rename_columns", "sort_rows"}:
            selected_column = st.selectbox("Column", columns, key=f"{key}_column")
        if operation == "drop_missing_rows":
            params["columns"] = selected_columns
        elif operation == "drop_missing_columns":
            params["threshold"] = st.slider(
                "Drop columns at or above this missing fraction", 0.01, 1.0, 0.5,
                key=f"{key}_threshold",
            )
        elif operation == "impute":
            params["columns"] = selected_columns
            params["method"] = st.selectbox(
                "Imputation method", ["mean", "median", "mode", "value", "ffill", "bfill"],
                key=f"{key}_impute_method",
            )
            if params["method"] == "value":
                params["value"] = st.text_input("Explicit fill value", key=f"{key}_fill_value")
        elif operation == "drop_duplicates":
            params["columns"] = selected_columns
        elif operation == "convert_type":
            params.update(column=selected_column, target=st.selectbox(
                "Target type", ["numeric", "date", "category", "string"], key=f"{key}_target_type",
            ))
        elif operation in {"detect_outliers", "treat_outliers"}:
            params["columns"] = selected_columns
            params["method"] = st.selectbox("Method", ["iqr", "zscore"], key=f"{key}_outlier_method")
            if operation == "treat_outliers":
                params["treatment"] = st.selectbox("Treatment", ["filter", "cap"], key=f"{key}_treatment")
                params["confirmed"] = st.checkbox(
                    "I reviewed the evidence and confirm this treatment", key=f"{key}_confirm_treatment",
                )
        elif operation == "normalize_strings":
            params.update(columns=selected_columns, mode=st.selectbox(
                "Normalization", ["strip", "casefold", "strip_casefold"], key=f"{key}_normalization",
            ))
        elif operation == "select_columns":
            params["columns"] = selected_columns
        elif operation == "rename_columns":
            params["mapping"] = {selected_column: st.text_input(
                "New column name", value=str(selected_column), key=f"{key}_new_column_name",
            )}
        elif operation == "derive_column":
            left = st.selectbox("Left numeric column", columns, key=f"{key}_left")
            operand_kind = st.selectbox("Right operand", ["Column", "Number"], key=f"{key}_operand_kind")
            right = (st.selectbox("Right numeric column", columns, key=f"{key}_right_column")
                     if operand_kind == "Column" else st.number_input("Right number", value=1.0, key=f"{key}_right_number"))
            params.update(
                name=st.text_input("New column name", key=f"{key}_derived_name"),
                left=left,
                operator=st.selectbox("Operation", ["add", "subtract", "multiply", "divide"], key=f"{key}_operator"),
                right=right,
            )
        elif operation == "filter_rows":
            filter_column = st.selectbox("Filter column", columns, key=f"{key}_filter_column")
            filter_operator = st.selectbox(
                "Filter operator", ["eq", "ne", "gt", "gte", "lt", "lte", "between", "is_missing", "not_missing"],
                key=f"{key}_filter_operator",
            )
            if filter_operator == "between":
                start = st.text_input("Range start", key=f"{key}_filter_start")
                end = st.text_input("Range end", key=f"{key}_filter_end")
                condition = {"column": filter_column, "op": filter_operator, "value": [start, end]}
            elif filter_operator in {"is_missing", "not_missing"}:
                condition = {"column": filter_column, "op": filter_operator}
            else:
                value = st.text_input("Filter value", key=f"{key}_filter_value")
                condition = {"column": filter_column, "op": filter_operator, "value": value}
            params["filters"] = [condition]
        elif operation == "sort_rows":
            params.update(column=selected_column, ascending=st.checkbox("Ascending", value=True, key=f"{key}_ascending"))

        if st.button("Apply operation", key=f"{key}_apply", type="primary"):
            try:
                record = apply_preparation_to_chat(chat, operation, **params)
            except PreparationError as exc:
                st.error(str(exc))
            else:
                chat["preparation_notice"] = record.summary
                st.rerun()

        undo_col, restore_col = st.columns(2)
        with undo_col:
            if st.button("Undo last", key=f"{key}_undo", disabled=not chat.get("preparation_undo_states")):
                try:
                    record = undo_preparation(chat)
                except PreparationError as exc:
                    st.error(str(exc))
                else:
                    chat["preparation_notice"] = record["summary"]
                    st.rerun()
        with restore_col:
            if st.button("Restore canonical", key=f"{key}_restore", disabled=chat.get("df") is chat.get("canonical_df")):
                try:
                    record = restore_canonical_dataset(chat)
                except PreparationError as exc:
                    st.error(str(exc))
                else:
                    chat["preparation_notice"] = record["summary"]
                    st.rerun()
        if chat.get("preparation_history"):
            st.caption(f"Preparation history: {len(chat['preparation_history'])} recorded operation(s).")
            for record in chat["preparation_history"][-5:]:
                st.caption(
                    f"{record['operation']}: {record['before_rows']}→{record['after_rows']} rows; "
                    f"{record['before_columns']}→{record['after_columns']} columns; "
                    f"{record['affected_cells']} affected cells"
                )


def ask_example(question):
    st.session_state.pending_question = question


# Ensure there's always at least one chat
if not st.session_state.chats:
    create_new_chat()

active_id = st.session_state.active_chat_id
active_chat = st.session_state.chats[active_id]


# --- Sidebar ---
with st.sidebar:
    st.markdown("""
<div class="brand">
<div class="brand-mark">AI</div>
<div><div class="brand-name">Data Analyst</div><div class="brand-tagline">Chat with your data</div></div>
</div>
""", unsafe_allow_html=True)
    st.button("New chat", icon=":material/add:", type="primary", on_click=create_new_chat, width="stretch")

    section_label("Chats")
    with st.container(key="chat_list"):
        for chat_id in reversed(list(st.session_state.chats.keys())):
            chat = st.session_state.chats[chat_id]

            if st.session_state.renaming_chat_id == chat_id:
                col_a, col_b = st.columns([5, 1], gap="small", vertical_alignment="center")
                with col_a:
                    new_title = st.text_input(
                        "rename",
                        value=chat["title"],
                        key=f"rename_input_{chat_id}",
                        label_visibility="collapsed",
                    )
                with col_b:
                    if st.button("", icon=":material/check:", key=f"confirm_rename_{chat_id}",
                                 type="tertiary", help="Save name"):
                        save_rename(chat_id, new_title)
                        st.rerun()
            else:
                col_a, col_b, col_c = st.columns([6, 1, 1], gap="small", vertical_alignment="center")
                with col_a:
                    label = chat["title"] if chat["title"] else "New chat"
                    is_active = chat_id == active_id
                    if st.button(label, key=f"select_{chat_id}", width="stretch",
                                 icon=":material/chat_bubble:",
                                 type="secondary" if is_active else "tertiary"):
                        switch_chat(chat_id)
                        st.rerun()
                with col_b:
                    if st.button("", icon=":material/edit:", key=f"rename_btn_{chat_id}",
                                 type="tertiary", help="Rename"):
                        start_rename(chat_id)
                        st.rerun()
                with col_c:
                    if st.button("", icon=":material/delete:", key=f"delete_{chat_id}",
                                 type="tertiary", help="Delete"):
                        delete_chat(chat_id)
                        st.rerun()

    section_label("Dataset")
    if active_chat["df"] is None:
        uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls"], label_visibility="collapsed")

        if uploaded_file is not None:
            try:
                with st.spinner("Loading and profiling dataset..."):
                    load_dataset_into_chat(active_chat, uploaded_file.name, uploaded_file.getvalue())
            except DatasetLoadError as exc:
                st.error(str(exc))
            else:
                st.rerun()
    else:
        profile = active_chat["profile"]
        render_dataset_card(active_chat["dataset_name"], profile)

        c1, c2 = st.columns(2, gap="small")
        with c1:
            st.button("Clear chat", icon=":material/mop:", on_click=clear_active_chat, width="stretch")
        with c2:
            st.button("New dataset", icon=":material/upload_file:", on_click=reset_active_dataset, width="stretch")

        section_label("Report")
        report_format = st.segmented_control(
            "Format", ["PDF", "Word"], default="PDF", required=True,
            label_visibility="collapsed", key="report_format", width="stretch",
        )
        if st.button("Generate report", icon=":material/description:", width="stretch"):
            try:
                with st.spinner("Building report..."):
                    fmt = "pdf" if report_format == "PDF" else "docx"
                    report_path, mime = build_report(active_chat, fmt)
                    report_data = Path(report_path).read_bytes()
            except Exception:  # noqa: BLE001 - keep export failures inside the product UI
                st.error("The report could not be generated. Please retry or choose the other format.")
            else:
                st.download_button(
                    "Download report",
                    data=report_data,
                    file_name=Path(report_path).name,
                    mime=mime,
                    icon=":material/download:",
                    type="primary",
                    width="stretch",
                )


# --- Main chat area ---
if active_chat["df"] is None:
    render_welcome()
else:
    profile = active_chat["profile"]
    st.markdown(f"""
<div class="page-header">
<div class="eyebrow">Dataset</div>
<div class="page-title">{html.escape(active_chat['dataset_name'])}</div>
<div class="page-meta">{profile['rows']:,} rows &nbsp;·&nbsp; {profile['columns']:,} columns</div>
</div>
""", unsafe_allow_html=True)

    with st.expander("Preview data", icon=":material/table_view:"):
        st.dataframe(active_chat["df"], width="stretch", height=350)
    render_data_preparation(active_chat, active_id)

    for message in active_chat["messages"]:
        render_message(message)

    if active_chat.get("overview_pending"):
        with st.chat_message("assistant"):
            with st.spinner("Writing an overview of the dataset..."):
                add_overview(active_chat)
        st.rerun()

    question = st.chat_input("Ask a question about your data...")
    if not question:
        question = st.session_state.pop("pending_question", None)

    has_user_messages = any(m["role"] == "user" for m in active_chat["messages"])
    if not question and not has_user_messages:
        st.markdown('<div class="suggestions-label">Try asking</div>', unsafe_allow_html=True)
        cols = st.columns(2, gap="small")
        for i, example in enumerate(EXAMPLE_QUESTIONS):
            with cols[i % 2]:
                st.button(example, key=f"example_{i}", width="stretch",
                          icon=":material/arrow_outward:", on_click=ask_example, args=(example,))

    if question:
        add_user_message(active_chat, question)
        render_message({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                reply = answer_question(active_chat, question)
            st.markdown(reply["content"].replace("$", "\\$"))
            if reply["image"]:
                st.image(reply["image"])
            if reply.get("table"):
                render_result_table(reply["table"])
