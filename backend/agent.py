"""
backend/agent.py

The agent loop for the AI Data Analyst Agent: loading a dataset into a
chat and answering a question about it (planner -> guardrail -> tool ->
explanation). No Streamlit imports - the UI calls these functions and
renders whatever they return.
"""

import calendar
import logging
import re
import tempfile
from pathlib import Path

import pandas as pd

from tools.analysis_tools import analyze_dataset
from tools.analyst_insights import (
    column_role,
    dataset_insights,
    driver_analysis,
    format_insights,
    format_relationships,
    is_price_anomaly_question,
    relationship_analysis,
)
from tools.analytical_contracts import ColumnProfile, OverviewEvidence
from tools.analytical_validation import ContractError
from tools.chart_tools import create_chart, find_column
from tools.dataset_loader import detect_column_type, load_dataset, profile_dataset
from tools.llm_client import LLMError
from tools.planner import (
    PlannerResponseError,
    analytical_action,
    is_dataset_overview,
    plan_next_action,
)
from tools.query_engine import execute_query, filter_dataframe, format_query_result
from tools.runtime_contract_mapping import (
    UnsupportedRuntimeMapping,
    map_runtime_plan,
    query_result_evidence,
    schema_from_profile,
    validate_runtime_result,
)

logger = logging.getLogger(__name__)

BUSY_MESSAGE = (
    "The language model is not responding right now (it may be busy or rate-limited). "
    "Please wait a few seconds and ask again."
)
CONTRACT_ERROR_MESSAGE = "An internal analytical validation error occurred. Please retry the request."
PLANNER_ERROR_MESSAGE = (
    "I couldn't interpret the analysis plan. Please rephrase the request or specify the columns you want to analyze."
)
ANALYSIS_ERROR_MESSAGE = (
    "I couldn't complete that analysis. Check the requested columns and filter values, then try again."
)
UNEXPECTED_ERROR_MESSAGE = "An unexpected internal error occurred while analyzing the dataset. Please retry the request."

_MONTHS = {
    name.casefold(): number for number, name in enumerate(calendar.month_name) if name
}
_MONTHS.update({name.casefold(): number for number, name in enumerate(calendar.month_abbr) if name})
_DATE_TOKEN = r"\d{4}-\d{2}-\d{2}"
_MONTH_TOKEN = r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b"


def _date_filter_from_question(question: str, profile: dict):
    """Parse the supported absolute date scopes, clarifying any other date scope."""
    text = question.strip()
    iso_dates = re.findall(_DATE_TOKEN, text)
    month_years = re.findall(rf"{_MONTH_TOKEN}\s+\d{{4}}", text, flags=re.IGNORECASE)
    year_scopes = re.findall(r"\b(?:in|during|for)\s+((?:19|20)\d{2})\b", text, flags=re.IGNORECASE)
    year_tokens = re.findall(r"\b(?:19|20)\d{2}\b", text)
    month_words = re.findall(_MONTH_TOKEN, text, flags=re.IGNORECASE)
    relative = re.search(
        r"\b(?:last|past|this|next)\s+(?:fiscal\s+)?(?:\d+\s+)?(?:day|week|month|quarter|year)s?\b|"
        r"\bQ[1-4](?:\s+of)?\s+\d{4}\b|"
        r"\b(?:first|second|third|fourth)\s+quarter\s+of\s+\d{4}\b",
        text, flags=re.IGNORECASE,
    )
    quarter_scope = re.search(r"\b(?:Q[1-4]|(?:first|second|third|fourth)\s+quarter)\b",
                              text, flags=re.IGNORECASE)
    month_scope = re.search(
        rf"\b(?:in|during|for|since|after|before|on)\s+(?:the\s+)?{_MONTH_TOKEN}",
        text, flags=re.IGNORECASE,
    )
    month_range = re.search(
        rf"\bbetween\s+{_MONTH_TOKEN}(?:\s+\d{{4}})?\s+(?:and|to|through)\s+{_MONTH_TOKEN}",
        text, flags=re.IGNORECASE,
    )
    scoped_month = bool(month_scope or month_range or month_years)
    year_cue = re.search(r"\b(?:in|during|for|between|from|since|after|before|on)\b",
                         text, flags=re.IGNORECASE)
    date_requested = bool(iso_dates or relative or quarter_scope or scoped_month or
                          (year_tokens and year_cue))
    if not date_requested:
        return None, None, None

    supported = []
    iso_range = re.search(rf"\b(?:between|from)\s+({_DATE_TOKEN})\s+(?:and|to|through)\s+({_DATE_TOKEN})\b",
                          text, flags=re.IGNORECASE)
    if iso_range and len(iso_dates) == 2 and not month_words:
        supported.append((iso_range.group(1), iso_range.group(2)))
    elif len(iso_dates) == 1 and re.search(r"\b(?:on|during|for)\b", text, re.IGNORECASE) and not month_words:
        supported.append((iso_dates[0], iso_dates[0]))
    elif not iso_dates and len(month_years) == 1 and len(month_words) == 1:
        month_match = re.search(rf"({_MONTH_TOKEN})\s+(\d{{4}})", text, flags=re.IGNORECASE)
        if month_match:
            month = _MONTHS[month_match.group(1).casefold()[:3]]
            year = int(month_match.group(2))
            supported.append((f"{year:04d}-{month:02d}-01",
                              f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"))
    elif not iso_dates and not month_words and len(year_scopes) == 1:
        year = int(year_scopes[0])
        supported.append((f"{year:04d}-01-01", f"{year:04d}-12-31"))

    date_columns = [column["name"] for column in profile["columns_profile"]
                    if column["detected_type"] == "datetime"]
    named_columns = [name for name in date_columns
                     if re.search(r"(?<!\w)" + re.escape(str(name)) + r"(?!\w)", text, re.IGNORECASE)]
    explicitly_named_columns = []
    for column in profile["columns_profile"]:
        name = re.escape(str(column["name"]))
        declaration = (
            r"\b(?:date|time)\s+(?:column|field)(?:\s+(?:named|called))?\s+" +
            name + r"(?!\w)"
        )
        filter_reference = (
            r"\b(?:using|by|on|in|during|for|filter(?:ing)?(?:\s+(?:the\s+)?data)?(?:\s+by)?|where|"
            r"apply\s+(?:a\s+)?filter\s+to)"
            r"\s+(?:the\s+)?(?:column\s+)?" + name +
            r"(?:\s+column)?\s+(?=(?:between|from|during|in|on|for|after|before)\b)"
        )
        if any(re.search(pattern, text, re.IGNORECASE)
               for pattern in (declaration, filter_reference)):
            explicitly_named_columns.append(column["name"])
    if explicitly_named_columns and any(name not in date_columns for name in explicitly_named_columns):
        date_column = None
    elif len(named_columns) == 1:
        date_column = named_columns[0]
    elif len(date_columns) == 1:
        date_column = date_columns[0]
    elif not date_columns:
        date_column = None
    else:
        date_column = None

    if len(supported) != 1 or date_column is None:
        reason = ("I couldn't identify one date column for that filter." if date_column is None
                  else "I couldn't safely interpret that date filter.")
        return None, None, f"{reason} Please specify one date column and an absolute date range, such as 2025-01-01 through 2025-01-31."
    start, end = supported[0]
    return ([{"column": date_column, "op": "between", "value": [start, end]}],
            f"{date_column} from {start} through {end}", None)


def load_dataset_into_chat(chat: dict, file_name: str, file_bytes: bytes):
    """
    Load an uploaded file into `chat`, profile and analyze it, and append
    the "Dataset loaded" message. The LLM-written overview is slower, so it
    is left for add_overview() (chat["overview_pending"] is set).
    """
    suffix = Path(file_name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    chat["df"] = load_dataset(tmp_path)
    chat["profile"] = profile_dataset(chat["df"])
    chat["dataset_name"] = file_name
    if chat["title"] == "New chat":
        chat["title"] = file_name
    chat["messages"].append({
        "role": "assistant",
        "content": f"Dataset loaded: {file_name} "
                   f"({chat['profile']['rows']} rows, {chat['profile']['columns']} columns).",
    })

    column_types = {c["name"]: c["detected_type"] for c in chat["profile"]["columns_profile"]}
    chat["analysis"] = analyze_dataset(chat["df"], column_types)
    chat["overview_pending"] = True


def add_overview(chat: dict):
    """Summarize the loaded dataset using its calculated profile."""
    chat["overview_pending"] = False
    chat["messages"].append({
        "role": "assistant",
        "content": _dataset_overview(chat),
    })


def _dataset_overview(chat: dict) -> str:
    """Describe observed fields and statistics without inferring business causes."""
    profile = chat["profile"]
    columns = profile["columns_profile"]
    analysis = chat.get("analysis") or {}
    names = [str(column["name"]) for column in columns]
    fields = ", ".join(names[:4]) + (" and other fields" if len(names) > 4 else "")
    lines = [
        (f"The dataset has {profile['rows']:,} rows and {profile['columns']:,} columns, "
         f"with {profile['duplicate_rows']:,} duplicate rows."),
    ]
    if fields:
        lines.append(f"It appears to contain records described by {fields}.")
    lines.append("")
    for column in columns:
        name = column["name"]
        kind = column["detected_type"]
        role = column_role(name, kind)
        details = [kind, role]
        stats = (analysis.get(name) or {}).get("stats") or {}
        if kind == "numerical" and not role.startswith("possible identifier") and stats.get("min") is not None and stats.get("max") is not None:
            details.append(f"range {stats['min']:,.2f} to {stats['max']:,.2f}")
        elif kind == "datetime" and stats.get("min_date") is not None:
            details.append(f"dates {stats['min_date']} to {stats['max_date']}")
        elif kind == "categorical" and stats.get("mode") is not None:
            details.append(f"most frequent value {stats['mode']!r}")
        elif kind == "text" and chat.get("df") is not None:
            values = chat["df"][name].dropna()
            if not values.empty:
                sample = " ".join(str(values.iloc[0]).split())
                details.append(f"example {sample[:60]!r}" + ("…" if len(sample) > 60 else ""))
        else:
            details.append(f"{column['unique_values']:,} distinct values")
        if column["missing_values"]:
            details.append(f"{column['missing_values']:,} missing")
        lines.append(f"- {name} — " + ", ".join(details))
    return "\n".join(lines)


def add_user_message(chat: dict, question: str):
    """Record the user's question and use it as the chat title if none was set."""
    chat["messages"].append({"role": "user", "content": question})

    if chat["title"] in (chat["dataset_name"], "New chat"):
        chat["title"] = question if len(question) <= 40 else question[:37] + "..."


def answer_question(chat: dict, question: str) -> dict:
    """
    Plan and run the right tool for `question`, append the assistant's
    reply to the chat, and return it.

    Call add_user_message first so the planner sees the question in the
    conversation history.

    Returns
    -------
    dict
        {"role": "assistant", "content": str, "image": str | None}
    """
    try:
        reply_text, image_path = _run_question(chat, question)
    except LLMError:
        reply_text, image_path = BUSY_MESSAGE, None
    except PlannerResponseError:
        reply_text, image_path = PLANNER_ERROR_MESSAGE, None
    except ContractError:
        logger.error("Runtime analytical contract validation failed")
        reply_text, image_path = CONTRACT_ERROR_MESSAGE, None
    except ValueError:
        logger.error("Analytical execution rejected invalid input")
        reply_text, image_path = ANALYSIS_ERROR_MESSAGE, None
    except Exception as exc:  # noqa: BLE001 - classify unexpected failures at the public answer boundary
        logger.error("Unexpected runtime failure (%s)", type(exc).__name__)
        reply_text, image_path = UNEXPECTED_ERROR_MESSAGE, None

    reply = {
        "role": "assistant",
        "content": reply_text,
        "image": image_path,
    }
    chat["messages"].append(reply)
    return reply


def _run_question(chat: dict, question: str):
    """Plan, run the chosen tool and phrase the answer. Returns (text, image_path)."""
    profile = dict(chat["profile"])
    profile["category_examples"] = {
        col: list(result["stats"]["top_values"])
        for col, result in (chat.get("analysis") or {}).items()
        if result["type"] == "categorical" and result["stats"]
    }
    if chat.get("last_query"):
        profile["previous_query"] = {
            "spec": chat["last_query"]["spec"],
            "output_columns": list(chat["last_query"]["rows"][0]) if chat["last_query"]["rows"] else [],
        }
    # Explicit analytical questions must reach their text-producing tools even
    # if a general planner would choose an overview or a chart instead.
    decision = analytical_action(question)
    if decision is None:
        decision = plan_next_action(question, profile, chat["messages"])
    tool = decision["tool"]
    arguments = decision["arguments"]

    # Older planner responses may use analyze_dataset for a general overview.
    # Resolve that intent before the calculation-only fallback is reached.
    if tool == "analyze_dataset" and is_dataset_overview(question):
        tool = "dataset_overview"

    contract_mapping = None
    if tool in {"dataset_overview", "profile_dataset", "query_dataset"}:
        dataset_id = chat.get("dataset_name")
        if isinstance(dataset_id, str) and dataset_id.strip():
            schema = schema_from_profile(dataset_id, chat["profile"])
            try:
                contract_mapping = map_runtime_plan(tool, arguments, schema, dataset_id)
            except UnsupportedRuntimeMapping:
                # The adapter intentionally rejects legacy shapes that AR-01
                # cannot represent. Those remain on their unchanged runtime path.
                contract_mapping = None
            except (TypeError, ValueError) as exc:
                raise ContractError("Runtime planner decision does not satisfy the analytical contract.") from exc

    image_path = None
    analysis_df = chat["df"]
    date_scope = None
    if tool == "analyze_relationships" or (
        tool == "dataset_insights" and is_price_anomaly_question(question)
    ):
        filters, date_scope, clarification = _date_filter_from_question(question, chat["profile"])
        if clarification:
            return clarification, None
        if filters:
            try:
                analysis_df = filter_dataframe(analysis_df, filters)
            except ValueError:
                return ("I couldn't safely apply that date filter. Please check the date values and specify "
                        "one date column with an absolute date range."), None
            if analysis_df.empty:
                return f"No records matched {date_scope}.", None

    if tool == "query_dataset":
        try:
            result = execute_query(chat["df"], arguments)
            if contract_mapping is not None:
                try:
                    evidence = query_result_evidence(contract_mapping, result)
                    validate_runtime_result(contract_mapping, evidence)
                except (TypeError, ValueError) as exc:
                    raise ContractError("Runtime query result does not satisfy its validated plan.") from exc
            chat["last_query"] = result
            reply_text = format_query_result(result)
        except ContractError:
            chat.pop("last_query", None)
            raise
        except ValueError as exc:
            chat.pop("last_query", None)
            reply_text = f"I couldn't calculate that result. {exc}"
    elif tool == "analyze_relationships":
        result = relationship_analysis(analysis_df, chat["profile"], question)
        chat["last_insight"] = result
        reply_text = format_relationships(result)
    elif tool == "analyze_drivers":
        result = driver_analysis(chat["df"], chat["profile"], question)
        chat["last_insight"] = result
        reply_text = format_relationships(result)
    elif tool == "dataset_insights":
        result = dataset_insights(analysis_df, chat["profile"], question)
        chat["last_insight"] = result
        reply_text = format_insights(result)
    elif tool == "unsupported_analysis":
        reply_text = ("I can describe observed patterns and associations, but cannot establish causation "
                      "or provide a validated forecast from this analysis.")
    elif tool == "clarify":
        reply_text = "Could you specify the column, measure, or filter you want to use?"
    elif tool == "dataset_overview":
        reply_text = _dataset_overview(chat)
        if contract_mapping is not None:
            columns = tuple(ColumnProfile(
                column["name"], column["detected_type"],
                column["missing_values"], column["unique_values"],
            ) for column in chat["profile"]["columns_profile"])
            evidence = OverviewEvidence(chat["profile"]["rows"], columns,
                                       chat["profile"]["duplicate_rows"])
            validate_runtime_result(contract_mapping, evidence)
    elif tool == "profile_dataset":
        profile = chat["profile"]
        reply_text = (
            f"The dataset has {profile['rows']:,} rows, {profile['columns']:,} columns, "
            f"and {profile['duplicate_rows']:,} duplicate rows.\n\n"
            + "\n".join(f"- {c['name']}: {c['detected_type']}, {c['missing_values']:,} missing"
                         for c in profile["columns_profile"])
        )
        if contract_mapping is not None:
            columns = tuple(ColumnProfile(
                column["name"], column["detected_type"],
                column["missing_values"], column["unique_values"],
            ) for column in profile["columns_profile"])
            evidence = OverviewEvidence(profile["rows"], columns, profile["duplicate_rows"])
            validate_runtime_result(contract_mapping, evidence)
    elif tool == "analyze_dataset":
        reply_text = "Please specify the measure and calculation you want, such as the total or average of a column."
    elif tool == "create_chart":
        try:
            chart_data = chat["df"]
            arguments = dict(arguments)
            if arguments.pop("use_last_query", False):
                result = chat.get("last_query")
                if not result or not result["rows"]:
                    raise ValueError("There is no previous calculated result to chart.")
                chart_data = pd.DataFrame(result["rows"])
            _apply_chart_guardrail(chart_data, arguments)
            chart_info = create_chart(chart_data, **arguments)
            image_path = chart_info["path"]
            reply_text = _describe_chart(chart_info)
        except ValueError as exc:
            reply_text = f"I couldn't create that chart. {exc}"
        except Exception:
            logger.exception("Unexpected chart generation failure")
            reply_text = (
                "I couldn't create a chart from that request. Please specify the chart type "
                "and the column(s) to plot, for example: bar chart of Quantity Ordered by Product."
            )
    elif tool == "chat":
        reply_text = _general_chat(question, chat["profile"])
    else:
        reply_text = (
            "I wasn't able to determine how to answer that. Could you rephrase it, "
            "mentioning the column(s) you are interested in?"
        )

    if date_scope:
        reply_text = f"For {date_scope}: {reply_text}"
    return reply_text, image_path


def _apply_chart_guardrail(df, arguments: dict):
    """
    If the planner picked "bar" but both resolved columns are numerical,
    a bar chart doesn't make sense - override to scatter.
    """
    requested_type = arguments.get("chart_type", "bar")
    x_col = find_column(df, arguments.get("x_column"))
    y_col = find_column(df, arguments.get("y_column"))
    if requested_type == "bar" and x_col and y_col:
        if (
            detect_column_type(df[x_col]) == "numerical"
            and detect_column_type(df[y_col]) == "numerical"
        ):
            arguments["chart_type"] = "scatter"


def _describe_chart(chart_info: dict) -> str:
    if chart_info["chart_type"] == "heatmap":
        return "Correlation heatmap of the numeric columns:"
    if chart_info["y_column"] and chart_info["chart_type"] not in ("histogram",):
        return f"{chart_info['chart_type'].capitalize()} chart of {chart_info['y_column']} by {chart_info['x_column']}:"
    return f"{chart_info['chart_type'].capitalize()} chart of {chart_info['x_column']}:"


def _general_chat(question: str, profile: dict) -> str:
    return "I can help analyze your dataset. Ask for a calculation, breakdown, or chart."
