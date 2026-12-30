"""
backend/agent.py

The agent loop for the AI Data Analyst Agent: loading a dataset into a
chat and answering a question about it (planner -> guardrail -> tool ->
explanation). No Streamlit imports - the UI calls these functions and
renders whatever they return.
"""

import calendar
import logging
import math
import re
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pandas as pd

from tools.advanced_analysis import (
    execute_analysis,
    format_analysis_result,
    validate_analysis_plan,
)
from tools.analysis_tools import analyze_dataset
from tools.analyst_insights import (
    column_role,
    dataset_insights,
    driver_analysis,
    format_insights,
    format_relationships,
    is_estimated_total_revenue_question,
    is_price_anomaly_question,
    relationship_analysis,
)
from tools.analytical_contracts import ColumnProfile, OverviewEvidence
from tools.analytical_validation import ContractError
from tools.chart_tools import create_chart, select_chart_type
from tools.data_profiling import profile_dataframe
from tools.data_quality import assess_data_quality
from tools.dataset_loader import (
    DatasetLoadError,
    load_dataset_with_quality,
    validate_dataset_upload_size,
)
from tools.llm_client import LLMError
from tools.planner import (
    PlannerResponseError,
    advanced_analysis_action,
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
MAX_STORED_QUERY_ROWS = 100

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
    validate_dataset_upload_size(len(file_bytes), file_name)
    try:
        temp_directory = tempfile.TemporaryDirectory(prefix="ai_data_analyst_upload_")
    except OSError as exc:
        raise DatasetLoadError(
            "Temporary upload storage could not be created.",
            code="temporary_file_create_failed",
        ) from exc
    failed = False
    try:
        suffix = Path(file_name).suffix
        tmp_path = Path(temp_directory.name) / f"upload{suffix}"
        try:
            tmp_path.write_bytes(file_bytes)
        except OSError as exc:
            raise DatasetLoadError(
                "The uploaded file could not be written to temporary storage.",
                code="temporary_file_write_failed",
            ) from exc

        loaded = load_dataset_with_quality(tmp_path)
    except BaseException:
        failed = True
        raise
    finally:
        try:
            cleanup_temporary_upload_directory(temp_directory)
        except DatasetLoadError as exc:
            if not failed:
                raise
            logger.error("Temporary upload cleanup failed after another error (%s)", exc.code)

    # The temporary file is no longer needed. Build all derived state before
    # replacing the current session dataset so a failed profile keeps the old one.
    profile_result = profile_dataframe(loaded.data, ingestion=loaded.quality)
    profile = profile_result.to_legacy_dict(loaded.quality)
    quality_assessment = assess_data_quality(loaded.data, profile_result, loaded.quality)
    column_types = {c["name"]: c["detected_type"] for c in profile["columns_profile"]}
    analysis = analyze_dataset(loaded.data, column_types)
    quality_note = ""
    if loaded.quality.completely_empty_rows or loaded.quality.repeated_header_rows:
        quality_note = (
            f" Structural rows excluded: {loaded.quality.completely_empty_rows:,} completely empty, "
            f"{loaded.quality.repeated_header_rows:,} exact repeated headers."
        )
    chat.update(
        df=loaded.data,
        canonical_df=loaded.data,
        source_df=loaded.source_data,
        quality=loaded.quality,
        profile_result=profile_result,
        profile=profile,
        quality_assessment=quality_assessment,
        dataset_name=file_name,
        analysis=analysis,
        last_query=None,
        last_insight=None,
        last_result_table=None,
        last_analysis_context=None,
        analysis_history=[],
        preparation_history=[],
        preparation_history_truncated=False,
        preparation_undo_states=[],
        overview_pending=True,
    )
    if chat["title"] == "New chat":
        chat["title"] = file_name
    chat["messages"].append({
        "role": "assistant",
        "content": f"Dataset loaded: {file_name} "
                   f"({profile['rows']} rows, {profile['columns']} columns).{quality_note}",
    })


def cleanup_temporary_upload_directory(temp_directory) -> None:
    """Remove only an upload-owned TemporaryDirectory; safe to call repeatedly."""
    try:
        temp_directory.cleanup()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise DatasetLoadError(
            "Temporary upload storage could not be removed.",
            code="temporary_file_cleanup_failed",
        ) from exc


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
         f"with {profile['duplicate_rows']:,} duplicate rows and "
         f"{profile.get('memory_bytes', 0) / (1024 * 1024):,.2f} MiB of in-memory data."),
    ]
    distribution = profile.get("type_distribution") or {}
    if distribution:
        lines.append("Column types: " + ", ".join(
            f"{kind} {count}" for kind, count in sorted(distribution.items())
        ) + ".")
    empty_columns = profile.get("completely_empty_columns") or []
    if empty_columns:
        lines.append("Completely empty columns: " + ", ".join(map(str, empty_columns)) + ".")
    quality = profile.get("ingestion_quality")
    if quality and (quality["completely_empty_rows"] or quality["repeated_header_rows"]):
        lines.append(
            f"Ingestion excluded {quality['completely_empty_rows']:,} completely empty rows and "
            f"{quality['repeated_header_rows']:,} exact repeated header rows from "
            f"{quality['original_row_count']:,} source records."
        )
    if fields:
        lines.append(f"It appears to contain records described by {fields}.")
    lines.append("")
    for column in columns:
        name = column["name"]
        kind = column["detected_type"]
        role = column_role(name, kind)
        details = [kind, role]
        stats = (analysis.get(name) or {}).get("stats") or {}
        profile_details = column.get("numeric_summary") or {}
        if kind == "numerical" and not role.startswith("possible identifier") and stats.get("min") is not None and stats.get("max") is not None:
            details.append(f"range {stats['min']:,.2f} to {stats['max']:,.2f}")
            if profile_details.get("median") is not None:
                details.append(f"median {profile_details['median']:,.2f}")
            if profile_details.get("iqr") is not None:
                details.append(f"IQR {profile_details['iqr']:,.2f}")
        elif kind == "datetime" and stats.get("min_date") is not None:
            date_details = column.get("datetime_summary") or {}
            cadence = date_details.get("temporal_granularity", "unknown")
            details.append(f"dates {stats['min_date']} to {stats['max_date']} ({cadence})")
        elif kind == "categorical" and stats.get("mode") is not None:
            details.append(f"most frequent value {stats['mode']!r}")
            category_details = column.get("categorical_summary") or {}
            top_categories = category_details.get("top_categories", [])[:3]
            if top_categories:
                details.append("top values " + ", ".join(
                    f"{item['value']!r} ({item['percentage']:.1f}%)" for item in top_categories
                ))
        elif kind == "text" and chat.get("df") is not None:
            values = chat["df"][name].dropna()
            if not values.empty:
                sample = " ".join(str(values.iloc[0]).split())
                details.append(f"example {sample[:60]!r}" + ("…" if len(sample) > 60 else ""))
        else:
            details.append(f"{column['unique_values']:,} distinct values")
        if column["missing_values"]:
            details.append(f"{column['missing_values']:,} missing")
            details.append(f"{column.get('missing_percentage', 0):.1f}% missing")
        if column.get("invalid_numeric_values"):
            details.append(f"{column['invalid_numeric_values']:,} invalid numeric values")
        if column.get("invalid_date_values"):
            details.append(f"{column['invalid_date_values']:,} invalid date values")
        lines.append(f"- {name} — " + ", ".join(details))
    assessment = chat.get("quality_assessment")
    if assessment and assessment.findings:
        warnings = [finding for finding in assessment.findings if finding.severity in {"warning", "error"}]
        if warnings:
            lines.extend(["", "Quality findings:"])
            lines.extend(f"- {finding.explanation} Scope: {finding.scope}; affected: {finding.affected_count}."
                         for finding in warnings[:5])
        recommendations = []
        for finding in assessment.findings:
            if finding.severity in {"warning", "error"} and finding.recommendation not in recommendations:
                recommendations.append(finding.recommendation)
        if recommendations:
            lines.append("Preparation recommendations: " + " ".join(recommendations[:3]))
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
        reply_text, image_path, table = _run_question(chat, question)
    except LLMError:
        reply_text, image_path, table = BUSY_MESSAGE, None, None
    except PlannerResponseError:
        reply_text, image_path, table = PLANNER_ERROR_MESSAGE, None, None
    except ContractError:
        logger.error("Runtime analytical contract validation failed")
        reply_text, image_path, table = CONTRACT_ERROR_MESSAGE, None, None
    except ValueError:
        logger.error("Analytical execution rejected invalid input")
        reply_text, image_path, table = ANALYSIS_ERROR_MESSAGE, None, None
    except Exception as exc:  # noqa: BLE001 - classify unexpected failures at the public answer boundary
        logger.error("Unexpected runtime failure (%s)", type(exc).__name__)
        reply_text, image_path, table = UNEXPECTED_ERROR_MESSAGE, None, None

    reply = {
        "role": "assistant",
        "content": reply_text,
        "image": image_path,
        "table": table,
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
    if chat.get("last_analysis_context"):
        profile["previous_analysis"] = chat["last_analysis_context"]
    # Explicit analytical questions must reach their text-producing tools even
    # if a general planner would choose an overview or a chart instead.
    decision = advanced_analysis_action(question, profile)
    if decision is None and is_estimated_total_revenue_question(question, chat["profile"]):
        decision = {"tool": "dataset_insights", "arguments": {}}
    if decision is None:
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
    result = None
    analysis_df = chat["df"]
    date_scope = None
    if tool == "analyze_relationships" or (
        tool == "dataset_insights" and is_price_anomaly_question(question)
    ):
        filters, date_scope, clarification = _date_filter_from_question(question, chat["profile"])
        if clarification:
            return clarification, None, None
        if filters:
            try:
                analysis_df = filter_dataframe(analysis_df, filters)
            except ValueError:
                return ("I couldn't safely apply that date filter. Please check the date values and specify "
                        "one date column with an absolute date range."), None, None
            if analysis_df.empty:
                return f"No records matched {date_scope}.", None, None

    if tool == "advanced_analysis":
        plan = validate_analysis_plan(arguments, chat["df"])
        result = execute_analysis(chat["df"], plan, chat.get("quality"))
        chat["last_insight"] = result
        reply_text = format_analysis_result(result)
    elif tool == "query_dataset":
        try:
            result = execute_query(chat["df"], arguments)
            if contract_mapping is not None:
                try:
                    evidence = query_result_evidence(contract_mapping, result)
                    validate_runtime_result(contract_mapping, evidence)
                except (TypeError, ValueError) as exc:
                    raise ContractError("Runtime query result does not satisfy its validated plan.") from exc
            chat["last_query"] = _bounded_query_result(result)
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
                previous_query = chat.get("last_query")
                latest_context = chat.get("last_analysis_context") or {}
                if (previous_query and previous_query.get("truncated")
                        and latest_context.get("tool") == "query_dataset"):
                    # The session keeps only a preview. Re-run its validated spec
                    # against the unchanged session frame for a complete chart.
                    previous_rows = execute_query(chat["df"], previous_query["spec"])["rows"]
                else:
                    previous_rows = chat.get("last_result_table")
                    if not previous_rows:
                        previous_rows = previous_query.get("rows") if previous_query else None
                if not previous_rows:
                    raise ValueError("There is no previous calculated result to chart.")
                chart_data = pd.DataFrame(previous_rows)
            _apply_chart_guardrail(chart_data, arguments, question)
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
    table = _presentation_table(tool, result)
    if result is not None and tool in {
        "advanced_analysis", "query_dataset", "analyze_relationships", "analyze_drivers",
        "dataset_insights", "profile_dataset", "dataset_overview",
    }:
        _record_analysis(chat, question, tool, result, reply_text, table)
    return reply_text, image_path, table


def _json_safe(value):
    """Convert computed results to bounded JSON-compatible Python values."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value[:100]]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def _presentation_table(tool: str, result) -> dict | None:
    """Return a small UI table derived from the result that was actually computed."""
    rows = None
    if tool == "query_dataset" and isinstance(result, dict):
        rows = result.get("rows")
    elif tool == "advanced_analysis" and hasattr(result, "details"):
        details = result.details
        rows = details.get("rows") or details.get("pairs") or details.get("findings")
        if rows is None and "columns" in details:
            column_values = details["columns"]
            if isinstance(column_values, dict):
                rows = [{"column": name, **values} for name, values in column_values.items()]
            elif isinstance(column_values, list):
                rows = column_values
    elif isinstance(result, dict):
        if isinstance(result.get("product_revenue"), dict):
            rows = result["product_revenue"].get("products")
        elif isinstance(result.get("price_analysis"), dict):
            rows = result["price_analysis"].get("groups")
        elif isinstance(result.get("findings"), list):
            rows = result["findings"]
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        return None
    return {"rows": _json_safe(rows[:100]), "total_rows": len(rows), "truncated": len(rows) > 100}


def _bounded_query_result(result: dict) -> dict:
    """Retain only a UI/chart-sized query preview in long-lived session state."""
    rows = result.get("rows")
    if not isinstance(rows, list) or len(rows) <= MAX_STORED_QUERY_ROWS:
        return result
    return {**result, "rows": rows[:MAX_STORED_QUERY_ROWS], "total_rows": len(rows), "truncated": True}


def _record_analysis(chat: dict, question: str, tool: str, result, answer: str, table: dict | None):
    history = chat.setdefault("analysis_history", [])
    retained_result = _bounded_query_result(result) if tool == "query_dataset" and isinstance(result, dict) else result
    safe_result = _json_safe(retained_result)
    entry = {
        "question": question,
        "tool": tool,
        "answer": answer,
        "result": safe_result,
        "table": table,
        "dataset_name": chat.get("dataset_name"),
        "rows_at_execution": len(chat.get("df")) if chat.get("df") is not None else None,
        "preparation_steps": len(chat.get("preparation_history", [])),
    }
    history.append(entry)
    del history[:-20]
    chat["last_result_table"] = table["rows"] if table else None
    chat["last_analysis_context"] = {
        "question": question,
        "tool": tool,
        "answer": answer[:2000],
        "columns": (list(result.columns) if hasattr(result, "columns") else
                    list(result.get("spec", {}).get("group_by", [])) if isinstance(result, dict) else []),
        "table_preview": table["rows"][:5] if table else [],
        "preparation_steps": entry["preparation_steps"],
    }


def _apply_chart_guardrail(df, arguments: dict, question: str = ""):
    """Preserve explicit types and deterministically infer safe automatic choices."""
    arguments["chart_type"] = select_chart_type(
        df,
        question=question,
        x_column=arguments.get("x_column"),
        y_column=arguments.get("y_column"),
        requested_type=arguments.get("chart_type"),
    )


def _describe_chart(chart_info: dict) -> str:
    if chart_info["chart_type"] == "heatmap":
        return "Correlation heatmap of the numeric columns:"
    if chart_info["y_column"] and chart_info["chart_type"] not in ("histogram",):
        return f"{chart_info['chart_type'].capitalize()} chart of {chart_info['y_column']} by {chart_info['x_column']}:"
    return f"{chart_info['chart_type'].capitalize()} chart of {chart_info['x_column']}:"


def _general_chat(question: str, profile: dict) -> str:
    return "I can help analyze your dataset. Ask for a calculation, breakdown, or chart."
