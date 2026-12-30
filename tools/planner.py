"""
planner.py

Step 34 of the AI Data Analyst Agent project.

Improved chart-type selection guidance: explicit rules and examples for
when to pick scatter, pie, and heatmap vs bar/line/histogram - a small
model doesn't reliably infer this from vague wording alone, so the
instructions now spell it out directly. A deterministic code-level
guardrail in app.py backs this up further.

Conversation history keeps more TURNS (14) by truncating each message
instead of dropping whole exchanges, preserving memory of earlier
context across a longer conversation.
"""

import json
import re

from tools.analyst_insights import (
    analytical_intent,
    columns_in_question,
    is_price_anomaly_question,
)
from tools.llm_client import ask_llm

# Standing instructions for every user-facing answer (explanations,
# insights, general chat). Sent as the system message.
ANALYST_STYLE = """You are a senior data analyst presenting findings to a business stakeholder.

Tone:
- Clear, precise and neutral. No filler, no exclamation marks, no emojis.
- Do not open with pleasantries ("Great question", "Sure", "Certainly") or narrate yourself ("I noticed", "Let me").
- Lead with the direct answer in the first sentence, then add supporting detail only where it adds value.

Accuracy:
- Use ONLY figures that appear in the data you are given. Never estimate, extrapolate or invent numbers.
- If the data provided does not contain what is needed to answer, say so plainly in one sentence and state what can be answered instead. Do not guess.
- Ignore statistics computed on identifier columns (IDs, order numbers, codes) - their averages and ranges are meaningless.
- Do not speculate about causes or business reasons; describe what the data shows.
- Never mention tools, JSON, prompts or other internals; refer to "the current analysis" instead.
- Do not add currency symbols or units unless they are part of the column name or the data itself.

Formatting (the text is shown in a chat window and copied into PDF/Word reports as plain text):
- Short paragraphs. For three or more related items, use a list with each line starting with "- ".
- Numbers: comma thousands separators (9,723), at most 2 decimal places, and always say which column a number belongs to.
- Refer to columns by their exact names.
- No headings, no bold or italics, no markdown tables, no code or programming terms.
- Plain ASCII punctuation only: regular hyphens and spaces."""

# Typographic characters the model sometimes emits that render badly in the
# chat and in PDF reports (fpdf's core fonts are Latin-1 only).
_CHAR_REPLACEMENTS = {
    "‐": "-", "‑": "-", "‒": "-", "–": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "…": "...", " ": " ", " ": " ", " ": " ", "\u200b": "",
    "•": "-",
}


class PlannerResponseError(ValueError):
    """The planner response could not be parsed into a valid tool decision."""


def clean_response(text: str) -> str:
    """Normalize typography and strip any leftover markdown emphasis."""
    # Thousands separators written as thin/narrow spaces ("9 723") -> "9,723"
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", ",", text)
    text = re.sub(r"[ \t]*—[ \t]*", " - ", text)
    for bad, good in _CHAR_REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)__(.+?)__(?!\w)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


TOOLS_DESCRIPTION = """
You have access to these tools:

1. profile_dataset
   - Purpose: get basic structure of the dataset (row/column counts, column types, missing values, duplicates).
   - Arguments: none.

   Use dataset_overview for general dataset overviews and questions about what the data represents.

2. analyze_dataset
   - Purpose: get descriptive statistics for every column (mean/median/min/max for numbers, top values for categories, date ranges for dates).
   - Arguments: none.

3. create_chart
   - Purpose: create a chart and save it as an image.
   - Arguments:
     - chart_type: optional; if omitted, the application selects a type from the question and column types.
       If supplied, use one of "bar", "line", "histogram", "scatter", "pie", "heatmap".
     - x_column: name of the column for the x-axis (not needed for heatmap)
     - y_column: name of the numeric column for the y-axis; optional for a categorical count bar, omit for histogram and heatmap
     - use_last_query: true only when charting a previous calculated result; use its output column names.
   - Use "heatmap" only when the user explicitly asks to visualize a correlation
     matrix or relationships among multiple numeric variables.
   - Use "scatter" only when the user explicitly asks to visualize a relationship
     between two specific numeric columns.
   - Use "pie" for share/percentage breakdown of a category.

4. chat
   - Purpose: respond to general conversation, greetings, or questions unrelated to the dataset.
   - Arguments: none.

5. query_dataset
   - Execute a specific analytical request with structured arguments.
   - Arguments: {"filters": [{"column": "Status", "op": "eq", "value": "Completed"}],
     "group_by": ["Region"], "aggregations": [{"op": "sum", "column": "Revenue", "alias": "revenue"}],
     "sort": {"column": "revenue", "direction": "desc"}, "limit": 10}.
   - For individual records use "select": ["Date", "Revenue"] instead of aggregations.
     Sort by a selected column. Otherwise aggregations is required.
   - Use exact column names from the profile.
   - Filter operators are eq, ne, gt, gte, lt, lte, between (two values), is_missing, not_missing.
   - Aggregation operators are sum, mean, median, min, max, count, distinct_count, std,
     percentage. Count without a column counts rows. Percentage requires a column and
     value and calculates the percent of all matching rows equal to that value.
   - For date grouping use "date_group": {"column": "Date", "frequency": "month"}
     (day, month or year). Sort by an aggregation alias or grouping column.

6. clarify
   - Use when the requested measure, column, filter value or operation is ambiguous
     or unavailable. Return empty arguments and ask the user to specify the missing detail.

7. dataset_overview
   - Describe the dataset, its columns, dimensions and notable observed characteristics.
   - Arguments: none. No requested measure or aggregation is necessary.

8. advanced_analysis
   - Use for explicit distribution, missing-pattern, outlier, numeric relationship/covariance,
     group comparison, trend, time-series, segmentation or ranking analysis.
   - Arguments are a validated structured plan. Supported shapes:
     {"operation":"distribution","columns":["Revenue"]}
     {"operation":"missing_patterns"}
     {"operation":"outliers","columns":["Revenue"]}
     {"operation":"relationship","columns":["Revenue","Quantity"]}
     {"operation":"comparison","group_by":["Region"],"metrics":[{"column":"Revenue","aggregation":"mean"}]}
     {"operation":"segmentation","group_by":["Region"],"metrics":[{"column":"Revenue","aggregation":"sum"}]}
     {"operation":"ranking","group_by":["Product"],"metrics":[{"column":"Revenue","aggregation":"sum"}],"top_n":5,"direction":"desc"}
     {"operation":"trend","date_column":"Date","frequency":"month","metrics":[{"column":"Revenue","aggregation":"sum"}]}
     {"operation":"time_series","date_column":"Date","frequency":"week","metrics":[{"column":"Revenue","aggregation":"sum"}]}
   - Metrics support count, sum, mean, median, min or max. A null column is allowed only for row count.
   - For rankings with multiple metrics, include rank_by using the derived metric name, such as "sum(Revenue)".
   - Time frequency must be explicitly supported by the request or conversation; never infer one silently.
   - Use exact column names. Include explicit filters as query_dataset filter objects when requested.
   - Never calculate values in the plan. Python computes and formats all evidence.
"""

PLANNER_INSTRUCTIONS = """
You are a planning module for a data analysis agent. You do NOT calculate
anything yourself. Your only job is to decide which ONE tool should be
called next to help answer the user's question, based on the dataset
profile and the conversation so far.

IMPORTANT RULES:
- Route according to this policy:
  * query_dataset: scalar/grouped aggregation, row selection, filters, percentages,
    date_group summaries, and the existing single-metric grouped sum top-N ranking.
  * advanced_analysis distribution: numerical or categorical distributions and summaries.
  * deterministic analyze_relationships remains first for ordinary relationship/correlation
    questions; advanced_analysis relationship handles explicit covariance requests and other
    pairwise numeric requests that do not match that legacy route.
  * advanced_analysis missing_patterns: per-column and co-missingness patterns.
  * advanced_analysis outliers: general numeric outlier screening; product-price anomaly
    interpretation remains with the existing specialized analysis route.
  * advanced_analysis comparison/segmentation: multi-segment or multi-metric comparison,
    with the requested grouping keys and metrics preserved.
  * advanced_analysis ranking: bottom-N or rankings over metrics/aggregations outside
    query_dataset's existing single-metric grouped sum ranking. Multiple metrics require rank_by.
  * advanced_analysis trend/time_series: explicit time-bucket trends, changes or interval
    diagnostics. Preserve the requested date column, metric and explicit frequency.
  * clarify: missing/ambiguous required columns, metrics or frequency; unsupported requests
    must not be redirected to an unrelated operation.
- Do not assume a time frequency. If it is not stated and cannot be resolved from history,
  use clarify. Never answer with invented calculations or unfiltered summaries for filtered asks.
- Never substitute a different metric or column for the requested one.
- Examples of query_dataset arguments
  total revenue: {"aggregations":[{"op":"sum","column":"Revenue"}]}
  average amount: {"aggregations":[{"op":"mean","column":"Amount"}]}
  top customers: {"group_by":["Customer"],"aggregations":[{"op":"sum","column":"Revenue","alias":"revenue"}],"sort":{"column":"revenue","direction":"desc"},"limit":10}
  revenue by region: {"group_by":["Region"],"aggregations":[{"op":"sum","column":"Revenue"}]}
  monthly sales: {"date_group":{"column":"Date","frequency":"month"},"aggregations":[{"op":"sum","column":"Sales"}]}
  completed percentage: {"aggregations":[{"op":"percentage","column":"Status","value":"Completed"}]}
  Use category_examples in the profile to resolve literal values when available.
- Use profile_dataset for structure and basic profile counts. Use the selected analytical
  tool above for calculations. Never use chat for dataset questions.
- Only use "chat" for clear non-data messages: greetings ("hi", "who are you"),
  thanks, or questions with absolutely nothing to do with the dataset.
- Only use create_chart if the user explicitly asks to see/show/plot/visualize
  something. Never pick create_chart for vague questions like "what do you see".
- Use the conversation history to understand follow-up questions. For example,
  if the user previously asked about "revenue by product" and now says
  "what about by region instead", understand they still want revenue, just
  grouped differently.

Chart type selection is important - match the request to the RIGHT chart_type:
- "chart"/"graph" with one category and one number, or "compare X across Y" -> bar
- "over time", "trend", "by date/month/year" -> line
- "distribution of X", "spread of X" -> histogram
- "X vs Y", "relationship between X and Y", "scatter" -> scatter (x_column and y_column both numerical)
- "percentage", "share", "proportion", "breakdown of X" -> pie (x_column categorical, y_column numerical)
- "plot a correlation matrix", "show a heatmap of numeric relationships" -> heatmap (no x_column/y_column needed)
- When the user's chart intent is clear but the data-driven type is not, omit chart_type so the application can infer it deterministically.
- For a categorical column by itself, use a bar chart of record counts; do not pair it with an unrelated numeric column.

Examples:
"what does that data represent" -> dataset_overview
"describe this dataset" -> dataset_overview
"what information does this dataset contain" -> dataset_overview
"what do you see in this dataset" -> dataset_overview
"are there missing values" -> profile_dataset
"show me a chart of revenue by product" -> create_chart, chart_type=bar, x_column=product, y_column=revenue
"revenue trend over time" -> create_chart, chart_type=line, x_column=date, y_column=revenue
"scatter plot of quantity vs price" -> create_chart, chart_type=scatter, x_column=quantity, y_column=price
"pie chart of revenue by product" -> create_chart, chart_type=pie, x_column=product, y_column=revenue
"what percentage of sales come from each region" -> create_chart, chart_type=pie, x_column=region, y_column=revenue
"show correlation between quantity, price, and revenue" -> create_chart, chart_type=heatmap
"how are the numeric columns related" -> create_chart, chart_type=heatmap
"hi" -> chat
"who are you" -> chat
"thanks!" -> chat

Respond with ONLY a JSON object, no other text, no markdown formatting,
in exactly this shape:

{"tool": "<tool_name>", "arguments": {<arguments as needed>}}
"""


def _format_history(history: list) -> str:
    """
    Turn a list of {"role": ..., "content": ...} messages into a simple
    readable transcript for the prompt. Keeps more TURNS than before by
    truncating each individual message instead of dropping whole
    exchanges - this preserves memory of earlier context (e.g. column
    names discussed several questions ago) while still limiting total
    prompt size.
    """
    if not history:
        return "(no previous conversation)"

    recent = history[-14:]
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        if len(content) > 220:
            content = content[:217] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    """
    Extract a JSON object from the LLM's response text, even if the model
    wrapped it in markdown code fences or added stray text around it.
    """
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise PlannerResponseError("Planner response was not valid JSON.") from e

    raise PlannerResponseError("Planner response did not contain a JSON object.")


def is_dataset_overview(question: str) -> bool:
    """Recognize standalone overview requests without intercepting calculations."""
    text = question.strip().lower().rstrip("?.!").strip()
    text = re.sub(r"^please\s+", "", text)
    text = re.sub(r"\s+please$", "", text)
    target = r"(?:this|that|the|my) (?:data|dataset)"
    patterns = (
        rf"what does {target} represent",
        rf"(?:describe|summarize) {target}",
        rf"explain {target}",
        rf"what should i know about {target}",
        r"what are the (?:important|key) columns(?: in (?:this|the) dataset)?",
        rf"what information does {target} contain",
        rf"(?:give|show) me (?:an? )?(?:overview|summary) of {target}",
        rf"what can i learn from {target}",
        rf"what do you see in {target}",
    )
    return any(re.fullmatch(pattern, text) for pattern in patterns)


def advanced_analysis_action(question: str, dataset_profile: dict) -> dict | None:
    """Route only narrow advanced intents that legacy deterministic routes intercept.

    Ordinary relationship and product-price anomaly requests remain assigned to
    their existing specialized handlers. Column references use the same exact
    name matching as those handlers.
    """
    text = question.lower().strip()
    if re.search(r"\b(chart|plot|graph|visuali[sz]e|heatmap|scatter)\b", text):
        return None
    if is_price_anomaly_question(question):
        return None
    if re.search(
        r"\b(?:missing(?:[- ]data)? patterns?|missing(?: value| cell| column| field)s? patterns?|"
        r"patterns? (?:of|in) missing(?: data| values?| cells?)|co[- ]missing(?:ness)?|"
        r"which (?:columns|fields) are missing together)\b",
        text,
    ):
        return {"tool": "advanced_analysis", "arguments": {"operation": "missing_patterns"}}

    columns = [item["name"] for item in dataset_profile.get("columns_profile", [])]
    named = columns_in_question(question, columns)
    kinds = {item["name"]: item["detected_type"]
             for item in dataset_profile.get("columns_profile", [])}
    if re.search(r"\b(covariance|covariances|covary|covaries)\b", text):
        selected = named or (
            [name for name, kind in kinds.items() if kind == "numerical"]
            if re.search(r"\b(all|every) (?:numeric|numerical) columns?\b", text) else []
        )
        if len(selected) >= 2 and all(kinds.get(name) == "numerical" for name in selected):
            return {"tool": "advanced_analysis", "arguments": {
                "operation": "relationship", "columns": selected,
            }}
        return {"tool": "clarify", "arguments": {}}

    if re.search(r"\b(outliers?|anomal(?:y|ies)|unusual values?)\b", text) and not re.search(
        r"\b(key insights|main insights|key findings|what stands out|what should i know)\b", text
    ):
        selected = named or [name for name, kind in kinds.items() if kind == "numerical"]
        if selected and all(kinds.get(name) == "numerical" for name in selected):
            return {"tool": "advanced_analysis", "arguments": {
                "operation": "outliers", "columns": selected,
            }}
        return {"tool": "clarify", "arguments": {}}
    return None


def analytical_action(question: str) -> dict | None:
    """Resolve explicit analytical requests before a general planner can choose a tool."""
    tools = {
        "relationships": "analyze_relationships",
        "drivers": "analyze_drivers",
        "insights": "dataset_insights",
        "product_revenue": "dataset_insights",
        "price_anomalies": "dataset_insights",
        "unsupported": "unsupported_analysis",
    }
    tool = tools.get(analytical_intent(question))
    return {"tool": tool, "arguments": {}} if tool else None


def plan_next_action(user_question: str, dataset_profile: dict, history: list | None = None) -> dict:
    """
    Ask the LLM which tool to call next, given a user's question, the
    dataset's profile, and the recent conversation history.

    Returns
    -------
    dict
        Shape: {"tool": str, "arguments": dict}
    """
    action = analytical_action(user_question)
    if action is not None:
        return action
    if is_dataset_overview(user_question):
        return {"tool": "dataset_overview", "arguments": {}}

    history_text = _format_history(history or [])

    prompt = f"""{PLANNER_INSTRUCTIONS}

{TOOLS_DESCRIPTION}

Dataset profile:
{json.dumps(dataset_profile, indent=2)}

Conversation so far:
{history_text}

New user question: "{user_question}"

Which tool should be called next? Respond with ONLY the JSON object.
"""

    reply = ask_llm(prompt, temperature=0)
    decision = _extract_json(reply)

    if not isinstance(decision, dict) or "tool" not in decision:
        raise PlannerResponseError("Planner response did not include a tool decision.")

    supported_tools = {
        "profile_dataset", "analyze_dataset", "create_chart", "chat", "query_dataset",
        "clarify", "dataset_overview", "advanced_analysis", "analyze_relationships",
        "analyze_drivers", "dataset_insights", "unsupported_analysis",
    }
    if not isinstance(decision["tool"], str) or decision["tool"] not in supported_tools:
        raise PlannerResponseError("Planner response selected an unsupported tool.")

    decision.setdefault("arguments", {})
    if not isinstance(decision["arguments"], dict):
        raise PlannerResponseError("Planner arguments must be an object.")

    return decision


def explain_result(user_question: str, tool_name: str, tool_result, history: list | None = None) -> str:
    """
    Ask the LLM to explain a tool's raw result in plain, natural language,
    directly answering the user's question, taking the conversation history
    into account so follow-up questions make sense in context.
    """
    history_text = _format_history(history or [])

    prompt = f"""A tool has already computed the exact result below for the
user's latest question. Answer the question using only this result.

- Answer exactly what was asked - do not summarize the whole dataset when one
  figure was requested.
- Use the conversation so far to interpret follow-ups ("what about X instead").
- If the result does not contain the figure needed (for example a total or a
  grouped breakdown that was not computed), say that it isn't available from
  the current analysis and suggest a question or chart that would show it.
- Keep it brief: usually 1-4 sentences, or a short "- " list.

Conversation so far:
{history_text}

User question: "{user_question}"

Tool used: {tool_name}
Tool result:
{json.dumps(tool_result, indent=2, default=str)}

Answer:"""

    return clean_response(ask_llm(prompt, system=ANALYST_STYLE))


def generate_insights(profile: dict, analysis: dict) -> str:
    """
    Look at the dataset's profile and full statistical analysis, and
    proactively give a natural, human-sounding first impression - the
    way a real analyst would open a conversation after glancing at a
    new file: first describing what it is, then reacting to what
    stands out.
    """
    prompt = f"""Write a brief initial overview of a dataset that was just
uploaded, based only on the profile and statistics below.

Structure:
1. One sentence stating the size (rows and columns) and what the dataset
   appears to record, inferred from the column names.
2. A "- " list with one line per column: "<column name>: <what it holds> (<type>)",
   where <type> is one of: number, category, date, text, identifier.
3. A "Key observations:" line followed by 2-3 "- " items. Each item is ONE
   short sentence about ONE fact and cites the figure it is based on.
   Prioritize: data quality issues (missing values, duplicates), then the
   range of a key numeric measure or the most frequent value of a category.

Rules:
- Never mention internal field names from the JSON (such as pandas_dtype,
  detected_type, columns_profile) or how values are stored in memory.
- Do not report statistics for identifier columns (IDs, order numbers).
- Percentages only when directly calculable from the counts given; show them
  to at most 1 decimal place.

Dataset profile:
{json.dumps(profile, indent=2)}

Full statistics:
{json.dumps(analysis, indent=2, default=str)}

Overview:"""

    return clean_response(ask_llm(prompt, system=ANALYST_STYLE))
