"""Deterministic English question benchmark definitions.

This corpus is an evaluation input, not a parser and not evidence that an LLM
understands a question. It provides repeatable natural-language prompts with a
reviewed target family for future live-provider scoring.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EnglishQuestionCase:
    id: str
    family: str
    style: str
    question: str
    expected_route: str
    context: str | None = None


# Tasks are stated as infinitive phrases so each style stays grammatical.
_FAMILIES = (
    ("overview", "dataset_overview", "describe what this dataset represents"),
    ("profile", "profile_dataset", "profile the columns, dimensions, and missing values"),
    ("descriptive_stats", "analyze_dataset", "summarize the numerical and categorical columns"),
    ("scalar_sum", "query_dataset", "calculate the total Revenue"),
    ("scalar_mean", "query_dataset", "calculate the average Revenue per transaction"),
    ("row_count", "query_dataset", "count the transaction records"),
    ("grouped_sum", "query_dataset", "total Revenue by Region"),
    ("multi_group", "query_dataset", "total Revenue by Region and Product"),
    ("filtered_aggregate", "query_dataset", "total Revenue for completed transactions in 2025"),
    ("row_selection", "query_dataset", "show Date and Revenue for completed transactions"),
    ("sort_rows", "query_dataset", "show the ten largest transactions by Revenue"),
    ("top_n", "query_dataset", "rank the top ten customers by total Revenue"),
    ("bottom_n", "advanced_analysis", "rank the five regions with the lowest average Revenue"),
    ("percentage", "query_dataset", "calculate the percentage of transactions marked Completed"),
    ("distribution", "advanced_analysis", "describe the distribution of Revenue"),
    ("missing_patterns", "advanced_analysis", "show which columns have missing values together"),
    ("duplicate_analysis", "profile_dataset", "check how many duplicate records are present"),
    ("outliers", "advanced_analysis", "screen Revenue for statistical outliers"),
    ("relationship", "analyze_relationships", "explain the relationship between Revenue and Quantity"),
    ("covariance", "advanced_analysis", "calculate covariance between Revenue and Quantity"),
    ("comparison", "advanced_analysis", "compare average Revenue across Regions"),
    ("segmentation", "advanced_analysis", "segment customers by Region and summarize Revenue"),
    ("multi_metric_ranking", "advanced_analysis", "rank Products by total Revenue and average Quantity"),
    ("trend", "advanced_analysis", "show the monthly Revenue trend"),
    ("time_series", "advanced_analysis", "aggregate Revenue weekly and identify missing periods"),
    ("price_anomaly", "dataset_insights", "distinguish unusual Price Each values within each Product"),
    ("revenue_contribution", "dataset_insights", "show which Products contribute most to estimated revenue"),
    ("bar_chart", "create_chart", "create a bar chart of Revenue by Region"),
    ("trend_chart", "create_chart", "plot monthly Revenue over time as a line chart"),
    ("relationship_chart", "create_chart", "draw a scatter plot of Revenue versus Quantity"),
    ("pie_chart", "create_chart", "visualize each Region's share of Revenue as a pie chart"),
    ("clarify_measure", "clarify", "calculate the total without specifying a measure"),
    ("unsupported_derived_metric", "clarify", "calculate profit margin when no cost or profit field is provided"),
    ("unsupported_forecast", "unsupported_analysis", "forecast next year's Revenue"),
    ("unsupported_causality", "unsupported_analysis", "prove that discounts caused Revenue to increase"),
    ("followup_group_change", "query_dataset", "show that same Revenue total grouped by Region instead", "Use prior Revenue total"),
    ("followup_filter_change", "query_dataset", "recalculate the previous total for completed transactions only", "Use prior Revenue total"),
    ("invalid_column", "clarify", "calculate the sum of a column named Imaginary Measure"),
    ("invalid_frequency", "clarify", "show Revenue by an unspecified time bucket"),
    ("compound_request", "clarify", "rank Products by Revenue and then inspect only those products for price anomalies"),
    ("pdf_report", "report_export_ui", "export the current analysis and its evidence to PDF"),
    ("docx_report", "report_export_ui", "export the current analysis and its evidence to a Word document"),
)

_STYLES = (
    ("formal", "Please {task}."),
    ("polite_question", "Could you {task}?"),
    ("business", "From a business perspective, {task}."),
    ("conversational", "I want to understand this better; can you {task}?"),
    ("short_command", "{task_sentence} please."),
    ("technical", "Using the available dataset, {task}."),
    ("informal", "Hey, can you {task}?"),
    ("contextual", "For the current dataset, {task}."),
    ("indirect", "I am trying to understand the data. It would help if you could {task}."),
    ("typo", "Pleaes {task}."),
)


def _build_cases() -> tuple[EnglishQuestionCase, ...]:
    cases = []
    for family in _FAMILIES:
        name, route, task, *context = family
        for index, (style, template) in enumerate(_STYLES, start=1):
            cases.append(EnglishQuestionCase(
                id=f"{name}-{index:02}",
                family=name,
                style=style,
                question=template.format(task=task, task_sentence=task[0].upper() + task[1:]),
                expected_route=route,
                context=context[0] if context else None,
            ))
    return tuple(cases)


CASES = _build_cases()
