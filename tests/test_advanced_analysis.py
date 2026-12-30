"""Deterministic tests for the validated advanced-analysis runtime route."""

import numpy as np
import pandas as pd
import pytest

from backend import agent
from backend.session import new_chat
from tools.advanced_analysis import (
    execute_analysis,
    format_analysis_result,
    validate_analysis_plan,
)
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import (
    ColumnQualityEvidence,
    DatasetQualityEvidence,
    profile_dataset,
)
from tools.planner import PLANNER_INSTRUCTIONS, TOOLS_DESCRIPTION


@pytest.fixture
def frame():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-03", "2025-03-02", "2025-03-02", None]),
        "Group": ["A", "A", "B", "B", None, "A"],
        "Value": [1.0, 3.0, 5.0, 7.0, 100.0, np.nan],
        "Other": [2.0, 4.0, 10.0, 14.0, 20.0, 30.0],
        "Label": ["x", "x", "y", "y", "z", None],
    })


def chat_for(frame):
    chat = new_chat()
    chat.update(df=frame, profile=profile_dataset(frame), analysis=analyze_dataset(frame), dataset_name="fixture.csv")
    return chat


def ask_plan(frame, plan, monkeypatch, question="analyze this dataset"):
    monkeypatch.setattr(agent, "analytical_action", lambda _question: None)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: {"tool": "advanced_analysis", "arguments": plan})
    chat = chat_for(frame)
    reply = agent.answer_question(chat, question)
    return chat, reply["content"]


def test_numeric_and_categorical_distribution_matches_pandas(frame):
    plan = validate_analysis_plan({"operation": "distribution", "columns": ["Value", "Label"]}, frame)
    result = execute_analysis(frame, plan)
    numeric = result.details["columns"]["Value"]
    values = frame["Value"].dropna()
    assert numeric["n"] == len(values)
    assert numeric["mean"] == pytest.approx(values.mean())
    assert numeric["median"] == pytest.approx(values.median())
    assert sum(bin_["count"] for bin_ in numeric["histogram"]) == len(values)
    assert result.details["columns"]["Label"]["distinct"] == frame["Label"].nunique()
    assert "Value" in format_analysis_result(result)


def test_missing_patterns_reports_joint_patterns(frame):
    result = execute_analysis(frame, validate_analysis_plan({"operation": "missing_patterns"}, frame))
    assert result.details["rows_with_missing"] == 2
    assert result.details["complete_rows"] == 4
    assert result.details["columns"][0]["missing"] == 1
    patterns = {tuple(item["missing_columns"]): item["rows"] for item in result.details["patterns"]}
    assert patterns[("Group",)] == 1
    assert patterns[("Date", "Value", "Label")] == 1


def test_missing_pattern_ties_keep_first_seen_order_and_include_complete_rows():
    frame = pd.DataFrame({
        "first": [None, 1, None, 1],
        "second": [1, None, None, 1],
    })
    result = execute_analysis(frame, validate_analysis_plan({"operation": "missing_patterns"}, frame))

    assert result.details["patterns"] == [
        {"missing_columns": ["first"], "rows": 1},
        {"missing_columns": ["second"], "rows": 1},
        {"missing_columns": ["first", "second"], "rows": 1},
        {"missing_columns": [], "rows": 1},
    ]


def test_missing_patterns_handle_wide_frames():
    frame = pd.DataFrame({f"column_{index}": [None, index] for index in range(50)})
    result = execute_analysis(frame, validate_analysis_plan({"operation": "missing_patterns"}, frame))

    assert result.details["rows_with_missing"] == 1
    assert result.details["complete_rows"] == 1
    assert result.details["patterns"][0]["missing_columns"] == list(frame.columns)


def test_outlier_screen_uses_iqr_and_does_not_call_outlier_an_error(frame):
    result = execute_analysis(frame, validate_analysis_plan({"operation": "outliers", "columns": ["Value"]}, frame))
    finding = result.details["findings"][0]
    values = frame["Value"].dropna()
    q1, q3 = values.quantile([.25, .75])
    assert finding["lower_fence"] == pytest.approx(q1 - 1.5 * (q3 - q1))
    assert finding["upper_fence"] == pytest.approx(q3 + 1.5 * (q3 - q1))
    assert finding["outlier_count"] == int(((values < q1 - 1.5 * (q3 - q1)) | (values > q3 + 1.5 * (q3 - q1))).sum())
    assert "not confirmed data errors" in result.assumptions[0]


def test_pairwise_statistics_include_covariance_and_complete_case_n(frame):
    result = execute_analysis(frame, validate_analysis_plan({"operation": "relationship", "columns": ["Value", "Other"]}, frame))
    finding = result.details["pairs"][0]
    pairs = frame[["Value", "Other"]].dropna()
    assert finding["n"] == len(pairs)
    assert finding["pearson"] == pytest.approx(pairs.Value.corr(pairs.Other))
    assert finding["spearman"] == pytest.approx(pairs.Value.corr(pairs.Other, method="spearman"))
    assert finding["covariance_sample"] == pytest.approx(pairs.Value.cov(pairs.Other))


@pytest.mark.parametrize("operation", ["comparison", "segmentation", "ranking"])
def test_group_metrics_and_ranking_use_pandas_ground_truth(frame, operation):
    spec = {"operation": operation, "group_by": ["Group"],
            "metrics": [{"column": "Value", "aggregation": "mean"},
                        {"column": "Other", "aggregation": "sum"}]}
    if operation == "ranking":
            spec.update(top_n=2, direction="desc", rank_by="mean(Value)")
    result = execute_analysis(frame, validate_analysis_plan(spec, frame))
    expected = frame.dropna(subset=["Group"]).groupby("Group").agg({"Value": "mean", "Other": "sum"})
    rows = result.details["rows"]
    if operation == "ranking":
        # Ranking is by the first declared metric, Value mean.
        expected = frame.dropna(subset=["Group"]).groupby("Group")["Value"].mean().sort_values(ascending=False).head(2)
        assert [row["Group"] for row in rows] == list(expected.index)
        assert [row["mean(Value)"] for row in rows] == pytest.approx(expected.tolist())
    else:
        by_group = {row["Group"]: row for row in rows}
        assert by_group["A"]["mean(Value)"] == pytest.approx(expected.loc["A", "Value"])
        assert by_group["B"]["sum(Other)"] == pytest.approx(expected.loc["B", "Other"])
    assert result.details["groups_missing_keys_excluded"] == 1


def test_bottom_ranking_and_multi_metric_rank_key_are_explicit(frame):
    bottom = execute_analysis(frame, validate_analysis_plan({
        "operation": "ranking", "group_by": ["Group"],
        "metrics": [{"column": "Value", "aggregation": "mean"}],
        "top_n": 1, "direction": "asc",
    }, frame))
    expected_bottom = frame.dropna(subset=["Group"]).groupby("Group").Value.mean().sort_values().index[0]
    assert bottom.details["rows"][0]["Group"] == expected_bottom

    multi = validate_analysis_plan({
        "operation": "ranking", "group_by": ["Group"],
        "metrics": [{"column": "Value", "aggregation": "mean"},
                    {"column": "Other", "aggregation": "sum"}],
        "top_n": 1, "direction": "desc", "rank_by": "sum(Other)",
    }, frame)
    ranked = execute_analysis(frame, multi)
    expected = frame.dropna(subset=["Group"]).groupby("Group").Other.sum().sort_values(ascending=False).index[0]
    assert ranked.details["rows"][0]["Group"] == expected


def test_time_series_checks_duplicate_irregular_and_missing_periods(frame):
    spec = {"operation": "time_series", "date_column": "Date", "frequency": "month",
            "metrics": [{"column": "Value", "aggregation": "mean"}]}
    result = execute_analysis(frame, validate_analysis_plan(spec, frame))
    finding = result.details["findings"][0]
    expected = frame.assign(period=frame.Date.dt.to_period("M")).dropna(subset=["period", "Value"]).groupby("period").Value.mean()
    assert [item["value"] for item in finding["values"] if item["value"] is not None] == pytest.approx(expected.tolist())
    assert result.details["duplicate_timestamps"] == 4
    assert result.details["invalid_dates"] == 0
    assert result.details["irregular_intervals"] == 1
    assert result.details["missing_periods"] == 1


def test_trend_computes_a_descriptive_slope_only(frame):
    result = execute_analysis(frame, validate_analysis_plan({
        "operation": "trend", "date_column": "Date", "frequency": "month",
        "metrics": [{"column": "Value", "aggregation": "mean"}],
    }, frame))
    assert result.details["findings"][0]["slope_per_period"] is not None
    assert "slope per period" in format_analysis_result(result)


def test_period_over_period_changes_match_pandas_and_skip_missing_buckets():
    frame = pd.DataFrame({"Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
                         "Amount": [10.0, 15.0, 12.0]})
    plan = validate_analysis_plan({"operation": "trend", "date_column": "Date", "frequency": "day",
                                   "metrics": [{"column": "Amount", "aggregation": "sum"}]}, frame)
    result = execute_analysis(frame, plan)
    changes = result.details["findings"][0]["period_changes"]
    expected = frame.set_index("Date").Amount.resample("D").sum().diff().dropna()
    assert [item["change"] for item in changes] == pytest.approx(expected.tolist())
    assert [item["percentage_change"] for item in changes] == pytest.approx([50.0, -20.0])
    assert result.details["findings"][0]["largest_increase"]["change"] == 5.0
    assert result.details["findings"][0]["largest_decrease"]["change"] == -3.0

    irregular = pd.DataFrame({"Date": pd.to_datetime(["2025-01-01", "2025-01-03"]), "Amount": [10.0, 20.0]})
    gap_plan = validate_analysis_plan({"operation": "time_series", "date_column": "Date", "frequency": "day",
                                       "metrics": [{"column": "Amount", "aggregation": "sum"}]}, irregular)
    gap_result = execute_analysis(irregular, gap_plan)
    assert gap_result.details["findings"][0]["period_changes"] == []
    assert gap_result.details["missing_periods"] == 1


def test_empty_and_constant_columns_return_explicit_unavailable_statistics():
    empty = pd.DataFrame({"Value": pd.Series(dtype="float64"), "Label": pd.Series(dtype="string")})
    result = execute_analysis(empty, validate_analysis_plan({"operation": "distribution", "columns": ["Value"]}, empty))
    assert result.details["columns"]["Value"]["n"] == 0
    assert result.details["columns"]["Value"]["mean"] is None

    constant = pd.DataFrame({"A": [4.0] * 8, "B": [2.0] * 8})
    relationship = execute_analysis(constant, validate_analysis_plan(
        {"operation": "relationship", "columns": ["A", "B"]}, constant))
    assert relationship.details["pairs"][0]["pearson"] is None
    assert "constant" in relationship.details["pairs"][0]["unavailable_reason"]


def test_mixed_numeric_values_are_counted_as_invalid_not_missing():
    mixed = pd.DataFrame({"Amount": pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, "bad", None], dtype="object")})
    result = execute_analysis(mixed, validate_analysis_plan(
        {"operation": "distribution", "columns": ["Amount"]}, mixed))
    evidence = result.details["columns"]["Amount"]
    assert evidence["n"] == 10
    assert evidence["missing"] == 1
    assert evidence["invalid"] == 1
    assert evidence["mean"] == pytest.approx(55)


def test_source_quality_keeps_ingestion_invalids_distinct_from_missing_cells():
    frame = pd.DataFrame({"Amount": [10.0, 20.0, np.nan]})
    quality = DatasetQualityEvidence(
        original_row_count=3, valid_data_rows=3, completely_empty_rows=0,
        repeated_header_rows=0,
        columns=(ColumnQualityEvidence("Amount", missing_values=1, invalid_numeric_values=1),),
    )
    plan = validate_analysis_plan({"operation": "distribution", "columns": ["Amount"]}, frame)
    result = execute_analysis(frame, plan, quality)
    assert result.details["columns"]["Amount"]["missing"] == 1
    assert result.source_quality == ({"column": "Amount", "missing": 1,
                                      "invalid_numeric": 1, "invalid_date": 0},)
    assert "1 genuinely missing cells, 1 invalid numeric cells" in format_analysis_result(result)


def test_large_numeric_distribution_is_deterministic():
    large = pd.DataFrame({"Value": np.arange(50_000, dtype=float)})
    plan = validate_analysis_plan({"operation": "distribution", "columns": ["Value"]}, large)
    first = execute_analysis(large, plan)
    second = execute_analysis(large, plan)
    assert first.details == second.details
    assert first.details["columns"]["Value"]["n"] == 50_000
    assert sum(item["count"] for item in first.details["columns"]["Value"]["histogram"]) == 50_000


def test_filters_are_applied_and_context_is_preserved(frame):
    spec = {"operation": "distribution", "columns": ["Value"],
            "filters": [{"column": "Group", "op": "eq", "value": "A"}]}
    result = execute_analysis(frame, validate_analysis_plan(spec, frame))
    expected = frame.loc[frame.Group.eq("A"), "Value"].dropna()
    assert result.rows_input == len(frame)
    assert result.rows_after_filters == int(frame.Group.eq("A").sum())
    assert result.details["columns"]["Value"]["mean"] == pytest.approx(expected.mean())
    assert "Filters applied: Group eq A" in format_analysis_result(result)


@pytest.mark.parametrize("spec", [
    {"operation": "wat"},
    {"operation": "distribution", "columns": ["absent"]},
    {"operation": "relationship", "columns": ["Value"]},
    {"operation": "ranking", "group_by": ["Group"], "metrics": [{"column": "Value", "aggregation": "sum"}]},
    {"operation": "trend", "date_column": "Date", "metrics": [{"column": "Value", "aggregation": "sum"}]},
    {"operation": "outliers", "columns": ["Label"]},
    {"operation": "comparison", "group_by": ["Group"], "metrics": [{"column": "Label", "aggregation": "sum"}]},
    {"operation": "ranking", "group_by": ["Group"], "metrics": [{"column": "Value", "aggregation": "sum"}, {"column": "Other", "aggregation": "sum"}], "top_n": 2},
    {"operation": "distribution", "columns": ["Value"], "group_by": ["Group"]},
])
def test_invalid_plans_are_rejected(frame, spec):
    with pytest.raises(ValueError):
        validate_analysis_plan(spec, frame)


def test_agent_runtime_uses_validated_plan_and_returns_grounded_values(frame, monkeypatch):
    chat, text = ask_plan(frame, {"operation": "relationship", "columns": ["Value", "Other"]}, monkeypatch,
                          question="What is the relationship between Value and Other?")
    pairs = frame[["Value", "Other"]].dropna()
    assert "Pearson r=" in text
    assert f"{pairs.Value.corr(pairs.Other):,.4g}" in text
    assert chat["last_insight"].details["pairs"][0]["n"] == len(pairs)


def test_agent_rejects_bad_plan_without_running_analysis(frame, monkeypatch):
    chat, text = ask_plan(frame, {"operation": "ranking", "group_by": ["Group"],
                                  "metrics": [{"column": "Value", "aggregation": "sum"}]}, monkeypatch)
    assert "couldn't complete that analysis" in text
    assert chat.get("last_insight") is None


@pytest.mark.parametrize("question,operation", [
    ("What is the covariance between Value and Other?", "relationship"),
    ("Show missing data patterns and which columns are missing together", "missing_patterns"),
    ("Find outliers in Value", "outliers"),
])
def test_precedence_routes_overlapping_advanced_intents(question, operation, frame, monkeypatch):
    chat = chat_for(frame)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: pytest.fail("Deterministic advanced intent should bypass LLM"))
    reply = agent.answer_question(chat, question)
    assert chat["last_insight"].operation == operation
    assert "analyzed" in reply["content"] or "examined" in reply["content"]
    if operation == "relationship":
        assert "sample covariance=" in reply["content"]
    if operation == "missing_patterns":
        assert "Co-missing columns" in reply["content"]


def test_ordinary_relationship_keeps_existing_specialized_handler(frame, monkeypatch):
    chat = chat_for(frame)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: pytest.fail("Legacy explicit route should bypass LLM"))
    reply = agent.answer_question(chat, "What is the relationship between Value and Other?")
    assert isinstance(chat["last_insight"], dict)
    assert "Spearman rho=" in reply["content"]
    assert "sample covariance=" not in reply["content"]


def test_product_price_anomaly_keeps_existing_specialized_handler(frame, monkeypatch):
    chat = chat_for(frame)
    called = []

    def legacy_handler(*_args):
        called.append(True)
        return {"findings": ["specialized price result"], "evidence": []}

    monkeypatch.setattr(agent, "dataset_insights", legacy_handler)
    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: pytest.fail("Legacy explicit route should bypass LLM"))
    reply = agent.answer_question(chat, "Are there unusual product prices?")
    assert called
    assert "specialized price result" in reply["content"]


@pytest.mark.parametrize("bad", [[], {}, None, 7])
def test_malformed_operation_type_is_classified_as_validation_error(frame, bad):
    with pytest.raises(ValueError):
        validate_analysis_plan({"operation": bad}, frame)


@pytest.mark.parametrize("field,bad", [
    ("aggregation", []), ("aggregation", {}), ("aggregation", None), ("aggregation", 3),
    ("frequency", []), ("frequency", {}), ("frequency", 3),
    ("direction", []), ("direction", {}), ("direction", None), ("direction", 4),
    ("rank_by", []), ("rank_by", {}), ("rank_by", 5),
    ("filter_op", []), ("filter_op", {}), ("filter_op", None), ("filter_op", 5),
])
def test_malformed_enum_fields_are_classified_as_validation_errors(frame, field, bad):
    plan = {"operation": "comparison", "group_by": ["Group"],
            "metrics": [{"column": "Value", "aggregation": "sum"}]}
    if field == "aggregation":
        plan["metrics"][0][field] = bad
    elif field == "frequency":
        plan.update(operation="time_series", date_column="Date", frequency=bad)
    elif field == "direction":
        plan.update(operation="ranking", top_n=3, direction=bad)
    elif field == "rank_by":
        plan.update(operation="ranking", top_n=3, rank_by=bad)
    elif field == "filter_op":
        plan["filters"] = [{"column": "Value", "op": bad, "value": 1}]
    with pytest.raises(ValueError):
        validate_analysis_plan(plan, frame)


def test_planner_routing_policy_is_explicit_and_noncontradictory():
    assert "query_dataset: scalar/grouped aggregation" in PLANNER_INSTRUCTIONS
    assert "advanced_analysis relationship" in PLANNER_INSTRUCTIONS
    assert "advanced_analysis missing_patterns" in PLANNER_INSTRUCTIONS
    assert "advanced_analysis trend/time_series" in PLANNER_INSTRUCTIONS
    assert "unsupported requests" in PLANNER_INSTRUCTIONS
    assert "explicitly asks to visualize" in TOOLS_DESCRIPTION
    assert '"how strongly X relates to Y" across many variables' not in TOOLS_DESCRIPTION
