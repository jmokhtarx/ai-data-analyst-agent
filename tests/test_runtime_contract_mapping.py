"""Pure boundary tests for the legacy planner to AR-01 contract adapter."""

import pytest

from tools import analytical_contracts as c
from tools.analytical_validation import ContractError
from tools.runtime_contract_mapping import (
    UnsupportedRuntimeMapping,
    map_runtime_plan,
    validate_runtime_result,
)

SCHEMA = c.DatasetSchema(
    "sales-v1",
    (
        c.ColumnSchema("Date", "datetime"),
        c.ColumnSchema("Region", "categorical"),
        c.ColumnSchema("Revenue", "numerical", "currency"),
    ),
)


def test_overview_runtime_mapping_is_validated():
    mapped = map_runtime_plan("dataset_overview", {}, SCHEMA, "sales-v1")
    assert mapped.intent.requests[0].operation == "overview"
    assert mapped.plan.steps[0].operation == "overview"
    assert mapped.plan.bindings[0].outputs[0].name == "overview"


def test_grouped_sum_preserves_filters_groups_alias_and_date_group():
    decision = {
        "filters": [{"column": "Date", "op": "between", "value": ["2025-01-01", "2025-01-31"]}],
        "group_by": ["Region"],
        "date_group": {"column": "Date", "frequency": "month"},
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "monthly_revenue"}],
    }
    mapped = map_runtime_plan("query_dataset", decision, SCHEMA, "sales-v1")
    request = mapped.intent.requests[0]
    params = mapped.plan.steps[0].parameters
    assert request.operation == "aggregate"
    assert request.group_by == ("Region", "Date")
    assert request.filters[0].value == ("2025-01-01", "2025-01-31")
    assert params.group_by == ("Region",)
    assert params.metrics[0].alias == "monthly_revenue"
    assert params.date_group == c.DateGroup("Date", "month")
    assert mapped.plan.bindings[0].outputs[0].name == "grouped_values"


def test_ranked_grouped_sum_preserves_sort_and_limit():
    mapped = map_runtime_plan("query_dataset", {
        "group_by": ["Region"],
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "revenue"}],
        "sort": {"column": "revenue", "direction": "asc"},
        "limit": 5,
    }, SCHEMA, "sales-v1")
    assert mapped.intent.requests[0].operation == "ranking"
    assert mapped.plan.steps[1].parameters == c.RankParams("revenue", "asc", 5)
    assert mapped.plan.bindings[0].outputs[0].name == "ranked_values"


def test_scalar_aggregation_has_scalar_output_and_value_reference():
    mapped = map_runtime_plan("query_dataset", {
        "filters": [{"column": "Region", "op": "eq", "value": "North"}],
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total_revenue"}],
    }, SCHEMA, "sales-v1")
    assert mapped.intent.requests[0].outputs[0].name == "scalar"
    assert mapped.plan.bindings[0].outputs[0].source.kind == "scalar"
    assert mapped.plan.bindings[0].outputs[0].source.output_name == "value"


def test_multiple_metrics_have_explicit_table_output():
    mapped = map_runtime_plan("query_dataset", {
        "group_by": ["Region"],
        "aggregations": [
            {"op": "sum", "column": "Revenue", "alias": "total"},
            {"op": "mean", "column": "Revenue", "alias": "average"},
        ],
    }, SCHEMA, "sales-v1")
    assert mapped.intent.requests[0].outputs[0].name == "grouped_values"
    assert [metric.name for metric in mapped.intent.requests[0].metrics] == ["total", "average"]
    assert [metric.alias for metric in mapped.plan.steps[0].parameters.metrics] == ["total", "average"]


def test_multiple_scalar_metrics_use_aggregate_table_output():
    mapped = map_runtime_plan("query_dataset", {
        "aggregations": [
            {"op": "sum", "column": "Revenue", "alias": "total"},
            {"op": "mean", "column": "Revenue", "alias": "average"},
        ],
    }, SCHEMA, "sales-v1")
    assert mapped.intent.requests[0].outputs[0].name == "aggregate_values"
    assert mapped.plan.bindings[0].outputs[0].source.kind == "table"


def test_scalar_runtime_evidence_is_validated():
    mapped = map_runtime_plan("query_dataset", {
        "aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}],
    }, SCHEMA, "sales-v1")
    result = validate_runtime_result(mapped, c.ScalarEvidence("total", 35))
    assert result.evidence[0].payload.value == 35
    with pytest.raises(ContractError, match="does not match"):
        validate_runtime_result(mapped, c.ScalarEvidence("wrong_metric", 35))


def test_scalar_row_count_has_a_dedicated_expression():
    mapped = map_runtime_plan("query_dataset", {
        "aggregations": [{"op": "count", "alias": "record_count"}],
    }, SCHEMA, "sales-v1")
    assert mapped.intent.requests[0].metric.expression == c.RowCountExpression()
    result = validate_runtime_result(mapped, c.ScalarEvidence("record_count", 3))
    assert result.evidence[0].payload.value == 3


def test_multiple_metric_runtime_table_evidence_is_validated():
    mapped = map_runtime_plan("query_dataset", {
        "aggregations": [
            {"op": "sum", "column": "Revenue", "alias": "total"},
            {"op": "mean", "column": "Revenue", "alias": "average"},
        ],
    }, SCHEMA, "sales-v1")
    payload = c.TableEvidence(("total", "average"), ((35, 11.6666666667),))
    result = validate_runtime_result(mapped, payload)
    assert result.evidence[0].payload.columns == ("total", "average")
    with pytest.raises(ContractError, match="columns do not match"):
        validate_runtime_result(mapped, c.TableEvidence(("average", "total"), ((11.7, 35),)))


def test_selected_row_evidence_is_validated():
    mapped = map_runtime_plan("query_dataset", {"select": ["Region", "Revenue"]}, SCHEMA, "sales-v1")
    result = validate_runtime_result(mapped, c.TableEvidence(("Region", "Revenue"), (("North", 10),)))
    assert result.evidence[0].payload.rows == (("North", 10),)


def test_row_selection_preserves_projection_filters_sort_and_limit():
    mapped = map_runtime_plan("query_dataset", {
        "select": ["Region", "Revenue"],
        "filters": [{"column": "Revenue", "op": "gte", "value": 10}],
        "sort": {"column": "Revenue", "direction": "asc"},
        "limit": 4,
    }, SCHEMA, "sales-v1")
    request = mapped.intent.requests[0]
    params = mapped.plan.steps[0].parameters
    assert request.operation == "selection"
    assert request.outputs[0].name == "selected_rows"
    assert params.columns == ("Region", "Revenue")
    assert params.filters == request.filters
    assert (params.sort_column, params.direction, params.limit) == ("Revenue", "asc", 4)


def test_row_selection_with_unknown_column_fails_validation():
    with pytest.raises(ContractError, match="Unknown column"):
        map_runtime_plan("query_dataset", {"select": ["Missing"]}, SCHEMA, "sales-v1")


def test_non_sum_metric_is_rejected_without_reinterpretation():
    mapped = map_runtime_plan("query_dataset", {
        "group_by": ["Region"],
        "aggregations": [{"op": "mean", "column": "Revenue"}],
    }, SCHEMA, "sales-v1")
    assert mapped.plan.steps[0].parameters.metrics[0].op == "mean"


def test_ranked_multiple_metrics_remain_unsupported():
    with pytest.raises(UnsupportedRuntimeMapping, match="one grouped sum"):
        map_runtime_plan("query_dataset", {
            "group_by": ["Region"],
            "aggregations": [
                {"op": "sum", "column": "Revenue", "alias": "total"},
                {"op": "mean", "column": "Revenue", "alias": "average"},
            ],
            "sort": {"column": "total", "direction": "desc"}, "limit": 2,
        }, SCHEMA, "sales-v1")


def test_unknown_columns_fail_contract_validation():
    with pytest.raises(ContractError, match="Unknown column"):
        map_runtime_plan("query_dataset", {
            "group_by": ["Missing"],
            "aggregations": [{"op": "sum", "column": "Revenue"}],
        }, SCHEMA, "sales-v1")


@pytest.mark.parametrize("tool", ["create_chart", "chat", "analyze_relationships", "dataset_insights"])
def test_non_mappable_tools_are_rejected(tool):
    with pytest.raises(UnsupportedRuntimeMapping, match="no faithful AR-01 mapping"):
        map_runtime_plan(tool, {}, SCHEMA, "sales-v1")


def test_dataset_snapshot_mismatch_is_rejected():
    with pytest.raises(ValueError, match="does not match"):
        map_runtime_plan("dataset_overview", {}, SCHEMA, "other-dataset")
