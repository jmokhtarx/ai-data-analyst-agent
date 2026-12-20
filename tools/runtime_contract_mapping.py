"""Map a safe subset of legacy planner decisions to AR-01 contracts.

This module is a pure boundary adapter. It does not execute queries or alter the
legacy planner/agent flow. Unsupported shapes are rejected rather than
approximated with a different contract operation.
"""

from dataclasses import dataclass

from tools import analytical_contracts as c
from tools.analytical_validation import validate_intent, validate_plan


class UnsupportedRuntimeMapping(ValueError):
    """The legacy operation has no faithful representation in AR-01 contracts."""


@dataclass(frozen=True)
class RuntimeContractMapping:
    intent: c.AnalyticalIntent
    plan: c.AnalyticalPlan
    schema: c.DatasetSchema


def schema_from_profile(dataset_id: str, profile: dict) -> c.DatasetSchema:
    """Build the validator's read-only column schema from the live dataset profile."""
    columns = tuple(c.ColumnSchema(item["name"], item["detected_type"], item.get("unit_id"))
                    for item in profile["columns_profile"])
    return c.DatasetSchema(dataset_id, columns)


_POLICY = c.ValidationPolicy("exclude", "exclude", "exclude")
_EMPTY_ARGS_TO_OVERVIEW = {"dataset_overview", "profile_dataset"}


def map_runtime_plan(tool: str, arguments: dict, schema: c.DatasetSchema,
                     dataset_id: str) -> RuntimeContractMapping:
    """Translate a faithfully representable legacy decision and validate it.

    Supported operations are dataset/profile overview, row selection, and numeric
    grouped or scalar aggregations. Multiple ungrouped metrics use a table output.
    Ranking remains limited to a single grouped sum with an explicit positive limit.
    """
    if not isinstance(arguments, dict):
        raise TypeError("Runtime planner arguments must be an object.")
    if schema.dataset_id != dataset_id:
        raise ValueError("Runtime dataset ID does not match the contract schema.")

    if tool in _EMPTY_ARGS_TO_OVERVIEW:
        if arguments:
            raise UnsupportedRuntimeMapping(f"{tool} arguments are not represented by the overview contract.")
        request = c.AnalyticalRequest(
            "R1", "overview", "ready", outputs=(c.OutputRequest("overview"),)
        )
        step = c.AnalyticalStep("S1", "R1", "overview", c.DatasetRef(dataset_id), c.OverviewParams())
        source = c.StepOutputRef("S1", "analysis", "analysis")
        plan = c.AnalyticalPlan(dataset_id, (step,),
                                (c.RequestBinding("R1", (c.OutputBinding("overview", source),)),))
        intent = c.AnalyticalIntent("ready", (request,))
        return _validated(intent, plan, schema)

    if tool != "query_dataset":
        raise UnsupportedRuntimeMapping(f"Runtime tool {tool!r} has no faithful AR-01 mapping.")
    if "select" in arguments:
        return _map_selection(arguments, schema, dataset_id)
    return _map_aggregation(arguments, schema, dataset_id)


def _map_selection(arguments: dict, schema: c.DatasetSchema,
                    dataset_id: str) -> RuntimeContractMapping:
    allowed = {"filters", "select", "sort", "limit"}
    if set(arguments) - allowed:
        raise UnsupportedRuntimeMapping("Selection cannot be combined with grouping or aggregations.")
    columns = arguments.get("select")
    filters = arguments.get("filters", [])
    sort = arguments.get("sort")
    limit = arguments.get("limit")
    if not isinstance(columns, list) or not columns or not isinstance(filters, list):
        raise ValueError("Selection requires a nonempty column list and a filter list.")
    contract_filters = tuple(_filter(item) for item in filters)
    sort_column, direction = None, None
    if sort is not None:
        if not isinstance(sort, dict) or set(sort) - {"column", "direction"}:
            raise ValueError("Selection sort must contain a column and direction.")
        sort_column = sort.get("column")
        direction = sort.get("direction", "desc")
    request = c.AnalyticalRequest(
        "R1", "selection", "ready", columns=tuple(columns), filters=contract_filters,
        limit=limit, direction=direction, sort_by=sort_column,
        outputs=(c.OutputRequest("selected_rows"),),
    )
    params = c.SelectParams(tuple(columns), contract_filters, sort_column, direction, limit)
    step = c.AnalyticalStep("S1", "R1", "select", c.DatasetRef(dataset_id), params)
    source = c.StepOutputRef("S1", "rows", "table")
    plan = c.AnalyticalPlan(dataset_id, (step,),
                            (c.RequestBinding("R1", (c.OutputBinding("selected_rows", source),)),))
    return _validated(c.AnalyticalIntent("ready", (request,)), plan, schema)


def _map_aggregation(arguments: dict, schema: c.DatasetSchema,
                     dataset_id: str) -> RuntimeContractMapping:
    allowed = {"filters", "group_by", "aggregations", "date_group", "sort", "limit"}
    if set(arguments) - allowed:
        if "select" in arguments:
            raise UnsupportedRuntimeMapping("Row selection has no matching AR-01 requested output.")
        raise UnsupportedRuntimeMapping("Query fields cannot all be represented by the AR-01 plan contract.")
    groups = arguments.get("group_by", [])
    metrics = arguments.get("aggregations", [])
    filters = arguments.get("filters", [])
    date_group = arguments.get("date_group")
    sort = arguments.get("sort")
    limit = arguments.get("limit")
    if not isinstance(groups, list):
        raise TypeError("Query grouping columns must be a list.")
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("Aggregation list must be nonempty.")
    if not isinstance(filters, list):
        raise TypeError("Query filters must be a list.")
    schema_columns = {column.name: column for column in schema.columns}
    aggregations = []
    definitions = []
    for metric in metrics:
        if not isinstance(metric, dict) or metric.get("op") not in {
            "sum", "mean", "median", "min", "max", "std", "count", "distinct_count",
        }:
            raise UnsupportedRuntimeMapping("Only column-based numeric aggregations have a faithful contract mapping.")
        if set(metric) - {"op", "column", "alias"}:
            raise UnsupportedRuntimeMapping("Aggregation fields cannot all be represented by the AR-01 plan contract.")
        column = metric.get("column")
        if column is None:
            if metric["op"] != "count":
                raise UnsupportedRuntimeMapping("Only row count can omit its source column.")
            expression = c.RowCountExpression()
            default_alias = "count(rows)"
        else:
            if not isinstance(column, str) or column not in schema_columns or schema_columns[column].kind != "numerical":
                raise UnsupportedRuntimeMapping(
                    "Column metrics must be numeric; categorical percentage and counts are not mapped."
                )
            expression = c.ColumnExpression(column)
            default_alias = f"{metric['op']}({column})"
        alias = metric.get("alias") or default_alias
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("Aggregation alias must be a nonempty string.")
        aggregations.append(c.Aggregation(metric["op"], column, alias))
        definitions.append(c.MetricDefinition(alias, expression))

    contract_filters = tuple(_filter(item) for item in filters)
    effective_groups = list(groups)
    contract_date_group = None
    if date_group is not None:
        if (not isinstance(date_group, dict) or set(date_group) != {"column", "frequency"}
                or not isinstance(date_group["column"], str)):
            raise ValueError("Date grouping requires a column and frequency.")
        contract_date_group = c.DateGroup(date_group["column"], date_group["frequency"])
        if date_group["column"] not in effective_groups:
            effective_groups.append(date_group["column"])
    scalar = not effective_groups and len(metrics) == 1
    ranked = sort is not None or limit is not None
    if ranked:
        if (len(metrics) != 1 or aggregations[0].op != "sum"
                or not isinstance(sort, dict) or set(sort) - {"column", "direction"}
                or sort.get("column") != aggregations[0].alias or sort.get("direction", "desc") not in ("asc", "desc")
                or type(limit) is not int or limit < 1):
            raise UnsupportedRuntimeMapping(
                "Ranking maps only for one grouped sum sorted by its alias with an explicit positive limit."
            )
        output_name = "ranked_values"
        request = c.AnalyticalRequest(
            "R1", "ranking", "ready", metric=definitions[0],
            filters=contract_filters, group_by=tuple(effective_groups), limit=limit,
            direction=sort.get("direction", "desc"), outputs=(c.OutputRequest(output_name),),
        )
    else:
        output_name = "scalar" if scalar else "grouped_values" if effective_groups else "aggregate_values"
        request_metrics = (definitions[0],) if len(definitions) == 1 else tuple(definitions)
        request = c.AnalyticalRequest(
            "R1", "aggregate", "ready",
            metric=request_metrics[0] if len(request_metrics) == 1 else None,
            metrics=() if len(request_metrics) == 1 else request_metrics,
            filters=contract_filters, group_by=tuple(effective_groups),
            outputs=(c.OutputRequest(output_name),),
        )

    aggregate = c.AnalyticalStep(
        "S1", "R1", "aggregate", c.DatasetRef(dataset_id),
        c.AggregateParams(tuple(groups), tuple(aggregations), contract_filters, contract_date_group), _POLICY,
    )
    if ranked:
        rank = c.AnalyticalStep(
            "S2", "R1", "rank", c.StepOutputRef("S1", "rows", "table"),
            c.RankParams(aggregations[0].alias, sort.get("direction", "desc"), limit),
        )
        steps = (aggregate, rank)
        source = c.StepOutputRef("S2", "rows", "table")
    else:
        steps = (aggregate,)
        source = c.StepOutputRef("S1", "value", "scalar") if scalar else c.StepOutputRef("S1", "rows", "table")
    plan = c.AnalyticalPlan(
        dataset_id, steps,
        (c.RequestBinding("R1", (c.OutputBinding(output_name, source),)),),
    )
    intent = c.AnalyticalIntent("ready", (request,))
    return _validated(intent, plan, schema)


def _filter(value: dict) -> c.Filter:
    if not isinstance(value, dict) or set(value) - {"column", "op", "value"}:
        raise ValueError("Runtime filter must contain only column, op and value.")
    operator = value.get("op")
    filter_value = value.get("value")
    if operator == "between" and isinstance(filter_value, list):
        filter_value = tuple(filter_value)
    return c.Filter(value.get("column"), operator, filter_value)


def _validated(intent: c.AnalyticalIntent, plan: c.AnalyticalPlan,
               schema: c.DatasetSchema) -> RuntimeContractMapping:
    validate_intent(intent, schema)
    validate_plan(plan, intent, schema)
    return RuntimeContractMapping(intent, plan, schema)


def validate_runtime_result(mapping: RuntimeContractMapping, payload: c.EvidencePayload) -> c.AnalysisResult:
    """Bind one runtime evidence payload to its mapped plan and validate it."""
    plan, intent = mapping.plan, mapping.intent
    validate_plan(plan, intent, mapping.schema)
    evidence_step = plan.bindings[0].outputs[0].source.step_id
    evidence_id = f"{evidence_step}:runtime"
    evidence = c.Evidence(evidence_id, evidence_step, payload)
    outcomes = tuple(c.StepOutcome(step.id, step.request_id, step.operation, "complete",
                                   (evidence_id,) if step.id == evidence_step else ())
                     for step in plan.steps)
    outputs = tuple(c.RequestOutputOutcome(binding.request_id, output.name, "complete", (evidence_id,))
                    for binding in plan.bindings for output in binding.outputs)
    result = c.AnalysisResult("complete", outcomes, outputs, (evidence,), (), (), (), ())
    from tools.analytical_validation import validate_result

    validate_result(result, intent, plan)
    return result


def query_result_evidence(mapping: RuntimeContractMapping, result: dict) -> c.EvidencePayload:
    """Convert a mapped query result without dropping or renaming output fields."""
    terminal = mapping.plan.steps[-1]
    aggregate = terminal.parameters if isinstance(terminal.parameters, c.AggregateParams) else (
        mapping.plan.steps[-2].parameters if len(mapping.plan.steps) > 1 else None
    )
    if terminal.operation == "select" and isinstance(terminal.parameters, c.SelectParams):
        columns = terminal.parameters.columns
        rows = result.get("rows")
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) or set(row) != set(columns) for row in rows
        ):
            raise ValueError("Runtime selection result columns do not match the validated plan.")
        return c.TableEvidence(columns, tuple(tuple(row[column] for column in columns) for row in rows))
    if not isinstance(aggregate, c.AggregateParams):
        raise TypeError("Mapped query has no aggregate or selection output contract.")
    groups = list(aggregate.group_by)
    if aggregate.date_group and aggregate.date_group.column not in groups:
        groups.append(aggregate.date_group.column)
    columns = (*groups, *(metric.alias for metric in aggregate.metrics))
    rows = result.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) or set(row) != set(columns) for row in rows):
        raise ValueError("Runtime query result columns do not match the validated plan.")
    if mapping.intent.requests[0].outputs[0].name == "scalar":
        metric_name = aggregate.metrics[0].alias
        value = rows[0][metric_name] if rows else None
        return c.ScalarEvidence(metric_name, value,
                                "No matching records or valid values" if value is None else None)
    return c.TableEvidence(columns, tuple(tuple(row[column] for column in columns) for row in rows))
