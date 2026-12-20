"""Explicit AR-01 contract validation and strict JSON conversion. No execution."""

import json
import math
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import date, datetime
from typing import Any

from tools import analytical_contracts as c


class ContractError(ValueError):
    """A contract violates an analytical invariant."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _name(value: str, label: str) -> None:
    _check(isinstance(value, str) and bool(value.strip()), f"{label} must be a nonempty string")


def _unique(values, label: str) -> None:
    values = tuple(values)
    _check(len(values) == len(set(values)), f"Duplicate {label}")


def _count(value, label: str, *, optional: bool = False) -> None:
    _check((optional and value is None) or (type(value) is int and value >= 0), f"Invalid {label}")


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _scalar(value) -> None:
    _check(value is None or type(value) in (str, int, float, bool), "Expected JSON scalar")
    if type(value) is float:
        _check(math.isfinite(value), "Nonfinite scalar")


def _policy(policy: c.ValidationPolicy | None) -> None:
    _check(isinstance(policy, c.ValidationPolicy), "Numeric operation requires a validation policy")
    _check(all(v in ("exclude", "reject") for v in
               (policy.missing, policy.invalid_numeric, policy.nonfinite)), "Invalid numeric policy")


def _schema(schema: c.DatasetSchema) -> dict[str, c.ColumnSchema]:
    _check(isinstance(schema, c.DatasetSchema), "Expected DatasetSchema")
    _name(schema.dataset_id, "Dataset ID")
    for col in schema.columns:
        _check(isinstance(col, c.ColumnSchema), "Invalid column schema")
        _name(col.name, "Column name")
        _check(col.kind in ("numerical", "categorical", "datetime", "text", "unknown"), "Invalid column kind")
        if col.unit_id is not None:
            _name(col.unit_id, "Unit ID")
    _unique((col.name for col in schema.columns), "schema columns")
    columns = {col.name: col for col in schema.columns}
    expressions = []
    for binding in schema.metric_units:
        _check(isinstance(binding, c.MetricUnitBinding), "Invalid metric unit binding")
        _expression(binding.expression, columns)
        _name(binding.unit_id, "Metric unit ID")
        if isinstance(binding.expression, c.ColumnExpression):
            declared = columns[binding.expression.column].unit_id
            _check(declared is None or declared == binding.unit_id, "Conflicting column unit binding")
        expressions.append(binding.expression)
    _unique(expressions, "metric unit bindings")
    return columns


def _column(name: str, columns: dict[str, c.ColumnSchema] | None) -> None:
    _name(name, "Column")
    if columns is not None:
        _check(name in columns, f"Unknown column {name!r}")


def _expression(expr: c.MetricExpression, columns: dict[str, c.ColumnSchema] | None) -> None:
    if isinstance(expr, c.ColumnExpression):
        _column(expr.column, columns)
    elif isinstance(expr, c.RowCountExpression):
        return
    else:
        _check(isinstance(expr, c.MultiplyExpression), "Invalid metric expression")
        _check(isinstance(expr.left, c.ColumnExpression) and isinstance(expr.right, c.ColumnExpression),
               "Multiplication requires two column references")
        _expression(expr.left, columns)
        _expression(expr.right, columns)
        if columns is not None:
            _numeric(expr.left.column, columns)
            _numeric(expr.right.column, columns)


def _numeric(name: str, columns: dict[str, c.ColumnSchema]) -> None:
    _column(name, columns)
    _check(columns[name].kind == "numerical", f"Column {name!r} must be numerical")


def _metric(metric: c.MetricDefinition, columns: dict[str, c.ColumnSchema] | None) -> None:
    _check(isinstance(metric, c.MetricDefinition), "Invalid metric definition")
    _name(metric.name, "Metric name")
    _expression(metric.expression, columns)
    if columns is not None and isinstance(metric.expression, c.ColumnExpression):
        _numeric(metric.expression.column, columns)


def _request_metrics(request: c.AnalyticalRequest) -> tuple[c.MetricDefinition, ...]:
    return request.metrics or ((request.metric,) if request.metric is not None else ())


def _filter(f: c.Filter, columns: dict[str, c.ColumnSchema] | None) -> None:
    _check(isinstance(f, c.Filter), "Invalid filter")
    _column(f.column, columns)
    _check(f.op in ("eq", "ne", "gt", "gte", "lt", "lte", "between", "is_missing", "not_missing"),
           "Invalid filter operator")
    if f.op in ("is_missing", "not_missing"):
        _check(f.value is None, "Missing-value filter cannot have a value")
        return
    values = f.value if f.op == "between" else (f.value,)
    _check(isinstance(values, tuple) and len(values) == (2 if f.op == "between" else 1),
           "Invalid filter values")
    for value in values:
        _scalar(value)
        _check(value is not None, "Filter requires a nonmissing value")
    if f.op in ("gt", "gte", "lt", "lte", "between"):
        if columns is not None:
            kind = columns[f.column].kind
            _check(kind in ("numerical", "datetime"), "Ordered filter requires a numeric or date column")
            if kind == "datetime":
                try:
                    parsed = [datetime.fromisoformat(v) for v in values if isinstance(v, str)]
                    _check(len(parsed) == len(values), "Date filter requires ISO values")
                except ValueError as exc:
                    raise ContractError("Date filter requires ISO values") from exc
                values = tuple(parsed)
            else:
                _check(all(_finite(v) for v in values), "Numeric filter requires finite values")
        if f.op == "between":
            try:
                _check(values[0] <= values[1], "Filter range is reversed")
            except TypeError as exc:
                raise ContractError("Incompatible filter range") from exc


_OUTPUTS = {
    "overview": {"overview"}, "aggregate": {"grouped_values", "aggregate_values", "scalar"},
    "ranking": {"ranked_values", "shares", "selected_share"}, "relationship": {"relationship"},
    "selection": {"selected_rows"},
    "price_anomalies": {"price_analysis"}, "insights": {"insights"},
}
_BASES = ("valid_categorized_records", "grouped_results", "selected_results", "earlier_result")


def validate_intent(intent: c.AnalyticalIntent, schema: c.DatasetSchema | None = None) -> None:
    """Validate request structure, dependencies and optional dataset references."""
    columns = _schema(schema) if schema is not None else None
    _check(isinstance(intent, c.AnalyticalIntent), "Expected AnalyticalIntent")
    _check(intent.status in ("ready", "needs_clarification", "unsupported"), "Invalid intent status")
    _check(all(isinstance(r, c.AnalyticalRequest) for r in intent.requests), "Invalid request")
    _unique((r.id for r in intent.requests), "request IDs")
    requests = {r.id: r for r in intent.requests}
    if intent.status == "ready":
        _check(bool(requests), "Ready intent requires requests")
    for r in intent.requests:
        _check(isinstance(r, c.AnalyticalRequest), "Invalid request")
        _name(r.id, "Request ID")
        _check(r.operation in _OUTPUTS, "Unknown request operation")
        _check(r.status in ("ready", "needs_clarification", "unsupported"), "Invalid request status")
        if intent.status == "ready":
            _check(r.status == "ready", "Ready intent contains unresolved request")
        if r.status != "ready":
            _check(bool(r.issues), "Unresolved request requires an issue")
        for name in (*r.columns, *r.group_by):
            _column(name, columns if r.status == "ready" else None)
        _unique(r.group_by, "group columns")
        _unique((metric.name for metric in r.metrics), "request metric names")
        _check(not (r.metric is not None and r.metrics), "Use metric or metrics, not both")
        if r.metric is not None:
            _metric(r.metric, columns if r.status == "ready" else None)
        for metric in r.metrics:
            _metric(metric, columns if r.status == "ready" else None)
        for f in r.filters:
            _filter(f, columns if r.status == "ready" else None)
        _unique((o.name for o in r.outputs), "requested outputs")
        for output in r.outputs:
            _check(output.name in _OUTPUTS[r.operation], "Output does not match request operation")
            if output.name in ("shares", "selected_share"):
                d = output.denominator
                _check(isinstance(d, c.DenominatorIntent) and d.basis in _BASES, "Share requires denominator")
                if d.basis == "earlier_result":
                    _check(d.request_id in r.depends_on and d.request_id in requests and d.output_name is not None,
                           "Earlier denominator must reference a declared dependency")
                    _check(any(o.name == d.output_name for o in requests[d.request_id].outputs),
                           "Unknown denominator output")
                else:
                    _check(d.request_id is None and d.output_name is None, "Unexpected denominator reference")
            else:
                _check(output.denominator is None, "Unexpected denominator")
        if r.status == "ready":
            _check(bool(r.outputs), "Ready request requires outputs")
            if r.operation in ("aggregate", "ranking"):
                _check(r.metric is not None or bool(r.metrics), "Request requires a metric")
            if r.operation == "ranking":
                _check(len(r.metrics) <= 1 and (r.metric is not None or len(r.metrics) == 1),
                       "Ranking requires exactly one metric")
            if r.operation == "ranking":
                _check(bool(r.group_by) and type(r.limit) is int and r.limit > 0
                       and r.direction in ("asc", "desc"), "Ranking requires groups, direction and positive limit")
            if r.operation == "aggregate":
                _check(not (r.group_by and any(o.name == "scalar" for o in r.outputs)),
                       "Scalar output cannot be grouped")
                if any(o.name == "scalar" for o in r.outputs):
                    _check(len(r.metrics or ((r.metric,) if r.metric else ())) == 1,
                           "Scalar output requires exactly one metric")
                if any(o.name == "aggregate_values" for o in r.outputs):
                    _check(not r.group_by and len(_request_metrics(r)) > 1,
                           "Aggregate table output requires multiple ungrouped metrics")
            if r.operation == "selection":
                _check(bool(r.columns), "Selection requires output columns")
                _unique(r.columns, "selected columns")
                _check(r.sort_by is None or r.sort_by in r.columns, "Selection sort column must be selected")
                _check((r.sort_by is None) == (r.direction is None), "Selection sort requires a direction")
                _check(r.direction is None or r.direction in ("asc", "desc"), "Invalid selection sort direction")
                _check(r.limit is None or (type(r.limit) is int and r.limit > 0), "Invalid selection limit")
                _check(all(output.name == "selected_rows" for output in r.outputs),
                       "Selection requires a selected_rows output")
            if r.operation == "relationship":
                _check(len(r.columns) == 2 and len(set(r.columns)) == 2, "Relationship requires two columns")
            if r.operation == "price_anomalies":
                _check(len(r.columns) == 2 and len(set(r.columns)) == 2, "Price analysis requires price and product")
        _unique(r.depends_on, "request dependencies")
        _check(all(d in requests and d != r.id for d in r.depends_on), "Unknown or self dependency")
        _check(isinstance(r.scope, (c.DatasetScope, c.SelectedKeysScope)), "Invalid request scope")
        if isinstance(r.scope, c.SelectedKeysScope):
            _check(r.scope.request_id in r.depends_on and r.scope.request_id in requests,
                   "Selected scope requires declared dependency")
            source = requests[r.scope.request_id]
            _check(any(o.name == r.scope.output_name for o in source.outputs), "Unknown scope output")
            _column(r.scope.key_column, columns if r.status == "ready" else None)
    visiting, visited = set(), set()

    def visit(request_id):
        _check(request_id not in visiting, "Request dependency cycle")
        if request_id in visited:
            return
        visiting.add(request_id)
        for dependency in requests[request_id].depends_on:
            visit(dependency)
        visiting.remove(request_id)
        visited.add(request_id)

    for request_id in requests:
        visit(request_id)
    if intent.status != "ready":
        _check(bool(intent.issues) or any(r.issues for r in intent.requests), "Unresolved intent requires an issue")
    if intent.status == "unsupported":
        _check(not intent.requests or any(r.status == "unsupported" for r in intent.requests),
               "Unsupported intent requires an unsupported request or no requests")
    if intent.status == "needs_clarification":
        _check(not intent.requests or any(r.status == "needs_clarification" for r in intent.requests),
               "Clarification intent requires an unresolved request or no requests")


_STRICT = c.ValidationPolicy("reject", "reject", "reject")
_PARAMETERS = {
    "overview": (c.OverviewParams,), "filter": (c.PredicateFilterParams, c.OriginalSelectionParams),
    "select": (c.SelectParams,),
    "derive": (c.DeriveParams,), "aggregate": (c.AggregateParams,), "rank": (c.RankParams,),
    "share": (c.ShareParams,), "relationship": (c.RelationshipParams,),
    "price_anomalies": (c.PriceAnomalyParams,), "insights": (c.InsightsParams,),
}
_OUTPUT_KINDS = {
    "overview": "analysis", "grouped_values": "table", "aggregate_values": "table",
    "scalar": "scalar", "selected_rows": "table",
    "ranked_values": "table", "shares": "table",
    "selected_share": "scalar", "relationship": "analysis", "price_analysis": "analysis", "insights": "analysis",
}


@dataclass
class _ShareLineage:
    basis: str
    numerator: c.MetricProvenance
    step_id: str


@dataclass
class _State:
    kind: str
    columns: dict[str, c.ColumnSchema]
    metrics: dict[str, c.MetricProvenance]
    population: c.RecordPopulation
    policy_bound: bool = False
    groups: tuple[str, ...] = ()
    selected: c.StepOutputRef | None = None
    shares: dict[str, _ShareLineage] | None = None
    selection_column: str | None = None


def _population_key(pop: c.RecordPopulation):
    _check(isinstance(pop, c.RecordPopulation), "Invalid record population")
    _policy(pop.policy)
    return (pop.dataset_id, frozenset(pop.filters), pop.policy, frozenset(pop.required_nonmissing), pop.selection)


def _with_filters(pop: c.RecordPopulation, filters: tuple[c.Filter, ...]) -> c.RecordPopulation:
    conditions = list(pop.filters)
    nonmissing = list(pop.required_nonmissing)
    for f in filters:
        if f.op == "not_missing":
            if f.column not in nonmissing:
                nonmissing.append(f.column)
        elif f not in conditions:
            conditions.append(f)
    return replace(pop, filters=tuple(conditions), required_nonmissing=tuple(nonmissing))


def _update_population(state: _State, pop: c.RecordPopulation, **changes) -> _State:
    return replace(state, population=pop, metrics={k: replace(v, population=pop) for k, v in state.metrics.items()},
                   **changes)


def _apply_policy(state: _State, policy: c.ValidationPolicy | None) -> _State:
    _policy(policy)
    if state.policy_bound:
        _check(state.population.policy == policy, "Incompatible numeric policies in plan")
    return _update_population(state, replace(state.population, policy=policy), policy_bound=True)


def _unit(expr: c.MetricExpression, schema: c.DatasetSchema, columns: dict[str, c.ColumnSchema]) -> str | None:
    for binding in schema.metric_units:
        if binding.expression == expr:
            return binding.unit_id
    if isinstance(expr, c.ColumnExpression):
        return columns[expr.column].unit_id
    if isinstance(expr, c.RowCountExpression):
        return "rows"
    return None


def _provenance(actual: c.MetricProvenance, supplied: c.MetricProvenance) -> None:
    _check(isinstance(supplied, c.MetricProvenance), "Invalid metric provenance")
    _check(actual.expression == supplied.expression and actual.unit_id == supplied.unit_id
           and actual.aggregation == supplied.aggregation
           and _population_key(actual.population) == _population_key(supplied.population),
           "Supplied metric provenance does not match the plan")


def _compatible(left: c.MetricProvenance, right: c.MetricProvenance) -> None:
    _check(left.expression == right.expression, "Incompatible metric expressions")
    _check(left.unit_id is not None and left.unit_id == right.unit_id, "Incompatible or unknown metric units")
    _check(_population_key(left.population) == _population_key(right.population),
           "Incompatible metric populations or numeric policies")
    # Both none and sum are additive representations of the same underlying metric.
    _check(left.aggregation in ("none", "sum") and right.aggregation in ("none", "sum"),
           "Share requires additive metrics")


def validate_plan(plan: c.AnalyticalPlan, intent: c.AnalyticalIntent, schema: c.DatasetSchema) -> None:
    """Validate a plan using symbolic schemas and lineage. Does not execute any step."""
    validate_intent(intent, schema)
    _check(intent.status == "ready", "Unresolved intent cannot have an executable plan")
    columns = _schema(schema)
    _check(isinstance(plan, c.AnalyticalPlan) and plan.dataset_id == schema.dataset_id, "Dataset snapshot mismatch")
    requests = {r.id: r for r in intent.requests}
    _unique((s.id for s in plan.steps), "step IDs")
    _unique((b.request_id for b in plan.bindings), "request bindings")
    states: dict[str, _State] = {}
    steps: dict[str, c.AnalyticalStep] = {}
    pop = c.RecordPopulation(schema.dataset_id, (), _STRICT)
    raw = _State("records", columns, {
        name: c.MetricProvenance(c.ColumnExpression(name), _unit(c.ColumnExpression(name), schema, columns), pop, "none")
        for name, col in columns.items() if col.kind == "numerical"
    }, pop)

    def resolve(ref: c.InputRef, owner: str) -> _State:
        if isinstance(ref, (c.DatasetRef, c.OriginalRecordsRef)):
            _check(ref.dataset_id == schema.dataset_id, "Dataset snapshot mismatch")
            return replace(raw, kind="dataset" if isinstance(ref, c.DatasetRef) else "records")
        _check(isinstance(ref, c.StepOutputRef), "Invalid input reference")
        _check(ref.step_id in states, f"Unknown or forward reference {ref.step_id!r}")
        state = states[ref.step_id]
        _check(ref.kind == state.kind and ref.output_name == _output_name(state.kind), "Reference output type mismatch")
        source_owner = steps[ref.step_id].request_id
        _check(source_owner == owner or source_owner in requests[owner].depends_on,
               "Cross-request reference requires declared dependency")
        return state

    def metric_of(state: _State, name: str) -> c.MetricProvenance:
        _check(name in state.metrics, f"No additive metric provenance for {name!r}")
        return state.metrics[name]

    for step in plan.steps:
        _check(isinstance(step, c.AnalyticalStep), "Invalid step")
        _name(step.id, "Step ID")
        _check(step.request_id in requests, "Unknown step request")
        _check(step.operation in _PARAMETERS and isinstance(step.parameters, _PARAMETERS[step.operation]),
               "Operation parameter type mismatch")
        state = resolve(step.input, step.request_id)
        p, op = step.parameters, step.operation
        if op == "overview":
            _check(state.kind in ("dataset", "records"), "Overview requires records")
            state = replace(state, kind="analysis")
        elif op == "select":
            _check(state.kind in ("dataset", "records"), "Row selection requires original records")
            _check(bool(p.columns), "Row selection requires columns")
            _unique(p.columns, "selected columns")
            for name in p.columns:
                _column(name, state.columns)
            for f in p.filters:
                _filter(f, state.columns)
            _check(p.sort_column is None or p.sort_column in p.columns,
                   "Selection sort column must be selected")
            _check((p.sort_column is None) == (p.direction is None),
                   "Selection sort requires a direction")
            _check(p.direction is None or p.direction in ("asc", "desc"), "Invalid selection sort direction")
            _check(p.limit is None or (type(p.limit) is int and p.limit > 0), "Invalid selection limit")
            population = _with_filters(state.population, p.filters)
            state = replace(_update_population(state, population), kind="table",
                            columns={name: state.columns[name] for name in p.columns}, groups=())
        elif op == "filter":
            _check(state.kind in ("dataset", "records", "table"), "Filter requires rows")
            if isinstance(p, c.OriginalSelectionParams):
                _check(isinstance(step.input, c.OriginalRecordsRef), "Original selection requires original records")
                keys = resolve(p.keys, step.request_id)
                _check(keys.kind == "table" and keys.selected is not None, "Original selection requires ranked keys")
                _column(p.key_column, keys.columns)
                _column(p.original_column, state.columns)
                _check(keys.columns[p.key_column].kind == state.columns[p.original_column].kind,
                       "Incompatible selection key types")
                state = _update_population(state, replace(state.population, selection=p.keys), kind="records",
                                           selection_column=p.original_column)
            else:
                _check(state.kind != "table", "Predicate filters require record-level rows")
                _check(bool(p.conditions), "Filter requires conditions")
                for f in p.conditions:
                    _filter(f, state.columns)
                state = _update_population(state, _with_filters(state.population, p.conditions),
                                           kind="records" if state.kind == "dataset" else state.kind)
        elif op == "derive":
            _check(state.kind in ("dataset", "records"), "Derive requires record-level rows")
            _metric(p.metric, columns)
            expr = p.metric.expression
            for name in _expression_columns(expr):
                _numeric(name, state.columns)
            _check(p.metric.name not in state.columns, "Derived metric name already exists")
            state = _apply_policy(state, step.policy)
            prov = c.MetricProvenance(expr, _unit(expr, schema, columns), state.population, "none")
            state = replace(state, kind="records" if state.kind == "dataset" else state.kind,
                            columns={**state.columns, p.metric.name: c.ColumnSchema(p.metric.name, "numerical", prov.unit_id)},
                            metrics={**state.metrics, p.metric.name: prov})
        elif op == "aggregate":
            _check(state.kind in ("dataset", "records", "table"), "Aggregate requires rows")
            _check(state.kind != "table" or not p.filters, "Aggregate filters require record-level rows")
            for f in p.filters:
                _filter(f, state.columns)
            state = _update_population(state, _with_filters(state.population, p.filters))
            _check(bool(p.metrics), "Aggregate requires metrics")
            groups = list(p.group_by)
            if p.date_group is not None:
                _check(isinstance(p.date_group, c.DateGroup) and p.date_group.frequency in ("day", "month", "year"),
                       "Invalid date grouping")
                _column(p.date_group.column, state.columns)
                _check(state.columns[p.date_group.column].kind == "datetime", "Date grouping requires a date")
                if p.date_group.column not in groups:
                    groups.append(p.date_group.column)
            _unique(groups, "group columns")
            for name in groups:
                _column(name, state.columns)
            _check(state.kind != "table" or all(name in state.groups for name in groups),
                   "Grouping a table requires existing group keys")
            # Grouped aggregations exclude records missing any grouping key.
            state = _update_population(state, _with_filters(
                state.population, tuple(c.Filter(name, "not_missing") for name in groups)))
            if groups:
                _check(isinstance(step.policy, c.ValidationPolicy) and step.policy.missing == "exclude",
                       "Grouped aggregation must exclude missing group keys")
                state = _apply_policy(state, step.policy)
            if any(m.op in ("sum", "mean", "median", "min", "max", "std") for m in p.metrics):
                state = _apply_policy(state, step.policy)
            out_cols = {name: state.columns[name] for name in groups}
            metrics, shares = {}, {}
            for m in p.metrics:
                _check(isinstance(m, c.Aggregation), "Invalid aggregation")
                _name(m.alias, "Aggregation alias")
                _check(m.alias not in out_cols, "Duplicate aggregation alias")
                _check(m.op in ("sum", "mean", "median", "min", "max", "count", "distinct_count", "std", "percentage"),
                       "Unknown aggregation")
                if m.column is not None:
                    _column(m.column, state.columns)
                else:
                    _check(m.op == "count", "Aggregation requires a column")
                if m.op in ("sum", "mean", "median", "min", "max", "std"):
                    _numeric(m.column, state.columns)
                if m.op == "percentage":
                    _scalar(m.value)
                    _check(m.value is not None, "Percentage requires a value")
                else:
                    _check(m.value is None, "Unexpected aggregation value")
                out_cols[m.alias] = c.ColumnSchema(m.alias, "numerical")
                if m.op == "sum" and m.column in state.metrics:
                    prov = state.metrics[m.column]
                    if state.selected is not None:
                        prov = replace(prov, population=replace(prov.population, selection=state.selected))
                    metrics[m.alias] = replace(prov, aggregation="sum")
                if m.op == "sum" and state.shares and m.column in state.shares:
                    shares[m.alias] = state.shares[m.column]
            kind = "scalar" if not groups and len(p.metrics) == 1 else "table"
            state = replace(state, kind=kind, columns=out_cols, metrics=metrics, groups=tuple(groups), shares=shares)
        elif op == "rank":
            _check(state.kind == "table", "Rank requires a table")
            _column(p.column, state.columns)
            _check(type(p.limit) is int and p.limit > 0 and p.direction in ("asc", "desc")
                   and p.tie_policy == "stable_limit", "Invalid ranking parameters")
            selection = c.StepOutputRef(step.id, "rows", "table")
            state = _update_population(state, replace(state.population, selection=selection), selected=selection)
        elif op == "share":
            _check(state.kind in ("table", "records"), "Share requires rows")
            _numeric(p.numerator_column, state.columns)
            _name(p.output_column, "Share output")
            _check(p.output_column not in state.columns, "Share output already exists")
            numerator = metric_of(state, p.numerator_column)
            _provenance(numerator, p.numerator_provenance)
            d = p.denominator
            if isinstance(d, c.CategorizedRecordsTotal):
                denominator = resolve(d.records, step.request_id)
                _check(denominator.kind in ("dataset", "records") and state.selected is None,
                       "Categorized denominator requires original population before ranking")
                _column(d.category_column, denominator.columns)
                dmetric = metric_of(denominator, d.metric_column)
                dmetric = replace(dmetric, population=_with_filters(denominator.population,
                                  (c.Filter(d.category_column, "not_missing"),)))
            elif isinstance(d, (c.GroupedResultsTotal, c.SelectedResultsTotal)):
                denominator = resolve(d.table, step.request_id)
                _check(denominator.kind == "table" and bool(denominator.groups), "Denominator requires grouped table")
                if isinstance(d, c.SelectedResultsTotal):
                    _check(denominator.selected is not None and state.selected == denominator.selected,
                           "Selected denominator must match numerator selection")
                else:
                    _check(denominator.selected is None and state.selected is None,
                           "Grouped denominator cannot use a ranked subset")
                dmetric = metric_of(denominator, d.metric_column)
            elif isinstance(d, c.EarlierScalar):
                denominator = resolve(d.value, step.request_id)
                _check(denominator.kind == "scalar", "Earlier denominator requires a scalar")
                _check(state.selected == denominator.selected, "Scalar denominator selection mismatch")
                _check(len(denominator.metrics) == 1, "Scalar denominator lacks metric provenance")
                dmetric = next(iter(denominator.metrics.values()))
            else:
                raise ContractError("Invalid denominator type")
            _provenance(dmetric, d.provenance)
            _compatible(numerator, dmetric)
            basis = {c.CategorizedRecordsTotal: "valid_categorized_records", c.GroupedResultsTotal: "grouped_results",
                     c.SelectedResultsTotal: "selected_results", c.EarlierScalar: "earlier_result"}[type(d)]
            state = replace(state, kind="table", columns={**state.columns, p.output_column: c.ColumnSchema(p.output_column, "numerical")},
                            shares={**(state.shares or {}), p.output_column: _ShareLineage(basis, numerator, step.id)})
        else:
            _check(state.kind in ("dataset", "records"), "Analysis requires original row-level records")
            if op == "relationship":
                _check(len(p.columns) == 2 and len(set(p.columns)) == 2, "Relationship requires two columns")
                for col in p.columns:
                    _column(col, state.columns)
                _check(p.method in ("auto", "pearson_spearman"), "Invalid relationship method")
                if p.method == "pearson_spearman":
                    for col in p.columns:
                        _numeric(col, state.columns)
                    _policy(step.policy)
            elif op == "price_anomalies":
                _check(state.kind == "records", "Price analysis requires original-record lineage")
                _check(state.selection_column is None or state.selection_column == p.product_column,
                       "Original selection column must match price analysis product column")
                _numeric(p.price_column, state.columns)
                _column(p.product_column, state.columns)
                _check(p.price_column != p.product_column and type(p.minimum_group_size) is int
                       and p.minimum_group_size >= 3 and _finite(p.iqr_multiplier) and p.iqr_multiplier > 0
                       and p.zero_iqr_policy in ("report_deviations", "skip"), "Invalid price parameters")
                _policy(step.policy)
            elif op == "insights":
                _unique(p.focus_columns, "insight focus columns")
                for col in p.focus_columns:
                    _column(col, state.columns)
            state = replace(state, kind="analysis")
        states[step.id], steps[step.id] = state, step

    _check({b.request_id for b in plan.bindings} == set(requests), "Missing or unknown request binding")
    bindings = {b.request_id: b for b in plan.bindings}
    for rid, request in requests.items():
        binding = bindings[rid]
        _unique((o.name for o in binding.outputs), "output bindings")
        _check({o.name for o in binding.outputs} == {o.name for o in request.outputs}, "Missing or extra requested outputs")
        for output in binding.outputs:
            _check(output.source.step_id in steps and steps[output.source.step_id].request_id == rid,
                   "Output binding must belong to its request")
            state = resolve(output.source, rid)
            _check(state.kind == _OUTPUT_KINDS[output.name], "Binding output type mismatch")
            requested = next(o for o in request.outputs if o.name == output.name)
            if output.name in ("overview", "relationship", "price_analysis", "insights"):
                expected_op = {"overview": "overview", "relationship": "relationship",
                               "price_analysis": "price_anomalies", "insights": "insights"}[output.name]
                producer = steps[output.source.step_id]
                _check(producer.operation == expected_op, "Analysis binding operation mismatch")
                if expected_op == "relationship":
                    _check(producer.parameters.columns == request.columns, "Relationship columns mismatch")
                if expected_op == "price_anomalies":
                    _check((producer.parameters.price_column, producer.parameters.product_column) == request.columns,
                           "Price analysis columns mismatch")
            if request.operation == "ranking":
                _check(state.selected is not None, "Ranking output requires ranked lineage")
                rank = steps[state.selected.step_id]
                _check((rank.parameters.limit, rank.parameters.direction) == (request.limit, request.direction),
                       "Ranking parameters mismatch")
                ranked_input = resolve(rank.input, rid)
                _check(ranked_input.groups == request.group_by, "Ranking groups mismatch")
                ranked_metric = metric_of(ranked_input, rank.parameters.column)
                _check(ranked_metric.expression == request.metric.expression, "Ranking metric mismatch")
                _check(all(f in ranked_metric.population.filters
                           or (f.op == "not_missing" and f.column in ranked_metric.population.required_nonmissing)
                           for f in request.filters), "Ranking filters mismatch")
                if output.name == "ranked_values":
                    _check(output.source == state.selected, "Ranked values must bind to the rank step")
            if output.name in ("grouped_values", "aggregate_values", "scalar"):
                producer = steps[output.source.step_id]
                _check(producer.operation == "aggregate", "Aggregate output must bind to an aggregate step")
                params = producer.parameters
                definitions = _request_metrics(request)
                _check(len(params.metrics) == len(definitions), "Aggregate metric count mismatch")
                for planned, definition in zip(params.metrics, definitions):
                    if isinstance(definition.expression, c.ColumnExpression):
                        expression_matches = planned.column == definition.expression.column
                    else:
                        expression_matches = (isinstance(definition.expression, c.RowCountExpression)
                                              and planned.op == "count" and planned.column is None)
                    alias_matches = not request.metrics or planned.alias == definition.name
                    _check(alias_matches and expression_matches,
                           "Aggregate metric identity mismatch")
                if output.name == "grouped_values":
                    _check(bool(params.group_by or params.date_group) and state.kind == "table",
                           "Grouped output requires grouped rows")
                    _check(state.groups == request.group_by, "Aggregate groups mismatch")
                elif output.name == "aggregate_values":
                    _check(not params.group_by and params.date_group is None and len(params.metrics) > 1
                           and state.kind == "table", "Aggregate table requires multiple ungrouped metrics")
                else:
                    _check(not params.group_by and params.date_group is None and len(params.metrics) == 1
                           and state.kind == "scalar", "Scalar output requires one ungrouped aggregate")
                _check(all(f in state.population.filters
                           or (f.op == "not_missing" and f.column in state.population.required_nonmissing)
                           for f in request.filters), "Aggregate filters mismatch")
            if output.name == "selected_rows":
                producer = steps[output.source.step_id]
                _check(producer.operation == "select", "Selected rows must bind to a select step")
                params = producer.parameters
                _check(params.columns == request.columns and params.filters == request.filters and
                       params.sort_column == request.sort_by and params.direction == request.direction and
                       params.limit == request.limit, "Selected row request does not match its plan")
            if output.name in ("shares", "selected_share"):
                producer = steps[output.source.step_id]
                if output.name == "selected_share":
                    _check(state.selected is not None and producer.operation == "aggregate"
                           and len(producer.parameters.metrics) == 1
                           and producer.parameters.metrics[0].op == "sum",
                           "Selected share requires a sum over ranked results")
                    source_state = resolve(producer.input, rid)
                    column = producer.parameters.metrics[0].column
                    lineage = (source_state.shares or {}).get(column)
                    _check(lineage is not None, "Selected share must sum a share column")
                    candidates = [lineage]
                else:
                    candidates = list((state.shares or {}).values())
                matches = [s for s in candidates if s.basis == requested.denominator.basis
                           and s.numerator.expression == request.metric.expression]
                _check(bool(matches), "Requested share denominator or metric mismatch")
                if requested.denominator.basis == "earlier_result":
                    d = requested.denominator
                    sources = [o.source for o in bindings[d.request_id].outputs if o.name == d.output_name]
                    _check(len(sources) == 1 and any(isinstance(steps[s.step_id].parameters.denominator, c.EarlierScalar)
                           and steps[s.step_id].parameters.denominator.value == sources[0] for s in matches),
                           "Earlier denominator does not match the requested output")
        if isinstance(request.scope, c.SelectedKeysScope):
            source = next(o.source for o in bindings[request.scope.request_id].outputs if o.name == request.scope.output_name)
            selections = [s.parameters for s in plan.steps if s.request_id == rid
                          and isinstance(s.parameters, c.OriginalSelectionParams)]
            _check(bool(selections) and all(p.keys == source and p.key_column == request.scope.key_column
                                           for p in selections), "Selected scope does not match request binding")
            for output in binding.outputs:
                _check(states[output.source.step_id].population.selection == source,
                       "Scoped output must use the selected original records")


def _expression_columns(expr: c.MetricExpression) -> tuple[str, ...]:
    if isinstance(expr, c.ColumnExpression):
        return (expr.column,)
    if isinstance(expr, c.RowCountExpression):
        return ()
    return (expr.left.column, expr.right.column)


def _output_name(kind: str) -> str:
    return {"table": "rows", "records": "rows", "scalar": "value", "analysis": "analysis"}[kind]


def validate_price_evidence(p: c.PriceAnalysisEvidence) -> None:
    """Check reported group coverage and screening semantics."""
    _check(type(p.minimum_group_size) is int and p.minimum_group_size >= 3, "Invalid minimum group size")
    _check(_finite(p.iqr_multiplier) and p.iqr_multiplier > 0, "Invalid IQR multiplier")
    _check(p.zero_iqr_policy in ("report_deviations", "skip"), "Invalid zero-IQR policy")
    for name in ("valid_positive_prices", "invalid_prices", "nonpositive_prices", "missing_prices",
                 "total_groups_examined", "eligible_groups", "screened_groups", "groups_below_minimum",
                 "zero_iqr_skipped_groups"):
        _count(getattr(p, name), name)
    _unique((g.product for g in p.groups), "price product groups")
    _check(len(p.groups) == p.total_groups_examined, "Price total group count mismatch")
    eligible = screened = below = skipped = 0
    for group in p.groups:
        _name(group.product, "Product")
        _count(group.valid_prices, "Valid prices")
        _check(group.valid_prices > 0, "Examined group requires valid prices")
        _check(all(_finite(v) and v > 0 for v in (group.median, group.q1, group.q3))
               and group.q1 <= group.median <= group.q3, "Invalid price quartiles")
        _check(type(group.zero_iqr) is bool and group.zero_iqr == (group.q1 == group.q3), "Invalid zero-IQR flag")
        is_eligible = group.valid_prices >= p.minimum_group_size
        eligible += is_eligible
        if group.screening_status == "screened":
            _check(is_eligible and not (group.zero_iqr and p.zero_iqr_policy == "skip"),
                   "Ineligible price group marked screened")
            screened += 1
            width = p.iqr_multiplier * (group.q3 - group.q1)
            _check(_finite(group.lower_fence) and _finite(group.upper_fence)
                   and math.isclose(group.lower_fence, group.q1 - width)
                   and math.isclose(group.upper_fence, group.q3 + width), "Invalid price fences")
            _count(group.candidate_count, "Candidate count")
            _check(sum(x.record_count for x in group.candidates) <= group.candidate_count <= group.valid_prices,
                   "Invalid candidate count")
            _unique((x.observed_price for x in group.candidates), "candidate prices")
            for candidate in group.candidates:
                _count(candidate.record_count, "Candidate records")
                _check(candidate.record_count > 0 and _finite(candidate.observed_price) and candidate.observed_price > 0
                       and (candidate.observed_price < group.lower_fence or candidate.observed_price > group.upper_fence),
                       "Invalid price candidate")
        else:
            if group.screening_status == "below_minimum":
                _check(not is_eligible, "Eligible group marked below minimum")
                below += 1
            elif group.screening_status == "zero_iqr_skipped":
                _check(is_eligible and group.zero_iqr and p.zero_iqr_policy == "skip", "Invalid zero-IQR skip")
                skipped += 1
            else:
                raise ContractError("Unknown price screening status")
            _check(group.lower_fence is None and group.upper_fence is None and group.candidate_count is None
                   and not group.candidates, "Unscreened group cannot report screening results")
    _check((eligible, screened, below, skipped) == (p.eligible_groups, p.screened_groups,
           p.groups_below_minimum, p.zero_iqr_skipped_groups), "Price group count reconciliation failed")
    _check(sum(g.valid_prices for g in p.groups) <= p.valid_positive_prices, "Price group rows exceed population")
    summary = (p.minimum, p.median, p.maximum)
    if p.valid_positive_prices:
        _check(all(_finite(v) and v > 0 for v in summary) and p.minimum <= p.median <= p.maximum,
               "Invalid price summary")
    else:
        _check(all(v is None for v in summary), "Empty price population cannot have a summary")


def validate_step_quality(q: c.StepDataQuality) -> None:
    _check(isinstance(q, c.StepDataQuality), "Invalid step quality")
    _name(q.step_id, "Quality step ID")
    for field in ("input_rows", "included_rows", "excluded_rows", "missing_rows", "invalid_numeric_rows",
                  "nonfinite_rows"):
        value = getattr(q, field)
        _count(value, field, optional=True)
        if value is not None and q.input_rows is not None:
            _check(value <= q.input_rows, f"{field} exceeds input rows")
    _check((q.included_rows is None) == (q.excluded_rows is None), "Incomplete quality counts")
    if q.included_rows is not None:
        _check(q.input_rows is not None and q.included_rows + q.excluded_rows == q.input_rows,
               "Quality row counts do not reconcile")
    if q.policy is not None:
        _policy(q.policy)
    _unique((e.reason for e in q.exclusions), "exclusion reasons")
    for exclusion in q.exclusions:
        _check(exclusion.reason in ("missing", "invalid_numeric", "nonfinite", "filter", "missing_category", "other"),
               "Invalid exclusion reason")
        _count(exclusion.rows, "Excluded rows")
    if q.excluded_rows is not None:
        _check(sum(e.rows for e in q.exclusions) == q.excluded_rows, "Exclusion reasons do not reconcile")
    else:
        _check(not q.exclusions, "Unknown excluded rows cannot have exclusion totals")


def _validate_payload(payload: c.EvidencePayload) -> None:
    if isinstance(payload, c.TableEvidence):
        _unique(payload.columns, "evidence columns")
        for name in payload.columns:
            _name(name, "Evidence column")
        for row in payload.rows:
            _check(len(row) == len(payload.columns), "Evidence row width mismatch")
            for value in row:
                _scalar(value)
    elif isinstance(payload, c.ScalarEvidence):
        _name(payload.name, "Scalar evidence name")
        _scalar(payload.value)
        _check(payload.value is not None or bool(payload.unavailable_reason), "Unavailable scalar needs a reason")
    elif isinstance(payload, c.OverviewEvidence):
        _count(payload.rows, "Overview rows")
        _count(payload.duplicate_rows, "Duplicate rows")
        _check(payload.duplicate_rows <= payload.rows, "Duplicate rows exceed rows")
        _unique((col.name for col in payload.columns), "profile columns")
        for col in payload.columns:
            _name(col.name, "Profile column")
            _check(col.detected_type in ("numerical", "categorical", "datetime", "text", "unknown"), "Invalid profile type")
            _count(col.missing, "Missing count")
            _count(col.distinct, "Distinct count")
            _check(col.missing + col.distinct <= payload.rows, "Profile counts exceed rows")
    elif isinstance(payload, c.CorrelationEvidence):
        _name(payload.left_column, "Left column")
        _name(payload.right_column, "Right column")
        _check(payload.left_column != payload.right_column, "Correlation needs distinct columns")
        _count(payload.valid_pairs, "Valid pairs")
        for value in (payload.pearson, payload.spearman):
            _check(value is None or (_finite(value) and -1 <= value <= 1), "Invalid correlation")
            _check(value is not None or bool(payload.unavailable_reason), "Unavailable correlation needs a reason")
    elif isinstance(payload, c.PriceAnalysisEvidence):
        validate_price_evidence(payload)
    else:
        raise ContractError("Unknown evidence payload")


def _payload_matches(step: c.AnalyticalStep, payload: c.EvidencePayload) -> bool:
    if step.operation == "overview":
        return isinstance(payload, c.OverviewEvidence)
    if step.operation == "select":
        return isinstance(payload, c.TableEvidence)
    if step.operation == "price_anomalies":
        return isinstance(payload, c.PriceAnalysisEvidence)
    if step.operation == "relationship":
        return isinstance(payload, (c.CorrelationEvidence, c.TableEvidence))
    if step.operation == "insights":
        return isinstance(payload, (c.TableEvidence, c.ScalarEvidence, c.OverviewEvidence))
    if step.operation == "aggregate" and not step.parameters.group_by and step.parameters.date_group is None \
            and len(step.parameters.metrics) == 1:
        return isinstance(payload, c.ScalarEvidence)
    return isinstance(payload, c.TableEvidence)


def _planned_table_columns(step: c.AnalyticalStep, plan: c.AnalyticalPlan) -> tuple[str, ...] | None:
    if step.operation == "select":
        return step.parameters.columns
    aggregate = step
    if step.operation == "rank" and isinstance(step.input, c.StepOutputRef):
        aggregate = next((candidate for candidate in plan.steps if candidate.id == step.input.step_id), step)
    if aggregate.operation != "aggregate":
        return None
    params = aggregate.parameters
    if not isinstance(params, c.AggregateParams):
        return None
    groups = list(params.group_by)
    if params.date_group and params.date_group.column not in groups:
        groups.append(params.date_group.column)
    return (*groups, *(metric.alias for metric in params.metrics))


def validate_result(result: c.AnalysisResult, intent: c.AnalyticalIntent, plan: c.AnalyticalPlan | None = None) -> None:
    """Validate evidence, ownership, quality and requested-output status without executing a plan."""
    validate_intent(intent)
    _check(isinstance(result, c.AnalysisResult), "Expected AnalysisResult")
    _check(result.status in ("complete", "partial", "needs_clarification", "unsupported", "failed"), "Invalid result status")
    if result.status in ("needs_clarification", "unsupported"):
        _check(intent.status == result.status and plan is None, "Preflight status must match unresolved intent")
        _check(not (result.steps or result.outputs or result.evidence or result.step_quality or result.primary_quality
                    or result.findings or result.interpretations or result.recommendations),
               "Preflight result cannot contain execution evidence")
        return
    _check(intent.status == "ready" and plan is not None, "Executed result requires a ready intent and plan")
    _unique((s.step_id for s in result.steps), "step outcomes")
    _unique((e.id for e in result.evidence), "evidence IDs")
    _unique(((o.request_id, o.output_name) for o in result.outputs), "output outcomes")
    steps = {s.id: s for s in plan.steps}
    outcomes = {s.step_id: s for s in result.steps}
    evidence = {e.id: e for e in result.evidence}
    _check(set(outcomes) == set(steps), "Every planned step needs an outcome")
    for outcome in result.steps:
        step = steps[outcome.step_id]
        _check((outcome.request_id, outcome.operation) == (step.request_id, step.operation), "Step ownership mismatch")
        _check(outcome.status in ("complete", "failed", "skipped"), "Invalid step status")
        _unique(outcome.evidence_ids, "step evidence IDs")
        if outcome.status != "complete":
            _check(bool(outcome.issue) and not outcome.evidence_ids, "Failed or skipped step requires an issue and no evidence")
        refs = [step.input]
        params = step.parameters
        if isinstance(params, c.OriginalSelectionParams):
            refs.append(params.keys)
        if isinstance(params, c.ShareParams):
            denominator = params.denominator
            if isinstance(denominator, c.CategorizedRecordsTotal):
                refs.append(denominator.records)
            elif isinstance(denominator, (c.GroupedResultsTotal, c.SelectedResultsTotal)):
                refs.append(denominator.table)
            elif isinstance(denominator, c.EarlierScalar):
                refs.append(denominator.value)
        if outcome.status == "complete":
            _check(all(not isinstance(ref, c.StepOutputRef) or
                       (ref.step_id in outcomes and outcomes[ref.step_id].status == "complete") for ref in refs),
                   "Completed step depends on an incomplete step")
        for eid in outcome.evidence_ids:
            _check(eid in evidence and evidence[eid].step_id == outcome.step_id, "Step evidence ownership mismatch")
    for e in result.evidence:
        _check(e.step_id in outcomes and outcomes[e.step_id].status == "complete"
               and e.id in outcomes[e.step_id].evidence_ids, "Evidence must belong to a completed step")
        _check(e.id.startswith(e.step_id + ":"), "Evidence ID must identify its step")
        _check(_payload_matches(steps[e.step_id], e.payload), "Evidence payload does not match operation")
        _validate_payload(e.payload)
        expected_columns = _planned_table_columns(steps[e.step_id], plan)
        if isinstance(e.payload, c.TableEvidence) and expected_columns is not None:
            _check(e.payload.columns == expected_columns, "Table evidence columns do not match the plan")
        if isinstance(e.payload, c.ScalarEvidence) and steps[e.step_id].operation == "aggregate":
            params = steps[e.step_id].parameters
            _check(len(params.metrics) == 1 and e.payload.name == params.metrics[0].alias,
                   "Scalar evidence name does not match the aggregate metric")
    expected = {(r.id, o.name) for r in intent.requests for o in r.outputs}
    _check({(o.request_id, o.output_name) for o in result.outputs} == expected, "Missing or unknown output outcomes")
    bindings = {(b.request_id, o.name): o.source for b in plan.bindings for o in b.outputs}
    for output in result.outputs:
        key = (output.request_id, output.output_name)
        _check(key in bindings, "Output has no plan binding")
        source = bindings[key]
        _check(source.step_id in outcomes, "Output source step missing")
        step_outcome = outcomes[source.step_id]
        _check(output.status == step_outcome.status, "Output status disagrees with producing step")
        if output.status == "complete":
            _check(bool(output.evidence_ids) and all(eid in step_outcome.evidence_ids for eid in output.evidence_ids),
                   "Completed output requires evidence from its bound step")
        else:
            _check(bool(output.issue) and not output.evidence_ids, "Incomplete output requires an issue and no evidence")
    for statement in (*result.findings, *result.interpretations, *result.recommendations):
        _name(statement.text, "Statement text")
        _check(bool(statement.evidence_ids) and all(eid in evidence for eid in statement.evidence_ids),
               "Statement references unknown evidence")
    for interpretation in result.interpretations:
        _check(interpretation.kind in ("descriptive", "hypothesis"), "Invalid interpretation kind")
    _unique((q.step_id for q in result.step_quality), "step quality IDs")
    for quality in result.step_quality:
        _check(quality.step_id in outcomes, "Quality references unknown step")
        validate_step_quality(quality)
    if result.primary_quality is not None:
        primary = result.primary_quality
        _check(primary.step_id == primary.quality.step_id and primary.quality in result.step_quality,
               "Primary quality must reference a step quality record")
    completed = sum(o.status == "complete" for o in result.outputs)
    status = "complete" if completed == len(expected) else "partial" if completed else "failed"
    _check(result.status == status, f"Result status must be {status}")


def to_json_compatible(value: Any) -> Any:
    """Convert contracts to strict JSON values. Nonfinite values are rejected."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_json_compatible(getattr(value, f.name)) for f in fields(value)}
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "item"):
        _check(getattr(value, "ndim", 0) == 0, "Expected a NumPy scalar")
        if getattr(getattr(value, "dtype", None), "kind", None) == "M":
            _check(str(value) != "NaT", "Unavailable values require an explicit reason and None")
            return str(value)
        return to_json_compatible(value.item())
    if type(value).__name__ in ("NAType", "NaTType"):
        raise ContractError("Unavailable values require an explicit reason and None")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        _check(math.isfinite(value), "Nonfinite values cannot be serialized")
        return value
    if isinstance(value, (tuple, list)):
        return [to_json_compatible(v) for v in value]
    if isinstance(value, dict):
        _check(all(type(k) is str for k in value), "JSON object keys must be strings")
        return {k: to_json_compatible(v) for k, v in value.items()}
    raise ContractError(f"Unsupported JSON value type {type(value).__name__}")


def to_strict_json(value: Any) -> str:
    return json.dumps(to_json_compatible(value), allow_nan=False, ensure_ascii=False)
