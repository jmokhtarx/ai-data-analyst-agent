"""Deterministic semantic checks for candidate AR-02 intents and plans."""

from collections import Counter
from dataclasses import dataclass, fields, is_dataclass

from tools import analytical_contracts as c
from tools.analytical_corpus import SCHEMA, EvaluationCase
from tools.analytical_validation import ContractError, validate_intent, validate_plan


@dataclass(frozen=True)
class EvaluationFailure:
    dimension: str
    location: str
    message: str


@dataclass(frozen=True)
class EvaluationResult:
    failures: tuple[EvaluationFailure, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def _normalize(value, requests, steps, aliases):
    """Compare meaning while ignoring local IDs, metric names and output aliases."""
    if isinstance(value, c.StepOutputRef):
        return ("step", steps[value.step_id], value.output_name, value.kind)
    if isinstance(value, (c.DatasetRef, c.OriginalRecordsRef)):
        return (type(value).__name__, value.dataset_id)
    if isinstance(value, c.SelectedKeysScope):
        return ("selected", requests[value.request_id], value.output_name, aliases.get(value.key_column, value.key_column))
    if isinstance(value, c.DenominatorIntent):
        return (value.basis, requests[value.request_id] if value.request_id is not None else None, value.output_name)
    if isinstance(value, c.MetricDefinition):
        return ("metric", _normalize(value.expression, requests, steps, aliases))
    if isinstance(value, c.Aggregation):
        return ("aggregation", value.op, aliases.get(value.column, value.column), value.value)
    if isinstance(value, c.ShareParams):
        return ("share", aliases.get(value.numerator_column, value.numerator_column),
                _normalize(value.numerator_provenance, requests, steps, aliases),
                _normalize(value.denominator, requests, steps, aliases))
    if isinstance(value, (c.RankParams, c.GroupedResultsTotal, c.SelectedResultsTotal, c.CategorizedRecordsTotal)):
        return (type(value).__name__, tuple(
            (f.name, aliases.get(getattr(value, f.name), getattr(value, f.name))
             if f.name in ("column", "metric_column")
             else _normalize(getattr(value, f.name), requests, steps, aliases)) for f in fields(value)))
    if is_dataclass(value):
        return (type(value).__name__, tuple((f.name, _normalize(getattr(value, f.name), requests, steps, aliases))
                                            for f in fields(value)))
    if isinstance(value, tuple):
        return tuple(_normalize(v, requests, steps, aliases) for v in value)
    return value


def _intent_view(intent):
    ids = {r.id: i for i, r in enumerate(intent.requests)}
    result = []
    for r in intent.requests:
        result.append({
            "operation": r.operation, "status": r.status, "columns": r.columns,
            "metric": _normalize(r.metric, ids, {}, {}),
            "filters": tuple(sorted((_normalize(f, ids, {}, {}) for f in r.filters), key=repr)),
            "groups": r.group_by, "limit": r.limit, "direction": r.direction,
            "outputs": tuple(sorted(((o.name, _normalize(o.denominator, ids, {}, {})) for o in r.outputs), key=repr)),
            "scope": _normalize(r.scope, ids, {}, {}),
            "dependencies": tuple(sorted(ids[d] for d in r.depends_on)),
            "has_issue": bool(r.issues),
        })
    return intent.status, result


def _references(value, requests, steps):
    if isinstance(value, (c.StepOutputRef, c.DatasetRef, c.OriginalRecordsRef)):
        return (_normalize(value, requests, steps, {}),)
    if is_dataclass(value):
        return tuple(ref for f in fields(value) for ref in _references(getattr(value, f.name), requests, steps))
    if isinstance(value, tuple):
        return tuple(ref for item in value for ref in _references(item, requests, steps))
    return ()


def _plan_view(intent, plan):
    requests = {r.id: i for i, r in enumerate(intent.requests)}
    steps, occurrences = {}, Counter()
    for step in plan.steps:
        base = (requests[step.request_id], step.operation)
        steps[step.id] = (*base, occurrences[base])
        occurrences[base] += 1
    aliases_by_step, views = {}, {}
    for step in plan.steps:
        token = steps[step.id]
        aliases = dict(aliases_by_step.get(step.input.step_id, {})) if isinstance(step.input, c.StepOutputRef) else {}
        params = step.parameters
        views[token] = {
            "input": _normalize(step.input, requests, steps, aliases),
            "parameters": _normalize(params, requests, steps, aliases),
            "policy": step.policy,
            "references": _references((step.input, params), requests, steps),
        }
        names = ()
        if isinstance(params, c.DeriveParams):
            names = (params.metric.name,)
        elif isinstance(params, c.AggregateParams):
            names = tuple(m.alias for m in params.metrics)
        elif isinstance(params, c.ShareParams):
            names = (params.output_column,)
        for index, name in enumerate(names):
            aliases[name] = ("alias", token, index)
        aliases_by_step[step.id] = aliases
    bindings = {(requests[b.request_id], o.name): _normalize(o.source, requests, steps, {})
                for b in plan.bindings for o in b.outputs}
    order = tuple(steps[step.id] for step in plan.steps)
    return views, bindings, order


def evaluate_case(case: EvaluationCase, intent: c.AnalyticalIntent, plan: c.AnalyticalPlan | None,
                  schema: c.DatasetSchema = SCHEMA) -> EvaluationResult:
    """Evaluate a candidate against a curated case without executing or generating a plan."""
    failures = []

    def compare(dimension, location, expected, actual):
        if expected != actual:
            failures.append(EvaluationFailure(dimension, location, f"Expected {expected!r}; received {actual!r}"))

    try:
        validate_intent(intent, schema)
    except (ContractError, TypeError, AttributeError) as exc:
        return EvaluationResult((EvaluationFailure("intent", "validation", str(exc)),))
    expected_status, expected_requests = _intent_view(case.intent)
    actual_status, actual_requests = _intent_view(intent)
    compare("intent", "status", expected_status, actual_status)
    compare("intent", "request count", len(expected_requests), len(actual_requests))
    for i, (expected, actual) in enumerate(zip(expected_requests, actual_requests)):
        for field in expected:
            dimension = "dependencies" if field in ("dependencies", "scope") else "intent"
            compare(dimension, f"request[{i}].{field}", expected[field], actual[field])
    if case.plan is None:
        if plan is not None:
            failures.append(EvaluationFailure("clarification", "plan", "Unresolved requests must not have an executable plan"))
        return EvaluationResult(tuple(failures))
    if plan is None:
        failures.append(EvaluationFailure("steps", "plan", "A ready case requires an executable plan"))
        return EvaluationResult(tuple(failures))
    try:
        validate_plan(plan, intent, schema)
    except (ContractError, TypeError, AttributeError) as exc:
        failures.append(EvaluationFailure("references", "plan validation", str(exc)))
        return EvaluationResult(tuple(failures))
    expected_steps, expected_bindings, expected_order = _plan_view(case.intent, case.plan)
    actual_steps, actual_bindings, actual_order = _plan_view(intent, plan)
    compare("steps", "operations and occurrences", sorted(expected_steps), sorted(actual_steps))
    compare("step ordering", "plan order", expected_order, actual_order)
    for token in sorted(expected_steps.keys() & actual_steps.keys()):
        for field in expected_steps[token]:
            dimension = "references" if field in ("input", "references") else "parameters"
            compare(dimension, f"{token}.{field}", expected_steps[token][field], actual_steps[token][field])
    compare("output bindings", "requested outputs", expected_bindings, actual_bindings)
    return EvaluationResult(tuple(failures))
