"""AR-02 corpus and evaluator tests. No model or application calls."""

from dataclasses import replace

import pytest

from tools import analytical_contracts as c
from tools.analytical_corpus import CASES, SCHEMA
from tools.analytical_evaluation import evaluate_case
from tools.analytical_validation import validate_intent, validate_plan


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_curated_cases_are_valid_and_evaluate_deterministically(case):
    validate_intent(case.intent, SCHEMA)
    if case.plan is not None:
        validate_plan(case.plan, case.intent, SCHEMA)
    first = evaluate_case(case, case.intent, case.plan)
    assert first.passed, first.failures
    assert evaluate_case(case, case.intent, case.plan) == first


def test_corpus_has_unique_ids_and_all_scenarios():
    assert len({case.id for case in CASES}) == len(CASES)
    assert {case.id.split("-")[0] for case in CASES} == {
        "overview", "ranking", "prices", "relationship", "filtered", "price", "compound", "clarify", "unsupported"}
    assert all(case.question and case.rationale for case in CASES)
    assert all(sum(case.id.startswith(name + "-") for case in CASES) >= 3
               for name in ("overview", "ranking", "prices", "relationship", "filtered", "compound", "clarify"))


def case_named(name):
    return next(case for case in CASES if case.id == name + "-01")


def test_parameter_failure_is_explained():
    case = case_named("overview")
    step = replace(case.plan.steps[0], parameters=c.OverviewParams(include_columns=False))
    result = evaluate_case(case, case.intent, replace(case.plan, steps=(step,)))
    assert not result.passed
    assert any(f.dimension == "parameters" and "parameters" in f.location for f in result.failures)


def test_intent_and_reference_failures_are_reported():
    case = case_named("relationship")
    request = replace(case.intent.requests[0], columns=("Quantity Ordered", "Price Each"))
    result = evaluate_case(case, replace(case.intent, requests=(request,)), case.plan)
    assert {f.dimension for f in result.failures} >= {"intent", "references"}
    assert any("columns" in f.location or "columns mismatch" in f.message for f in result.failures)

    case = case_named("compound")
    steps = list(case.plan.steps)
    steps[-1] = replace(steps[-1], input=c.StepOutputRef("missing", "rows", "records"))
    result = evaluate_case(case, case.intent, replace(case.plan, steps=tuple(steps)))
    assert not result.passed
    assert any("Unknown or forward reference" in f.message for f in result.failures)


def test_dependencies_and_binding_failures():
    case = case_named("compound")
    requests = (*case.intent.requests[:1], replace(case.intent.requests[1], depends_on=()))
    result = evaluate_case(case, replace(case.intent, requests=requests), case.plan)
    assert not result.passed
    assert "dependency" in result.failures[0].message

    bindings = list(case.plan.bindings)
    bindings[0] = replace(bindings[0], outputs=bindings[0].outputs[:-1])
    result = evaluate_case(case, case.intent, replace(case.plan, bindings=tuple(bindings)))
    assert not result.passed
    assert any("requested outputs" in f.message for f in result.failures)


def test_order_matters_for_dependent_analysis():
    case = case_named("compound")
    steps = list(case.plan.steps)
    # Put price analysis before its original-record selection step.
    steps[-2], steps[-1] = steps[-1], steps[-2]
    result = evaluate_case(case, case.intent, replace(case.plan, steps=tuple(steps)))
    assert not result.passed
    assert any(f.dimension in ("references", "step ordering") for f in result.failures)


@pytest.mark.parametrize("name", ["clarify", "unsupported"])
def test_unresolved_cases_reject_executable_plans(name):
    case = case_named(name)
    result = evaluate_case(case, case.intent, case_named("overview").plan)
    assert not result.passed
    assert result.failures[0].dimension == "clarification"


def test_similar_price_questions_keep_distinct_operations():
    anomaly = case_named("prices")
    total = case_named("price-total")
    assert anomaly.intent.requests[0].operation == "price_anomalies"
    assert total.intent.requests[0].operation == "aggregate"
    assert evaluate_case(total, total.intent, total.plan).passed


def test_local_ids_and_aliases_do_not_affect_comparison():
    case = case_named("ranking")
    request = replace(case.intent.requests[0], id="request", metric=replace(case.intent.requests[0].metric, name="rev"))
    intent = replace(case.intent, requests=(request,))
    id_map = {step.id: "new_" + step.id for step in case.plan.steps}
    alias_map = {"estimated_revenue": "rev", "product_revenue": "product_sum",
                 "revenue_share": "fraction", "top_three_share": "combined"}

    def rewrite(value):
        if isinstance(value, c.StepOutputRef):
            return replace(value, step_id=id_map[value.step_id])
        if isinstance(value, c.MetricDefinition):
            return replace(value, name=alias_map.get(value.name, value.name))
        if isinstance(value, c.Aggregation):
            return replace(value, column=alias_map.get(value.column, value.column), alias=alias_map.get(value.alias, value.alias))
        if isinstance(value, c.DeriveParams):
            return replace(value, metric=rewrite(value.metric))
        if isinstance(value, c.AggregateParams):
            return replace(value, metrics=tuple(map(rewrite, value.metrics)))
        if isinstance(value, c.ShareParams):
            return replace(value, numerator_column=alias_map.get(value.numerator_column, value.numerator_column),
                           denominator=rewrite(value.denominator), output_column=alias_map[value.output_column])
        if isinstance(value, c.CategorizedRecordsTotal):
            return replace(value, records=rewrite(value.records), metric_column=alias_map[value.metric_column])
        if isinstance(value, c.RankParams):
            return replace(value, column=alias_map[value.column])
        return value

    steps = tuple(replace(step, id=id_map[step.id], request_id="request", input=rewrite(step.input),
                          parameters=rewrite(step.parameters)) for step in case.plan.steps)
    binding = c.RequestBinding("request", tuple(replace(o, source=rewrite(o.source)) for o in case.plan.bindings[0].outputs))
    result = evaluate_case(case, intent, replace(case.plan, steps=steps, bindings=(binding,)))
    assert result.passed, result.failures
