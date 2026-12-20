"""AR-01 contract invariants. No application routing or execution is involved."""

import json
from dataclasses import FrozenInstanceError, replace
from datetime import date

import pytest

from tools import analytical_contracts as c
from tools.analytical_validation import (
    ContractError,
    to_json_compatible,
    to_strict_json,
    validate_intent,
    validate_plan,
    validate_price_evidence,
    validate_result,
    validate_step_quality,
)

POLICY = c.ValidationPolicy("exclude", "exclude", "exclude")
EXPR = c.MultiplyExpression(c.ColumnExpression("Quantity Ordered"), c.ColumnExpression("Price Each"))
SCHEMA = c.DatasetSchema(
    "sales",
    (
        c.ColumnSchema("Product", "categorical"),
        c.ColumnSchema("Quantity Ordered", "numerical", "unit"),
        c.ColumnSchema("Price Each", "numerical", "currency/unit"),
        c.ColumnSchema("Order Date", "datetime"),
    ),
    (c.MetricUnitBinding(EXPR, "currency"),),
)
METRIC = c.MetricDefinition("estimated_revenue", EXPR)
POP = c.RecordPopulation("sales", (), POLICY, ("Product",))
PROV = c.MetricProvenance(EXPR, "currency", POP, "sum")


def ref(step, kind="table"):
    return c.StepOutputRef(step, {"scalar": "value", "analysis": "analysis"}.get(kind, "rows"), kind)


def step(id, op, source, params, policy=None, request="R1"):
    return c.AnalyticalStep(id, request, op, source, params, policy)


def binding(request, **outputs):
    return c.RequestBinding(request, tuple(c.OutputBinding(name, source) for name, source in outputs.items()))


def one_request(operation, outputs, steps, **kwargs):
    request = c.AnalyticalRequest("R1", operation, "ready", outputs=tuple(c.OutputRequest(o) for o in outputs), **kwargs)
    plan = c.AnalyticalPlan("sales", tuple(steps), (binding("R1", **{o: ref(steps[-1].id, "analysis") for o in outputs}),))
    return c.AnalyticalIntent("ready", (request,)), plan


@pytest.fixture
def ranking():
    outputs = (
        c.OutputRequest("ranked_values"),
        c.OutputRequest("shares", c.DenominatorIntent("valid_categorized_records")),
        c.OutputRequest("selected_share", c.DenominatorIntent("valid_categorized_records")),
    )
    request = c.AnalyticalRequest("R1", "ranking", "ready", metric=METRIC, group_by=("Product",),
                                 limit=3, direction="desc", outputs=outputs)
    steps = (
        step("S1", "derive", c.DatasetRef("sales"), c.DeriveParams(METRIC), POLICY),
        step("S2", "filter", ref("S1", "records"), c.PredicateFilterParams((c.Filter("Product", "not_missing"),))),
        step("S3", "aggregate", ref("S2", "records"),
             c.AggregateParams(("Product",), (c.Aggregation("sum", "estimated_revenue", "product_revenue"),)), POLICY),
        step("S4", "share", ref("S3"), c.ShareParams("product_revenue", PROV,
             c.CategorizedRecordsTotal(ref("S2", "records"), "Product", "estimated_revenue", replace(PROV, aggregation="none")),
             "revenue_share")),
        step("S5", "rank", ref("S4"), c.RankParams("product_revenue", "desc", 3)),
        step("S6", "aggregate", ref("S5"), c.AggregateParams((), (c.Aggregation("sum", "revenue_share", "top_three_share"),)), POLICY),
    )
    plan = c.AnalyticalPlan("sales", steps, (binding("R1", ranked_values=ref("S5"), shares=ref("S5"),
                                                   selected_share=ref("S6", "scalar")),))
    return c.AnalyticalIntent("ready", (request,)), plan


def change_step(plan, index, **changes):
    steps = list(plan.steps)
    steps[index] = replace(steps[index], **changes)
    return replace(plan, steps=tuple(steps))


def test_overview():
    intent, plan = one_request("overview", ("overview",), (
        step("S1", "overview", c.DatasetRef("sales"), c.OverviewParams()),
    ))
    validate_plan(plan, intent, SCHEMA)
    with pytest.raises(FrozenInstanceError):
        intent.status = "unsupported"


def test_product_ranking_and_top_three_share(ranking):
    intent, plan = ranking
    validate_plan(plan, intent, SCHEMA)
    assert plan.bindings[0].outputs[-1].source.kind == "scalar"
    assert plan.steps[3].parameters.denominator.provenance.aggregation == "none"


def test_price_anomalies():
    intent, plan = one_request("price_anomalies", ("price_analysis",), (
        step("S1", "price_anomalies", c.OriginalRecordsRef("sales"),
             c.PriceAnomalyParams("Price Each", "Product"), POLICY),
    ), columns=("Price Each", "Product"))
    validate_plan(plan, intent, SCHEMA)


def test_numerical_relationship():
    intent, plan = one_request("relationship", ("relationship",), (
        step("S1", "relationship", c.OriginalRecordsRef("sales"),
             c.RelationshipParams(("Price Each", "Quantity Ordered"), "pearson_spearman"), POLICY),
    ), columns=("Price Each", "Quantity Ordered"))
    validate_plan(plan, intent, SCHEMA)


def test_filtered_aggregation():
    filters = (c.Filter("Quantity Ordered", "gte", 2),)
    request = c.AnalyticalRequest("R1", "aggregate", "ready", metric=c.MetricDefinition("quantity", c.ColumnExpression("Quantity Ordered")),
                                 filters=filters, group_by=("Product",), outputs=(c.OutputRequest("grouped_values"),))
    plan = c.AnalyticalPlan("sales", (step("S1", "aggregate", c.DatasetRef("sales"),
        c.AggregateParams(("Product",), (c.Aggregation("sum", "Quantity Ordered", "quantity"),), filters), POLICY),),
        (binding("R1", grouped_values=ref("S1")),))
    validate_plan(plan, c.AnalyticalIntent("ready", (request,)), SCHEMA)


def test_compound_ranking_and_original_record_price_analysis(ranking):
    intent, plan = ranking
    request = c.AnalyticalRequest("R2", "price_anomalies", "ready", columns=("Price Each", "Product"),
        outputs=(c.OutputRequest("price_analysis"),), scope=c.SelectedKeysScope("R1", "ranked_values", "Product"),
        depends_on=("R1",))
    select = step("S7", "filter", c.OriginalRecordsRef("sales"),
                  c.OriginalSelectionParams(ref("S5"), "Product", "Product"), request="R2")
    analyze = step("S8", "price_anomalies", ref("S7", "records"), c.PriceAnomalyParams("Price Each", "Product"),
                   POLICY, "R2")
    intent = replace(intent, requests=(*intent.requests, request))
    plan = replace(plan, steps=(*plan.steps, select, analyze),
                   bindings=(*plan.bindings, binding("R2", price_analysis=ref("S8", "analysis"))))
    validate_plan(plan, intent, SCHEMA)
    with pytest.raises(ContractError, match="original records"):
        validate_plan(change_step(plan, 6, input=ref("S5")), intent, SCHEMA)


def test_ambiguous_request_has_no_execution_evidence():
    request = c.AnalyticalRequest("R1", "aggregate", "needs_clarification", issues=("Measure required",))
    intent = c.AnalyticalIntent("needs_clarification", (request,))
    validate_intent(intent, SCHEMA)
    result = c.AnalysisResult("needs_clarification", (), (), (), (), (), ("Measure required",), ())
    validate_result(result, intent)
    with pytest.raises(ContractError, match="cannot contain execution"):
        validate_result(replace(result, evidence=(c.Evidence("S1:x", "S1", c.ScalarEvidence("x", 1)),)), intent)
    with pytest.raises(ContractError, match="Unresolved intent"):
        validate_plan(c.AnalyticalPlan("sales", (), ()), intent, SCHEMA)


def test_duplicate_ids_and_dependency_cycles(ranking):
    intent, plan = ranking
    request = intent.requests[0]
    with pytest.raises(ContractError, match="Duplicate request IDs"):
        validate_intent(replace(intent, requests=(request, request)))
    with pytest.raises(ContractError, match="Duplicate step IDs"):
        validate_plan(replace(plan, steps=(*plan.steps, plan.steps[0])), intent, SCHEMA)
    a = replace(request, id="A", depends_on=("B",))
    b = replace(request, id="B", depends_on=("A",))
    with pytest.raises(ContractError, match="cycle"):
        validate_intent(replace(intent, requests=(a, b)))


@pytest.mark.parametrize("source", [ref("missing"), ref("S6"), ref("S1", "scalar"), c.DatasetRef("other")])
def test_unknown_forward_and_wrong_type_references(ranking, source):
    intent, plan = ranking
    with pytest.raises(ContractError):
        validate_plan(change_step(plan, 1, input=source), intent, SCHEMA)


def test_wrong_parameters_and_missing_bindings(ranking):
    intent, plan = ranking
    with pytest.raises(ContractError, match="parameter type"):
        validate_plan(change_step(plan, 0, parameters=c.OverviewParams()), intent, SCHEMA)
    with pytest.raises(ContractError, match="requested outputs"):
        validate_plan(replace(plan, bindings=(binding("R1", ranked_values=ref("S5")),)), intent, SCHEMA)
    with pytest.raises(ContractError, match="output type"):
        validate_plan(replace(plan, bindings=(binding("R1", ranked_values=ref("S5"), shares=ref("S5"),
                      selected_share=ref("S5")),)), intent, SCHEMA)


@pytest.mark.parametrize("bad", [
    replace(PROV, expression=c.ColumnExpression("Price Each")),
    replace(PROV, unit_id="unit"),
    replace(PROV, population=replace(POP, dataset_id="other")),
    replace(PROV, population=replace(POP, policy=c.ValidationPolicy("reject", "exclude", "exclude"))),
    replace(PROV, population=replace(POP, filters=(c.Filter("Quantity Ordered", "gt", 1),))),
    replace(PROV, population=replace(POP, selection=ref("S5"))),
    replace(PROV, aggregation="none"),
])
def test_untrusted_metric_provenance_rejected(ranking, bad):
    intent, plan = ranking
    params = replace(plan.steps[3].parameters, numerator_provenance=bad)
    with pytest.raises(ContractError, match="provenance"):
        validate_plan(change_step(plan, 3, parameters=params), intent, SCHEMA)


def test_top_n_cannot_be_used_as_full_population_denominator(ranking):
    intent, plan = ranking
    # Rank before sharing, then try to pass the selected subset as a grouped total.
    rank = replace(plan.steps[4], input=ref("S3"))
    selected = replace(PROV, population=replace(POP, selection=ref("S5")))
    share = replace(plan.steps[3], input=ref("S5"), parameters=c.ShareParams(
        "product_revenue", selected, c.GroupedResultsTotal(ref("S5"), "product_revenue", selected), "revenue_share"))
    bad = replace(plan, steps=(*plan.steps[:3], rank, share, plan.steps[5]))
    with pytest.raises(ContractError, match="ranked subset"):
        validate_plan(bad, intent, SCHEMA)


def test_denominator_provenance_and_policy_are_verified(ranking):
    intent, plan = ranking
    params = plan.steps[3].parameters
    denom = replace(params.denominator, provenance=replace(params.denominator.provenance, unit_id="wrong"))
    with pytest.raises(ContractError, match="provenance"):
        validate_plan(change_step(plan, 3, parameters=replace(params, denominator=denom)), intent, SCHEMA)
    with pytest.raises(ContractError, match="numeric policies"):
        validate_plan(change_step(plan, 2, policy=c.ValidationPolicy("exclude", "reject", "reject")), intent, SCHEMA)


def test_invalid_filters_and_metrics(ranking):
    intent, _ = ranking
    request = intent.requests[0]
    for changes in (
        {"filters": (c.Filter("Quantity Ordered", "between", (5, 1)),)},
        {"filters": (c.Filter("Product", "gt", 3),)},
        {"metric": c.MetricDefinition("bad", c.ColumnExpression("Product"))},
        {"metric": c.MetricDefinition("bad", c.ColumnExpression("missing"))},
        {"limit": 0},
        {"outputs": (c.OutputRequest("shares"),)},
    ):
        with pytest.raises(ContractError):
            validate_intent(replace(intent, requests=(replace(request, **changes),)), SCHEMA)


def price_evidence():
    screened = c.ProductPriceGroup("Laptop", 10, 100, 100, 100, "screened", 100, 100, True,
                                   (c.PriceCandidate(500, 1),), 1)
    small = c.ProductPriceGroup("Cable", 2, 5, 5, 5, "below_minimum", None, None, True, (), None)
    return c.PriceAnalysisEvidence(12, 100, 5, 500, 0, 0, 0, 10, 1.5, 2, 1, 1, 1, 0, (screened, small))


def test_price_quality_counts_and_screening():
    evidence = price_evidence()
    validate_price_evidence(evidence)
    with pytest.raises(ContractError, match="reconciliation"):
        validate_price_evidence(replace(evidence, eligible_groups=2))
    small = evidence.groups[1]
    with pytest.raises(ContractError, match="Ineligible"):
        validate_price_evidence(replace(evidence, groups=(evidence.groups[0], replace(small, screening_status="screened"))))
    with pytest.raises(ContractError, match="Unscreened"):
        validate_price_evidence(replace(evidence, groups=(evidence.groups[0], replace(small, candidate_count=0))))
    skipped = replace(evidence.groups[0], screening_status="zero_iqr_skipped", lower_fence=None, upper_fence=None,
                      candidates=(), candidate_count=None)
    validate_price_evidence(replace(evidence, groups=(skipped, small), screened_groups=0, zero_iqr_skipped_groups=1,
                                    zero_iqr_policy="skip"))
    with pytest.raises(ContractError, match="zero-IQR"):
        validate_price_evidence(replace(evidence, groups=(skipped, small)))


@pytest.fixture
def results():
    requests = (
        c.AnalyticalRequest("R1", "overview", "ready", outputs=(c.OutputRequest("overview"),)),
        c.AnalyticalRequest("R2", "price_anomalies", "ready", columns=("Price Each", "Product"),
                            outputs=(c.OutputRequest("price_analysis"),)),
    )
    intent = c.AnalyticalIntent("ready", requests)
    plan = c.AnalyticalPlan("sales", (
        step("S1", "overview", c.DatasetRef("sales"), c.OverviewParams()),
        step("S2", "price_anomalies", c.OriginalRecordsRef("sales"), c.PriceAnomalyParams("Price Each", "Product"),
             POLICY, "R2"),
    ), (binding("R1", overview=ref("S1", "analysis")), binding("R2", price_analysis=ref("S2", "analysis"))))
    validate_plan(plan, intent, SCHEMA)
    result = c.AnalysisResult("complete", (
        c.StepOutcome("S1", "R1", "overview", "complete", ("S1:overview",)),
        c.StepOutcome("S2", "R2", "price_anomalies", "complete", ("S2:prices",)),
    ), (
        c.RequestOutputOutcome("R1", "overview", "complete", ("S1:overview",)),
        c.RequestOutputOutcome("R2", "price_analysis", "complete", ("S2:prices",)),
    ), (
        c.Evidence("S1:overview", "S1", c.OverviewEvidence(12, (c.ColumnProfile("Product", "categorical", 0, 2),), 0)),
        c.Evidence("S2:prices", "S2", price_evidence()),
    ), (c.Finding("Two products", ("S1:overview",)),), (), (), ())
    return intent, plan, result


def test_complete_partial_and_failed_results(results):
    intent, plan, result = results
    validate_result(result, intent, plan)
    failed_step = replace(result.steps[1], status="failed", evidence_ids=(), issue="Insufficient prices")
    failed_output = replace(result.outputs[1], status="failed", evidence_ids=(), issue="Insufficient prices")
    partial = replace(result, status="partial", steps=(result.steps[0], failed_step),
                      outputs=(result.outputs[0], failed_output), evidence=result.evidence[:1])
    validate_result(partial, intent, plan)
    with pytest.raises(ContractError, match="Result status"):
        validate_result(replace(partial, status="complete"), intent, plan)
    failed = replace(partial, status="failed", steps=(replace(result.steps[0], status="skipped", evidence_ids=(),
                     issue="Cancelled"), failed_step), outputs=(replace(result.outputs[0], status="skipped",
                     evidence_ids=(), issue="Cancelled"), failed_output), evidence=(), findings=())
    validate_result(failed, intent, plan)
    with pytest.raises(ContractError, match="Result status"):
        validate_result(replace(failed, status="partial"), intent, plan)


def test_evidence_ownership_payload_and_references(results):
    intent, plan, result = results
    bad_results = (
        replace(result, evidence=(*result.evidence, result.evidence[0])),
        replace(result, evidence=(replace(result.evidence[0], step_id="S2"), result.evidence[1])),
        replace(result, evidence=(replace(result.evidence[0], payload=c.ScalarEvidence("x", 1)), result.evidence[1])),
        replace(result, findings=(c.Finding("Unknown", ("S3:missing",)),)),
        replace(result, steps=(replace(result.steps[0], request_id="R2"), result.steps[1])),
        replace(result, outputs=(replace(result.outputs[0], evidence_ids=("S2:prices",)), result.outputs[1])),
    )
    for bad in bad_results:
        with pytest.raises(ContractError):
            validate_result(bad, intent, plan)


def test_quality_reconciliation(results):
    intent, plan, result = results
    quality = c.StepDataQuality("S2", 12, 10, 2, 1, 1, 0, POLICY,
                                (c.ExclusionCount("missing", 1), c.ExclusionCount("invalid_numeric", 1)))
    validate_step_quality(quality)
    validate_result(replace(result, step_quality=(quality,), primary_quality=c.PrimaryQuality("S2", quality)), intent, plan)
    with pytest.raises(ContractError, match="reconcile"):
        validate_step_quality(replace(quality, included_rows=11))
    with pytest.raises(ContractError, match="Exclusion reasons"):
        validate_step_quality(replace(quality, exclusions=()))
    with pytest.raises(ContractError, match="Primary quality"):
        validate_result(replace(result, primary_quality=c.PrimaryQuality("S2", quality)), intent, plan)


def test_unsupported_has_no_execution():
    intent = c.AnalyticalIntent("unsupported", (), issues=("Unsupported request",))
    result = c.AnalysisResult("unsupported", (), (), (), (), (), ("Unsupported request",), ())
    validate_result(result, intent)
    with pytest.raises(ContractError, match="cannot contain execution"):
        validate_result(replace(result, findings=(c.Finding("x", ("S1:x",)),)), intent)


def test_strict_json_conversion():
    value = {"date": date(2026, 1, 2), "contract": c.ScalarEvidence("missing", None, "No valid pairs"),
             "tuple": (1, 2)}
    converted = json.loads(to_strict_json(value))
    assert converted == {"date": "2026-01-02", "contract": {"name": "missing", "value": None,
                         "unavailable_reason": "No valid pairs"}, "tuple": [1, 2]}
    for number in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ContractError, match="Nonfinite"):
            to_strict_json({"value": number})
    with pytest.raises(ContractError, match="keys"):
        to_json_compatible({1: "value"})


def test_numpy_and_pandas_scalar_serialization():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    assert to_json_compatible((np.int64(3), np.float64(1.5), pd.Timestamp("2026-01-02"))) == [
        3, 1.5, "2026-01-02T00:00:00"]
    assert to_json_compatible(np.datetime64("2026-01-02T12:00:00", "ns")) == "2026-01-02T12:00:00.000000000"
    for value in (np.float64("nan"), pd.NA, pd.NaT, np.datetime64("NaT", "ns")):
        with pytest.raises(ContractError):
            to_strict_json(value)


def test_requested_ranking_parameters_must_match(ranking):
    intent, plan = ranking
    with pytest.raises(ContractError, match="Ranking parameters"):
        validate_plan(change_step(plan, 4, parameters=c.RankParams("product_revenue", "asc", 3)), intent, SCHEMA)


@pytest.mark.parametrize("same_metric", [True, False])
def test_selected_share_checks_exact_column(ranking, same_metric):
    intent, plan = ranking
    if same_metric:
        extra = step("S4b", "share", ref("S4"), c.ShareParams(
            "product_revenue", PROV, c.GroupedResultsTotal(ref("S3"), "product_revenue", PROV), "grouped_share"))
        valid = replace(plan, steps=(*plan.steps[:4], extra, *plan.steps[4:]))
        valid = change_step(valid, 5, input=ref("S4b"))
        validate_plan(valid, intent, SCHEMA)
        bad = change_step(valid, 6, parameters=c.AggregateParams((), (
            c.Aggregation("sum", "grouped_share", "top_three_share"),)))
        with pytest.raises(ContractError, match="share denominator or metric"):
            validate_plan(bad, intent, SCHEMA)
        return
    price = c.MetricProvenance(c.ColumnExpression("Price Each"), "currency/unit", POP, "sum")
    aggregate = replace(plan.steps[2].parameters, metrics=(
        c.Aggregation("sum", "estimated_revenue", "product_revenue"),
        c.Aggregation("sum", "Price Each", "price_total"),
    ))
    extra = step("S4b", "share", ref("S4"), c.ShareParams(
        "price_total", price, c.GroupedResultsTotal(ref("S3"), "price_total", price), "price_share"))
    valid = change_step(plan, 2, parameters=aggregate)
    valid = replace(valid, steps=(*valid.steps[:4], extra, *valid.steps[4:]))
    valid = change_step(valid, 5, input=ref("S4b"))
    validate_plan(valid, intent, SCHEMA)
    bad = change_step(valid, 6, parameters=c.AggregateParams((), (
        c.Aggregation("sum", "price_share", "top_three_share"),)))
    with pytest.raises(ContractError, match="share denominator or metric"):
        validate_plan(bad, intent, SCHEMA)


def test_original_selection_must_target_price_product(ranking):
    intent, plan = ranking
    schema = replace(SCHEMA, columns=(*SCHEMA.columns, c.ColumnSchema("Region", "categorical"),
                                      c.ColumnSchema("SKU", "categorical")))
    request = c.AnalyticalRequest("R2", "price_anomalies", "ready", columns=("Price Each", "SKU"),
        outputs=(c.OutputRequest("price_analysis"),), scope=c.SelectedKeysScope("R1", "ranked_values", "Product"),
        depends_on=("R1",))
    select = step("S7", "filter", c.OriginalRecordsRef("sales"),
                  c.OriginalSelectionParams(ref("S5"), "Product", "SKU"), request="R2")
    analyze = step("S8", "price_anomalies", ref("S7", "records"), c.PriceAnomalyParams("Price Each", "SKU"),
                   POLICY, "R2")
    intent = replace(intent, requests=(*intent.requests, request))
    plan = replace(plan, steps=(*plan.steps, select, analyze),
                   bindings=(*plan.bindings, binding("R2", price_analysis=ref("S8", "analysis"))))
    validate_plan(plan, intent, schema)  # Different key names are legitimate.
    bad = change_step(plan, 6, parameters=c.OriginalSelectionParams(ref("S5"), "Product", "Region"))
    with pytest.raises(ContractError, match="selection column"):
        validate_plan(bad, intent, schema)


def test_grouping_keys_restrict_effective_population(ranking):
    intent, plan = ranking
    schema = replace(SCHEMA, columns=(*SCHEMA.columns, c.ColumnSchema("Region", "categorical")))
    # S3 groups by Product; S3b groups by Region from the same source.
    other = step("S3b", "aggregate", ref("S2", "records"),
                 c.AggregateParams(("Region",), (c.Aggregation("sum", "estimated_revenue", "region_revenue"),)), POLICY)
    bad = replace(plan, steps=(*plan.steps[:3], other, *plan.steps[3:]))
    region_prov = replace(PROV, population=replace(POP, required_nonmissing=("Product", "Region")))
    bad = change_step(bad, 4, parameters=c.ShareParams(
        "product_revenue", PROV, c.GroupedResultsTotal(ref("S3b"), "region_revenue", region_prov), "revenue_share"))
    with pytest.raises(ContractError, match="populations"):
        validate_plan(bad, intent, schema)
    reject_missing = change_step(plan, 2, policy=c.ValidationPolicy("reject", "exclude", "exclude"))
    with pytest.raises(ContractError, match="exclude missing group keys"):
        validate_plan(reject_missing, intent, SCHEMA)


def test_row_and_sum_share_provenance_compatible_after_group_exclusion(ranking):
    intent, plan = ranking
    # Grouping itself supplies the nonmissing Product restriction.
    plan = change_step(plan, 2, input=ref("S1", "records"))
    validate_plan(plan, intent, SCHEMA)
    assert plan.steps[3].parameters.numerator_provenance.aggregation == "sum"
    assert plan.steps[3].parameters.denominator.provenance.aggregation == "none"
