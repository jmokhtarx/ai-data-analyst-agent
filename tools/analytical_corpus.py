"""Curated question-to-plan examples for AR-02. These are fixtures, not a planner."""

from dataclasses import dataclass

from tools import analytical_contracts as c


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    intent: c.AnalyticalIntent
    plan: c.AnalyticalPlan | None
    rationale: str


SCHEMA = c.DatasetSchema("april_sales", (
    c.ColumnSchema("Product", "categorical"),
    c.ColumnSchema("Price Each", "numerical", "currency/unit"),
    c.ColumnSchema("Quantity Ordered", "numerical", "unit"),
    c.ColumnSchema("Order Date", "datetime"),
    c.ColumnSchema("Region", "categorical"),
), (c.MetricUnitBinding(c.MultiplyExpression(c.ColumnExpression("Quantity Ordered"),
                                             c.ColumnExpression("Price Each")), "currency"),))
POLICY = c.ValidationPolicy("exclude", "exclude", "exclude")
REVENUE = c.MetricDefinition("estimated_revenue", SCHEMA.metric_units[0].expression)
QUANTITY = c.MetricDefinition("quantity", c.ColumnExpression("Quantity Ordered"))
POP = c.RecordPopulation(SCHEMA.dataset_id, (), POLICY, ("Product",))
REVENUE_SUM = c.MetricProvenance(REVENUE.expression, "currency", POP, "sum")


def _ref(id, kind="table"):
    return c.StepOutputRef(id, {"scalar": "value", "analysis": "analysis"}.get(kind, "rows"), kind)


def _step(id, op, source, params, policy=None, request="R1"):
    return c.AnalyticalStep(id, request, op, source, params, policy)


def _binding(request, **outputs):
    return c.RequestBinding(request, tuple(c.OutputBinding(name, source) for name, source in outputs.items()))


def _ranking():
    outputs = (c.OutputRequest("ranked_values"),
               c.OutputRequest("shares", c.DenominatorIntent("valid_categorized_records")),
               c.OutputRequest("selected_share", c.DenominatorIntent("valid_categorized_records")))
    request = c.AnalyticalRequest("R1", "ranking", "ready", metric=REVENUE, group_by=("Product",),
                                  limit=3, direction="desc", outputs=outputs)
    row = c.MetricProvenance(REVENUE.expression, "currency", POP, "none")
    steps = (
        _step("S1", "derive", c.DatasetRef(SCHEMA.dataset_id), c.DeriveParams(REVENUE), POLICY),
        _step("S2", "aggregate", _ref("S1", "records"),
              c.AggregateParams(("Product",), (c.Aggregation("sum", REVENUE.name, "product_revenue"),)), POLICY),
        _step("S3", "share", _ref("S2"), c.ShareParams("product_revenue", REVENUE_SUM,
              c.CategorizedRecordsTotal(_ref("S1", "records"), "Product", REVENUE.name, row), "revenue_share")),
        _step("S4", "rank", _ref("S3"), c.RankParams("product_revenue", "desc", 3)),
        _step("S5", "aggregate", _ref("S4"),
              c.AggregateParams((), (c.Aggregation("sum", "revenue_share", "top_three_share"),)), POLICY),
    )
    return c.AnalyticalIntent("ready", (request,)), c.AnalyticalPlan(SCHEMA.dataset_id, steps, (
        _binding("R1", ranked_values=_ref("S4"), shares=_ref("S4"), selected_share=_ref("S5", "scalar")),))


def _single(request, operation, parameters, *, policy=None, source=None):
    step = _step("S1", operation, source or c.OriginalRecordsRef(SCHEMA.dataset_id), parameters, policy)
    output = request.outputs[0].name
    return c.AnalyticalIntent("ready", (request,)), c.AnalyticalPlan(SCHEMA.dataset_id, (step,), (
        _binding("R1", **{output: _ref("S1", "analysis")}),))


def _overview():
    request = c.AnalyticalRequest("R1", "overview", "ready", outputs=(c.OutputRequest("overview"),))
    return _single(request, "overview", c.OverviewParams(), source=c.DatasetRef(SCHEMA.dataset_id))


def _prices():
    request = c.AnalyticalRequest("R1", "price_anomalies", "ready", columns=("Price Each", "Product"),
                                  outputs=(c.OutputRequest("price_analysis"),))
    return _single(request, "price_anomalies", c.PriceAnomalyParams("Price Each", "Product"), policy=POLICY)


def _relationship():
    cols = ("Price Each", "Quantity Ordered")
    request = c.AnalyticalRequest("R1", "relationship", "ready", columns=cols,
                                  outputs=(c.OutputRequest("relationship"),))
    return _single(request, "relationship", c.RelationshipParams(cols, "pearson_spearman"), policy=POLICY)


def _filtered():
    filters = (c.Filter("Quantity Ordered", "gte", 2),)
    request = c.AnalyticalRequest("R1", "aggregate", "ready", metric=QUANTITY, filters=filters,
                                  group_by=("Product",), outputs=(c.OutputRequest("grouped_values"),))
    step = _step("S1", "aggregate", c.DatasetRef(SCHEMA.dataset_id), c.AggregateParams(
        ("Product",), (c.Aggregation("sum", "Quantity Ordered", "quantity_total"),), filters), POLICY)
    return c.AnalyticalIntent("ready", (request,)), c.AnalyticalPlan(SCHEMA.dataset_id, (step,), (
        _binding("R1", grouped_values=_ref("S1")),))


def _price_totals():
    metric = c.MetricDefinition("unit_price", c.ColumnExpression("Price Each"))
    request = c.AnalyticalRequest("R1", "aggregate", "ready", metric=metric, group_by=("Product",),
                                  outputs=(c.OutputRequest("grouped_values"),))
    step = _step("S1", "aggregate", c.DatasetRef(SCHEMA.dataset_id), c.AggregateParams(
        ("Product",), (c.Aggregation("sum", "Price Each", "price_total"),)), POLICY)
    return c.AnalyticalIntent("ready", (request,)), c.AnalyticalPlan(SCHEMA.dataset_id, (step,), (
        _binding("R1", grouped_values=_ref("S1")),))


def _compound():
    intent, plan = _ranking()
    request = c.AnalyticalRequest("R2", "price_anomalies", "ready", columns=("Price Each", "Product"),
        outputs=(c.OutputRequest("price_analysis"),), scope=c.SelectedKeysScope("R1", "ranked_values", "Product"),
        depends_on=("R1",))
    steps = (
        _step("S6", "filter", c.OriginalRecordsRef(SCHEMA.dataset_id),
              c.OriginalSelectionParams(_ref("S4"), "Product", "Product"), request="R2"),
        _step("S7", "price_anomalies", _ref("S6", "records"),
              c.PriceAnomalyParams("Price Each", "Product"), POLICY, "R2"),
    )
    return (c.AnalyticalIntent("ready", (*intent.requests, request)),
            c.AnalyticalPlan(SCHEMA.dataset_id, (*plan.steps, *steps),
                             (*plan.bindings, _binding("R2", price_analysis=_ref("S7", "analysis")))))


def _unresolved(status, operation, issue):
    request = c.AnalyticalRequest("R1", operation, status, issues=(issue,))
    return c.AnalyticalIntent(status, (request,)), None


def _cases():
    # Each group shares a reviewed expectation. Wording is never used to infer a plan.
    groups = (
        ("overview", _overview(), "Describes the dataset without requiring a measure.", (
            "Describe this dataset.", "What does this data represent?", "Give me an overview of the data.",
            "What information does this dataset contain?")),
        ("ranking", _ranking(), "Ranks estimated line revenue and uses all categorized revenue for shares.", (
            "Which three products contribute most to estimated revenue, and what are their individual and combined shares?",
            "Top 3 products by quantity times price, with each percentage and their combined share of revenue.",
            "Show the three revenue leaders, their shares, and the share they account for together.",
            "Rank products by estimated revenue descending, with each share and the top-three share.")),
        ("prices", _prices(), "Screens prices within each product rather than ranking expensive products.", (
            "Are there unusual product prices? Distinguish legitimate expensive products from potential data errors.",
            "Which products have suspicious prices?", "Identify potential price errors within each product.",
            "Are expensive products genuine outliers compared with their own prices?")),
        ("relationship", _relationship(), "Compares two numerical columns using correlation on original records.", (
            "What is the relationship between Price Each and Quantity Ordered?",
            "Calculate Pearson and Spearman correlation for price and quantity ordered.",
            "Does Price Each move with Quantity Ordered?", "How strongly are quantity ordered and price each related?")),
        ("filtered", _filtered(), "Sums quantity by product only for records with quantity at least two.", (
            "Sum Quantity Ordered by Product for rows where Quantity Ordered is at least 2.",
            "By product, total the quantities for orders with 2 or more units.",
            "Only keep quantity >= 2, then show total quantity per product.",
            "For records with at least two units, how many units are ordered per product?")),
        ("price-total", _price_totals(), "Sums unit-price values by product. This does not perform within-product anomaly screening.", (
            "What is the total of Price Each for each product?",
            "Sum the listed prices by product.",
            "Compare product totals for Price Each.",
            "For each product, add up the Price Each values.")),
        ("compound", _compound(), "Ranks revenue first, then screens original records for those products.", (
            "Find the top three products by estimated revenue and their shares, then check their prices for anomalies.",
            "Rank products by revenue with their shares and combined share, then investigate prices for the top 3 only.",
            "For the three biggest products by quantity times price, show revenue shares and analyze price anomalies.",
            "Show the top three revenue products and their combined share, then examine their price outliers.")),
        ("clarify", _unresolved("needs_clarification", "aggregate", "Measure and calculation required"),
         "The measure and calculation are unspecified.", (
            "Calculate it.", "What is the total?", "Summarize the number for me.", "Give me the average of that.")),
        ("unsupported", _unresolved("unsupported", "insights", "Forecasting is not represented"),
         "Forecasting is outside the approved operations.", (
            "Forecast next year's revenue.", "Predict sales for next month.",
            "Train a model to forecast demand.")),
    )
    return tuple(EvaluationCase(f"{name}-{i:02}", question, intent, plan, rationale)
                 for name, (intent, plan), rationale, questions in groups
                 for i, question in enumerate(questions, 1))


CASES = _cases()
