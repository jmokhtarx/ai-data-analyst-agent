"""AR-01 analytical contracts. These types do not execute analyses."""

from dataclasses import dataclass
from typing import Literal

Scalar = str | int | float | bool | None
IntentStatus = Literal["ready", "needs_clarification", "unsupported"]
RequestOperation = Literal["overview", "aggregate", "ranking", "selection", "relationship", "price_anomalies", "insights"]
StepOperation = Literal["overview", "filter", "select", "derive", "aggregate", "rank", "share", "relationship", "price_anomalies", "insights"]
RequestedOutput = Literal["overview", "grouped_values", "aggregate_values", "scalar", "selected_rows", "ranked_values", "shares", "selected_share", "relationship", "price_analysis", "insights"]
ResultStatus = Literal["complete", "partial", "needs_clarification", "unsupported", "failed"]
StepStatus = Literal["complete", "failed", "skipped"]
OutputStatus = StepStatus
ShareBasis = Literal["valid_categorized_records", "grouped_results", "selected_results", "earlier_result"]
PriceScreenStatus = Literal["screened", "below_minimum", "zero_iqr_skipped"]
AggregationOperation = Literal["sum", "mean", "median", "min", "max", "count", "distinct_count", "std", "percentage"]


@dataclass(frozen=True)
class ColumnExpression:
    column: str


@dataclass(frozen=True)
class MultiplyExpression:
    left: ColumnExpression
    right: ColumnExpression


@dataclass(frozen=True)
class RowCountExpression:
    """Count dataset records without binding the metric to a column."""


MetricExpression = ColumnExpression | MultiplyExpression | RowCountExpression


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    expression: MetricExpression


FilterOperator = Literal["eq", "ne", "gt", "gte", "lt", "lte", "between", "is_missing", "not_missing"]


@dataclass(frozen=True)
class Filter:
    column: str
    op: FilterOperator
    value: Scalar | tuple[Scalar, Scalar] = None


@dataclass(frozen=True)
class DatasetRef:
    dataset_id: str


@dataclass(frozen=True)
class OriginalRecordsRef:
    dataset_id: str


@dataclass(frozen=True)
class StepOutputRef:
    step_id: str
    output_name: Literal["rows", "value", "analysis"]
    kind: Literal["table", "records", "scalar", "analysis"]


@dataclass(frozen=True)
class DatasetScope:
    pass


@dataclass(frozen=True)
class SelectedKeysScope:
    request_id: str
    output_name: RequestedOutput
    key_column: str


@dataclass(frozen=True)
class DenominatorIntent:
    basis: ShareBasis
    request_id: str | None = None
    output_name: RequestedOutput | None = None


@dataclass(frozen=True)
class OutputRequest:
    name: RequestedOutput
    denominator: DenominatorIntent | None = None


@dataclass(frozen=True)
class AnalyticalRequest:
    id: str
    operation: RequestOperation
    status: IntentStatus
    columns: tuple[str, ...] = ()
    metric: MetricDefinition | None = None
    filters: tuple[Filter, ...] = ()
    group_by: tuple[str, ...] = ()
    limit: int | None = None
    direction: Literal["asc", "desc"] | None = None
    outputs: tuple[OutputRequest, ...] = ()
    scope: DatasetScope | SelectedKeysScope = DatasetScope()
    depends_on: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()
    metrics: tuple[MetricDefinition, ...] = ()
    sort_by: str | None = None


@dataclass(frozen=True)
class AnalyticalIntent:
    status: IntentStatus
    requests: tuple[AnalyticalRequest, ...]
    context_reference: str | None = None
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationPolicy:
    missing: Literal["exclude", "reject"]
    invalid_numeric: Literal["exclude", "reject"]
    nonfinite: Literal["exclude", "reject"]


@dataclass(frozen=True)
class RecordPopulation:
    dataset_id: str
    filters: tuple[Filter, ...]
    policy: ValidationPolicy
    required_nonmissing: tuple[str, ...] = ()
    selection: StepOutputRef | None = None


@dataclass(frozen=True)
class MetricProvenance:
    expression: MetricExpression
    unit_id: str | None
    population: RecordPopulation
    aggregation: Literal["none", "sum"]


@dataclass(frozen=True)
class CategorizedRecordsTotal:
    records: DatasetRef | OriginalRecordsRef | StepOutputRef
    category_column: str
    metric_column: str
    provenance: MetricProvenance


@dataclass(frozen=True)
class GroupedResultsTotal:
    table: StepOutputRef
    metric_column: str
    provenance: MetricProvenance


@dataclass(frozen=True)
class SelectedResultsTotal:
    table: StepOutputRef
    metric_column: str
    provenance: MetricProvenance


@dataclass(frozen=True)
class EarlierScalar:
    value: StepOutputRef
    provenance: MetricProvenance


Denominator = CategorizedRecordsTotal | GroupedResultsTotal | SelectedResultsTotal | EarlierScalar


@dataclass(frozen=True)
class OverviewParams:
    include_columns: bool = True
    include_quality: bool = True


@dataclass(frozen=True)
class PredicateFilterParams:
    conditions: tuple[Filter, ...]


@dataclass(frozen=True)
class OriginalSelectionParams:
    keys: StepOutputRef
    key_column: str
    original_column: str


@dataclass(frozen=True)
class DeriveParams:
    metric: MetricDefinition


@dataclass(frozen=True)
class Aggregation:
    op: AggregationOperation
    column: str | None
    alias: str
    value: Scalar = None


@dataclass(frozen=True)
class DateGroup:
    column: str
    frequency: Literal["day", "month", "year"]


@dataclass(frozen=True)
class AggregateParams:
    group_by: tuple[str, ...]
    metrics: tuple[Aggregation, ...]
    filters: tuple[Filter, ...] = ()
    date_group: DateGroup | None = None


@dataclass(frozen=True)
class SelectParams:
    columns: tuple[str, ...]
    filters: tuple[Filter, ...] = ()
    sort_column: str | None = None
    direction: Literal["asc", "desc"] | None = None
    limit: int | None = None


@dataclass(frozen=True)
class RankParams:
    column: str
    direction: Literal["asc", "desc"]
    limit: int
    tie_policy: Literal["stable_limit"] = "stable_limit"


@dataclass(frozen=True)
class ShareParams:
    numerator_column: str
    numerator_provenance: MetricProvenance
    denominator: Denominator
    output_column: str


@dataclass(frozen=True)
class RelationshipParams:
    columns: tuple[str, str]
    method: Literal["auto", "pearson_spearman"] = "auto"


@dataclass(frozen=True)
class PriceAnomalyParams:
    price_column: str
    product_column: str
    minimum_group_size: int = 10
    iqr_multiplier: float = 1.5
    zero_iqr_policy: Literal["report_deviations", "skip"] = "report_deviations"


@dataclass(frozen=True)
class InsightsParams:
    focus_columns: tuple[str, ...] = ()


StepParameters = (OverviewParams | PredicateFilterParams | OriginalSelectionParams | SelectParams | DeriveParams
                  | AggregateParams | RankParams | ShareParams | RelationshipParams | PriceAnomalyParams | InsightsParams)
InputRef = DatasetRef | OriginalRecordsRef | StepOutputRef


@dataclass(frozen=True)
class AnalyticalStep:
    id: str
    request_id: str
    operation: StepOperation
    input: InputRef
    parameters: StepParameters
    policy: ValidationPolicy | None = None


@dataclass(frozen=True)
class OutputBinding:
    name: RequestedOutput
    source: StepOutputRef


@dataclass(frozen=True)
class RequestBinding:
    request_id: str
    outputs: tuple[OutputBinding, ...]


@dataclass(frozen=True)
class AnalyticalPlan:
    dataset_id: str
    steps: tuple[AnalyticalStep, ...]
    bindings: tuple[RequestBinding, ...]


# Read-only schema information supplied by the caller for structural validation.
@dataclass(frozen=True)
class ColumnSchema:
    name: str
    kind: Literal["numerical", "categorical", "datetime", "text", "unknown"]
    unit_id: str | None = None


@dataclass(frozen=True)
class MetricUnitBinding:
    expression: MetricExpression
    unit_id: str


@dataclass(frozen=True)
class DatasetSchema:
    dataset_id: str
    columns: tuple[ColumnSchema, ...]
    metric_units: tuple[MetricUnitBinding, ...] = ()


ExclusionReason = Literal["missing", "invalid_numeric", "nonfinite", "filter", "missing_category", "other"]


@dataclass(frozen=True)
class ExclusionCount:
    reason: ExclusionReason
    rows: int


@dataclass(frozen=True)
class StepDataQuality:
    step_id: str
    input_rows: int | None
    included_rows: int | None
    excluded_rows: int | None
    missing_rows: int | None
    invalid_numeric_rows: int | None
    nonfinite_rows: int | None
    policy: ValidationPolicy | None
    exclusions: tuple[ExclusionCount, ...] = ()


@dataclass(frozen=True)
class PrimaryQuality:
    step_id: str
    quality: StepDataQuality


@dataclass(frozen=True)
class TableEvidence:
    columns: tuple[str, ...]
    rows: tuple[tuple[Scalar, ...], ...]


@dataclass(frozen=True)
class ScalarEvidence:
    name: str
    value: Scalar
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    detected_type: Literal["numerical", "categorical", "datetime", "text", "unknown"]
    missing: int
    distinct: int


@dataclass(frozen=True)
class OverviewEvidence:
    rows: int
    columns: tuple[ColumnProfile, ...]
    duplicate_rows: int


@dataclass(frozen=True)
class CorrelationEvidence:
    left_column: str
    right_column: str
    valid_pairs: int
    pearson: float | None
    spearman: float | None
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class PriceCandidate:
    observed_price: float
    record_count: int


@dataclass(frozen=True)
class ProductPriceGroup:
    product: str
    valid_prices: int
    median: float
    q1: float
    q3: float
    screening_status: PriceScreenStatus
    lower_fence: float | None
    upper_fence: float | None
    zero_iqr: bool
    candidates: tuple[PriceCandidate, ...]
    candidate_count: int | None


@dataclass(frozen=True)
class PriceAnalysisEvidence:
    valid_positive_prices: int
    median: float | None
    minimum: float | None
    maximum: float | None
    invalid_prices: int
    nonpositive_prices: int
    missing_prices: int
    minimum_group_size: int
    iqr_multiplier: float
    total_groups_examined: int
    eligible_groups: int
    screened_groups: int
    groups_below_minimum: int
    zero_iqr_skipped_groups: int
    groups: tuple[ProductPriceGroup, ...]
    zero_iqr_policy: Literal["report_deviations", "skip"] = "report_deviations"


EvidencePayload = TableEvidence | ScalarEvidence | OverviewEvidence | CorrelationEvidence | PriceAnalysisEvidence


@dataclass(frozen=True)
class Evidence:
    id: str
    step_id: str
    payload: EvidencePayload


@dataclass(frozen=True)
class Finding:
    text: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class Interpretation:
    text: str
    evidence_ids: tuple[str, ...]
    kind: Literal["descriptive", "hypothesis"]


@dataclass(frozen=True)
class Recommendation:
    text: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class StepOutcome:
    step_id: str
    request_id: str
    operation: StepOperation
    status: StepStatus
    evidence_ids: tuple[str, ...] = ()
    issue: str | None = None


@dataclass(frozen=True)
class RequestOutputOutcome:
    request_id: str
    output_name: RequestedOutput
    status: OutputStatus
    evidence_ids: tuple[str, ...] = ()
    issue: str | None = None


@dataclass(frozen=True)
class AnalysisResult:
    status: ResultStatus
    steps: tuple[StepOutcome, ...]
    outputs: tuple[RequestOutputOutcome, ...]
    evidence: tuple[Evidence, ...]
    findings: tuple[Finding, ...]
    interpretations: tuple[Interpretation, ...]
    limitations: tuple[str, ...]
    recommendations: tuple[Recommendation, ...]
    step_quality: tuple[StepDataQuality, ...] = ()
    primary_quality: PrimaryQuality | None = None
