"""Deterministic, evidence-backed data-quality findings for canonical data."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import pandas as pd

from tools.data_profiling import DatasetProfile, profile_dataframe
from tools.dataset_loader import DatasetQualityEvidence, coerce_numeric, parse_dates

DEFAULT_NEAR_CONSTANT_SHARE = 0.98
DEFAULT_CATEGORY_SCAN_LIMIT = 10_000
_IDENTIFIER_NAME = re.compile(r"\b(id|identifier|code|sku|uuid|index|key)\b", re.IGNORECASE)


@dataclass(frozen=True)
class QualityFinding:
    rule_id: str
    severity: str
    scope: str
    affected_count: int | None
    explanation: str
    evidence: tuple[str, ...]
    recommendation: str


@dataclass(frozen=True)
class QualityAssessment:
    findings: tuple[QualityFinding, ...]
    source_row_count: int | None = None

    def to_dict(self) -> dict:
        counts = {severity: sum(item.severity == severity for item in self.findings)
                  for severity in ("info", "warning", "error")}
        return {
            "source_row_count": self.source_row_count,
            "finding_count": len(self.findings),
            "severity_counts": counts,
            "findings": [asdict(item) for item in self.findings],
        }


def assess_data_quality(
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
    ingestion: DatasetQualityEvidence | None = None,
    *,
    near_constant_share: float = DEFAULT_NEAR_CONSTANT_SHARE,
    category_scan_limit: int = DEFAULT_CATEGORY_SCAN_LIMIT,
) -> QualityAssessment:
    """Assess canonical data without mutating it or treating statistical flags as errors."""
    if not 0 < near_constant_share <= 1:
        raise ValueError("near_constant_share must be greater than 0 and at most 1.")
    if type(category_scan_limit) is not int or category_scan_limit < 1:
        raise ValueError("category_scan_limit must be a positive integer.")
    profile = profile or profile_dataframe(df)
    findings: list[QualityFinding] = []

    def add(rule_id, severity, scope, count, explanation, evidence, recommendation):
        findings.append(QualityFinding(rule_id, severity, str(scope), count,
                                       explanation, tuple(evidence), recommendation))

    if ingestion is not None:
        if ingestion.completely_empty_rows:
            add("ingestion.empty_rows", "info", "dataset", ingestion.completely_empty_rows,
                "Completely empty source records were excluded during ingestion.",
                (f"excluded_rows={ingestion.completely_empty_rows}",),
                "Review the source file if empty records were unexpected.")
        if ingestion.repeated_header_rows:
            add("ingestion.repeated_headers", "warning", "dataset", ingestion.repeated_header_rows,
                "Exact repeated header records were excluded during ingestion.",
                (f"excluded_rows={ingestion.repeated_header_rows}",),
                "Check the source export for concatenated files or repeated headers.")
        for item in ingestion.columns:
            if item.missing_values:
                add("ingestion.missing_source", "warning", item.column, item.missing_values,
                    "The source column contains missing cells.",
                    (f"missing_cells={item.missing_values}",),
                    "Review the missingness pattern before choosing an explicit treatment.")
            if item.invalid_numeric_values:
                add("values.invalid_numeric", "warning", item.column, item.invalid_numeric_values,
                    "Nonmissing source cells could not be converted to numeric values.",
                    (f"invalid_numeric_cells={item.invalid_numeric_values}",),
                    "Inspect the original values and decide whether conversion or correction is appropriate.")
            if item.invalid_date_values:
                add("values.invalid_date", "warning", item.column, item.invalid_date_values,
                    "Nonmissing source cells could not be parsed as dates.",
                    (f"invalid_date_cells={item.invalid_date_values}",),
                    "Inspect the original date values and source format.")

    if profile.duplicate_rows:
        add("records.duplicate_rows", "warning", "dataset", profile.duplicate_rows,
            "Rows duplicate an earlier complete row in the canonical analysis frame.",
            (f"duplicate_rows={profile.duplicate_rows}",),
            "Review duplicates; remove them only if the records are genuinely redundant.")
    for warning in profile.profiling_warnings:
        add("profiling.dataset_partial", "warning", "dataset", None,
            "Some dataset-level profile calculations were unavailable.", (warning,),
            "Review the affected values before relying on dataset-wide profile statistics.")

    for column in profile.columns:
        if column.profiling_warning:
            add("profiling.column_partial", "warning", column.name, None,
                "Some profile calculations were unavailable for this column.",
                (column.profiling_warning,),
                "Inspect the column's values and dtype before relying on derived statistics.")
        if column.missing_count:
            add("values.missing_canonical", "warning", column.name, column.missing_count,
                "The canonical column contains missing values, including any invalid typed cells converted to missing.",
                (f"missing_cells={column.missing_count}",
                 f"missing_percentage={column.missing_percentage:.4f}"),
                "Review the missingness pattern before choosing an explicit treatment.")
        if column.non_null_count == 0 and column.row_count:
            add("columns.empty", "warning", column.name, column.row_count,
                "The column has no nonmissing values.", ("non_null_cells=0",),
                "Confirm whether the column is needed; drop it only through an explicit preparation operation.")
        elif column.non_null_count and column.unique_count <= 1:
            add("columns.constant", "info", column.name, column.non_null_count,
                "The column has at most one distinct nonmissing value.",
                (f"unique_values={column.unique_count}",),
                "Consider whether this field is useful for the intended analysis.")
        elif column.non_null_count > 1 and column.unique_count <= category_scan_limit and not column.profiling_warning:
            try:
                frequencies = df[column.name].value_counts(dropna=True)
            except (TypeError, ValueError):
                frequencies = pd.Series(dtype="int64")
            if not frequencies.empty:
                share = int(frequencies.iloc[0]) / column.non_null_count
                if share >= near_constant_share:
                    add("columns.near_constant", "info", column.name,
                        int(frequencies.iloc[0]),
                        "One value dominates this column; this is a statistical flag, not proof of invalid data.",
                        (f"dominant_share={share:.4f}",
                         f"threshold={near_constant_share:.4f}"),
                        "Check whether the dominant value is expected before using this field for segmentation.")
        if column.semantic_type in {"categorical", "text"}:
            high_cardinality = (column.categorical.high_cardinality if column.categorical else
                                column.unique_count > 20 or column.cardinality > 0.5)
            if high_cardinality:
                add("columns.high_cardinality", "info", column.name, column.unique_count,
                    "The categorical column has high cardinality when it has over 20 unique values or uniqueness exceeds 50% of nonmissing rows.",
                    (f"unique_values={column.unique_count}",
                     f"non_null_values={column.non_null_count}"),
                    "Consider grouping or selecting a bounded top-category view for summaries.")
            if column.unique_count <= category_scan_limit:
                values = df[column.name].dropna().astype("string")
                normalized = values.str.strip().str.casefold()
                variants = pd.DataFrame({"original": values, "normalized": normalized}).drop_duplicates()
                collisions = int((variants.groupby("normalized")["original"].nunique() > 1).sum())
                if collisions:
                    add("categories.normalization_variants", "info", column.name, collisions,
                        "Different observed labels collapse to the same trimmed, case-insensitive label.",
                        (f"normalization_collision_groups={collisions}",),
                        "Review the raw category labels; normalize only through an explicit preparation operation.")
        if column.semantic_type == "numerical" and column.numeric and column.numeric.iqr is not None:
            values = coerce_numeric(df[column.name]).dropna()
            if column.numeric.negative_count:
                add("numeric.negative_values", "info", column.name, column.numeric.negative_count,
                    "Negative values are present; whether they are valid depends on the measure's meaning.",
                    (f"negative_values={column.numeric.negative_count}",),
                    "Confirm that negative values are valid for this measure before filtering or transforming them.")
            q1, _, q3 = column.numeric.quartiles
            if q1 is not None and q3 is not None:
                lower, upper = q1 - 1.5 * column.numeric.iqr, q3 + 1.5 * column.numeric.iqr
                outliers = int((values.lt(lower) | values.gt(upper)).sum())
                if outliers:
                    add("numeric.iqr_outliers", "info", column.name, outliers,
                        "Values fall outside the Tukey 1.5×IQR fences; outliers are not automatically errors.",
                        (f"lower_fence={lower:g}", f"upper_fence={upper:g}",
                         "method=IQR", f"outlier_cells={outliers}"),
                        "Inspect context and source records before filtering or capping any values.")
        name_says_identifier = bool(_IDENTIFIER_NAME.search(column.name.replace("_", " ")))
        near_unique = column.non_null_count > 0 and column.cardinality >= 0.98
        if name_says_identifier or near_unique:
            reasons = []
            if name_says_identifier:
                reasons.append("identifier-like column name")
            if near_unique:
                reasons.append("at least 98% distinct nonmissing values")
            add("columns.possible_identifier", "info", column.name, column.non_null_count,
                "The field may identify records and should not automatically be treated as a measurement.",
                tuple(reasons), "Confirm the field's role before using it in numeric summaries or charts.")
        if column.datetime and column.datetime.earliest:
            add("dates.range_profiled", "info", column.name, None,
                "A valid date range and inferred cadence are available; unusual dates require domain context.",
                (f"earliest={column.datetime.earliest}", f"latest={column.datetime.latest}",
                 f"granularity={column.datetime.temporal_granularity}"),
                "Review dates against the dataset's expected business period.")
            source_dates = df[column.name]
            dates = (source_dates if pd.api.types.is_datetime64_any_dtype(source_dates)
                     else parse_dates(source_dates)).dropna()
            if len(dates) >= 4:
                numeric_dates = dates.astype("int64")
                q1, q3 = numeric_dates.quantile([0.25, 0.75])
                spread = q3 - q1
                lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
                outlier_count = int((numeric_dates.lt(lower) | numeric_dates.gt(upper)).sum())
                if outlier_count:
                    add("dates.iqr_outliers", "info", column.name, outlier_count,
                        "Date values fall outside the dataset's Tukey 1.5×IQR time fences; this is not proof of invalid dates.",
                        (f"outlier_dates={outlier_count}", "method=IQR on UTC timestamps"),
                        "Compare these dates with the source and expected business period before changing them.")

    return QualityAssessment(tuple(findings), ingestion.original_row_count if ingestion else None)
