import pandas as pd
import pytest

from tools.data_profiling import profile_dataframe
from tools.data_quality import assess_data_quality
from tools.dataset_loader import ColumnQualityEvidence, DatasetQualityEvidence


def test_numeric_profile_matches_independent_pandas_statistics_and_memory():
    df = pd.DataFrame({"measure": [0.0, 1.0, 2.0, 100.0, None], "列名": ["α", "β", "β", "γ", None]})
    profile = profile_dataframe(df)
    numeric = profile.columns[0].numeric
    expected = df["measure"].dropna()

    assert profile.row_count == 5
    assert profile.column_count == 2
    assert profile.memory_bytes == int(df.memory_usage(index=True, deep=True).sum())
    assert profile.columns[0].memory_bytes == int(df["measure"].memory_usage(index=False, deep=True))
    assert profile.columns[0].missing_count == 1
    assert profile.columns[0].missing_percentage == 20.0
    assert numeric.mean == pytest.approx(expected.mean())
    assert numeric.median == pytest.approx(expected.median())
    assert numeric.standard_deviation == pytest.approx(expected.std())
    assert numeric.variance == pytest.approx(expected.var())
    assert numeric.minimum == expected.min()
    assert numeric.maximum == expected.max()
    assert numeric.range == expected.max() - expected.min()
    assert numeric.iqr == pytest.approx(expected.quantile(.75) - expected.quantile(.25))
    assert numeric.zero_count == 1
    assert numeric.negative_count == 0


def test_categorical_profile_is_bounded_and_has_percentages():
    df = pd.DataFrame({"group": ["a", "a", "b", "c", "d", "e"]})
    result = profile_dataframe(df, category_limit=2).columns[0].categorical

    assert len(result.top_categories) == 2
    assert result.top_categories[0].value == "a"
    assert result.top_categories[0].count == 2
    assert result.top_categories[0].percentage == pytest.approx(100 * 2 / 6, abs=0.00005)
    assert result.truncated is True
    assert result.distinct_categories == 5


def test_date_profile_infers_range_and_daily_granularity():
    df = pd.DataFrame({"When": pd.to_datetime(["2025-01-01", "2025-01-02", None, "2025-01-03"])})
    column = profile_dataframe(df).columns[0]

    assert column.semantic_type == "datetime"
    assert column.missing_count == 1
    assert column.datetime.earliest.startswith("2025-01-01")
    assert column.datetime.latest.startswith("2025-01-03")
    assert column.datetime.range_days == 2
    assert column.datetime.temporal_granularity == "daily"


def test_empty_mixed_and_large_profiles_are_safe_and_deterministic():
    empty = profile_dataframe(pd.DataFrame())
    mixed = profile_dataframe(pd.DataFrame({"mixed": ["12", "ordinary", None], "empty": [None] * 3}))
    large = profile_dataframe(pd.DataFrame({"value": range(20_000)}))

    assert (empty.row_count, empty.column_count, empty.duplicate_rows) == (0, 0, 0)
    assert mixed.columns[0].semantic_type == "categorical"
    assert mixed.completely_empty_columns == ("empty",)
    assert large.row_count == 20_000
    assert large.columns[0].numeric.mean == pytest.approx(9_999.5)
    assert large.to_dict() == profile_dataframe(pd.DataFrame({"value": range(20_000)})).to_dict()


def test_profile_isolates_a_column_that_pandas_cannot_hash():
    profile = profile_dataframe(pd.DataFrame({"broken": [[1], [2]], "good": [10, 20]}))

    assert profile.columns[0].semantic_type == "unknown"
    assert profile.columns[0].profiling_warning
    assert profile.columns[1].numeric.mean == 15
    assert profile.profiling_warnings


def test_quality_findings_cover_ingestion_duplicates_constants_outliers_and_identifiers():
    df = pd.DataFrame({
        "record_id": [1, 2, 3, 4, 4, 6],
        "measure": [1.0, 1.0, 1.0, 1.0, 1.0, 100.0],
        "empty": [None] * 6,
        "category": [" North", "north", "South", "South", "South", "West"],
    })
    ingestion = DatasetQualityEvidence(
        original_row_count=6,
        valid_data_rows=5,
        completely_empty_rows=1,
        repeated_header_rows=0,
        columns=(ColumnQualityEvidence("measure", 0, invalid_numeric_values=1),),
    )
    profile = profile_dataframe(df)
    assessment = assess_data_quality(df, profile, ingestion)
    rules = {finding.rule_id for finding in assessment.findings}

    assert assessment.source_row_count == 6
    assert {"ingestion.empty_rows", "values.invalid_numeric", "records.duplicate_rows",
            "columns.empty", "columns.possible_identifier", "numeric.iqr_outliers",
            "categories.normalization_variants"} <= rules
    assert all(finding.severity in {"info", "warning", "error"} for finding in assessment.findings)
    assert all(finding.recommendation and finding.evidence for finding in assessment.findings)


def test_quality_assessment_flags_high_cardinality_and_near_constant_columns():
    df = pd.DataFrame({
        "category": [f"value-{i}" for i in range(30)],
        "mostly_same": ["same"] * 29 + ["other"],
    })
    rules = {finding.rule_id for finding in assess_data_quality(df, near_constant_share=.95).findings}

    assert "columns.high_cardinality" in rules
    assert "columns.near_constant" in rules


def test_quality_assessment_flags_negative_numeric_values_without_claiming_error():
    finding = next(item for item in assess_data_quality(
        pd.DataFrame({"amount": [-2, 4, 8, 10]})
    ).findings if item.rule_id == "numeric.negative_values")

    assert finding.affected_count == 1
    assert "depends on the measure's meaning" in finding.explanation


def test_invalid_date_evidence_and_json_safe_profile_fields():
    df = pd.DataFrame({"Date": pd.to_datetime(["2025-01-01", None, "2025-01-03"], utc=True)})
    ingestion = DatasetQualityEvidence(
        original_row_count=3,
        valid_data_rows=3,
        completely_empty_rows=0,
        repeated_header_rows=0,
        columns=(ColumnQualityEvidence("Date", 1, invalid_date_values=1),),
    )
    result = profile_dataframe(df).to_legacy_dict(ingestion)
    assessment = assess_data_quality(df, profile_dataframe(df), ingestion).to_dict()

    assert result["columns_profile"][0]["invalid_date_values"] == 1
    assert result["columns_profile"][0]["datetime_summary"]["temporal_granularity"] == "daily"
    assert assessment["severity_counts"]["warning"] >= 1
