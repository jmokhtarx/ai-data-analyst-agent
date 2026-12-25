"""Typed, deterministic profiles for canonical analysis DataFrames."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from tools.dataset_loader import coerce_numeric, detect_column_type, parse_dates

DEFAULT_CATEGORY_LIMIT = 10
MAX_NUMERIC_MODE_CARDINALITY = 1_000


@dataclass(frozen=True)
class CategoryFrequency:
    value: str
    count: int
    percentage: float


@dataclass(frozen=True)
class NumericSummary:
    mean: float | None
    median: float | None
    mode: float | None
    standard_deviation: float | None
    variance: float | None
    minimum: float | None
    maximum: float | None
    range: float | None
    quartiles: tuple[float | None, float | None, float | None]
    iqr: float | None
    skewness: float | None
    kurtosis: float | None
    zero_count: int
    negative_count: int


@dataclass(frozen=True)
class CategoricalSummary:
    top_categories: tuple[CategoryFrequency, ...]
    distinct_categories: int
    output_limit: int
    truncated: bool
    high_cardinality: bool


@dataclass(frozen=True)
class DateSummary:
    earliest: str | None
    latest: str | None
    range_days: int | None
    temporal_granularity: str


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    semantic_type: str
    pandas_dtype: str
    row_count: int
    non_null_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int
    cardinality: float
    duplicate_value_count: int
    memory_bytes: int
    numeric: NumericSummary | None = None
    categorical: CategoricalSummary | None = None
    datetime: DateSummary | None = None
    profiling_warning: str | None = None


@dataclass(frozen=True)
class DatasetProfile:
    row_count: int
    column_count: int
    memory_bytes: int
    duplicate_rows: int
    completely_empty_columns: tuple[str, ...]
    type_distribution: tuple[tuple[str, int], ...]
    columns: tuple[ColumnProfile, ...]
    source_row_count: int | None = None
    completely_empty_rows: int = 0
    repeated_header_rows: int = 0
    profiling_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe structured representation."""
        return asdict(self)

    def to_legacy_dict(self, ingestion=None) -> dict[str, Any]:
        """Return the historic profile shape with additive profiling fields."""
        ingestion_columns = ({item.column: item for item in ingestion.columns}
                             if ingestion is not None else {})
        columns_profile = []
        for column in self.columns:
            evidence = ingestion_columns.get(column.name)
            values = {
                "name": column.name,
                "pandas_dtype": column.pandas_dtype,
                "detected_type": column.semantic_type,
                "non_null_values": column.non_null_count,
                "missing_values": evidence.missing_values if evidence else column.missing_count,
                "missing_percentage": (
                    round(evidence.missing_values / ingestion.valid_data_rows * 100, 4)
                    if evidence and ingestion.valid_data_rows
                    else column.missing_percentage
                ),
                "unique_values": column.unique_count,
                "cardinality": column.cardinality,
                "duplicate_values": column.duplicate_value_count,
                "memory_bytes": column.memory_bytes,
                "numeric_summary": asdict(column.numeric) if column.numeric else None,
                "categorical_summary": (
                    {
                        **asdict(column.categorical),
                        "top_categories": [asdict(item) for item in column.categorical.top_categories],
                    }
                    if column.categorical
                    else None
                ),
                "datetime_summary": asdict(column.datetime) if column.datetime else None,
                "profiling_warning": column.profiling_warning,
                "invalid_numeric_values": evidence.invalid_numeric_values if evidence else 0,
                "invalid_date_values": evidence.invalid_date_values if evidence else 0,
            }
            columns_profile.append(values)
        return {
            "rows": self.row_count,
            "columns": self.column_count,
            "memory_bytes": self.memory_bytes,
            "duplicate_rows": self.duplicate_rows,
            "completely_empty_columns": list(self.completely_empty_columns),
            "type_distribution": dict(self.type_distribution),
            "source_row_count": self.source_row_count,
            "completely_empty_rows": self.completely_empty_rows,
            "repeated_header_rows": self.repeated_header_rows,
            "profiling_warnings": list(self.profiling_warnings),
            "columns_profile": columns_profile,
            **({"ingestion_quality": ingestion.summary()} if ingestion is not None else {}),
        }


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _numeric_summary(series: pd.Series) -> NumericSummary:
    values = coerce_numeric(series).dropna()
    if values.empty:
        return NumericSummary(None, None, None, None, None, None, None, None,
                              (None, None, None), None, None, None, 0, 0)
    quartile_values = values.quantile([0.25, 0.5, 0.75])
    q1, median, q3 = (_finite_float(quartile_values.loc[q]) for q in (0.25, 0.5, 0.75))
    minimum = _finite_float(values.min())
    maximum = _finite_float(values.max())
    unique_count = values.nunique(dropna=True)
    mode = None
    if unique_count <= MAX_NUMERIC_MODE_CARDINALITY:
        counts = values.value_counts(dropna=True)
        if not counts.empty and int(counts.iloc[0]) > 1:
            mode = _finite_float(counts.index[0])
    return NumericSummary(
        mean=_finite_float(values.mean()),
        median=median,
        mode=mode,
        standard_deviation=_finite_float(values.std()),
        variance=_finite_float(values.var()),
        minimum=minimum,
        maximum=maximum,
        range=(maximum - minimum) if minimum is not None and maximum is not None else None,
        quartiles=(q1, median, q3),
        iqr=(q3 - q1) if q1 is not None and q3 is not None else None,
        skewness=_finite_float(values.skew()) if len(values) >= 3 else None,
        kurtosis=_finite_float(values.kurt()) if len(values) >= 4 else None,
        zero_count=int(values.eq(0).sum()),
        negative_count=int(values.lt(0).sum()),
    )


def _categorical_summary(series: pd.Series, output_limit: int) -> CategoricalSummary:
    values = series.dropna()
    counts = values.value_counts(dropna=True).head(output_limit)
    total = len(values)
    categories = tuple(
        CategoryFrequency(str(value), int(count), round(float(count) / total * 100, 4))
        for value, count in counts.items()
    ) if total else ()
    unique_count = int(values.nunique(dropna=True))
    return CategoricalSummary(
        top_categories=categories,
        distinct_categories=unique_count,
        output_limit=output_limit,
        truncated=unique_count > output_limit,
        high_cardinality=unique_count > 20 or (total > 0 and unique_count / total > 0.5),
    )


def _date_summary(series: pd.Series) -> DateSummary:
    values = parse_dates(series).dropna().sort_values().drop_duplicates()
    if values.empty:
        return DateSummary(None, None, None, "unknown")
    first, last = values.iloc[0], values.iloc[-1]
    days = int((last - first).days)
    differences = values.diff().dropna().dt.total_seconds().div(86400)
    granularity = "single date"
    if not differences.empty:
        typical = float(differences.median())
        if typical <= 3:
            granularity = "daily"
        elif typical <= 10:
            granularity = "weekly"
        elif typical <= 32:
            granularity = "monthly"
        elif typical <= 370:
            granularity = "yearly"
        else:
            granularity = "irregular"
    return DateSummary(first.isoformat(), last.isoformat(), days, granularity)


def profile_dataframe(
    df: pd.DataFrame,
    *,
    category_limit: int = DEFAULT_CATEGORY_LIMIT,
    ingestion=None,
) -> DatasetProfile:
    """Profile canonical values; a column-level failure is isolated as a warning."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("profile_dataframe expects a pandas DataFrame.")
    if type(category_limit) is not int or category_limit < 1:
        raise ValueError("category_limit must be a positive integer.")

    total_rows = len(df)
    column_profiles = []
    type_counts: dict[str, int] = {}
    empty_columns = []
    column_memory = df.memory_usage(index=False, deep=True)
    dataset_warnings = []
    for position, name in enumerate(df.columns):
        series = df.iloc[:, position]
        warning = None
        try:
            non_null = int(series.notna().sum())
            missing = total_rows - non_null
            unique = int(series.nunique(dropna=True))
            semantic_type = detect_column_type(series)
        except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
            non_null = int(series.notna().sum()) if hasattr(series, "notna") else 0
            missing = total_rows - non_null
            unique = 0
            semantic_type = "unknown"
            warning = f"Basic profile unavailable ({type(exc).__name__})."
            dataset_warnings.append(f"Column {name!s}: {warning}")
        type_counts[semantic_type] = type_counts.get(semantic_type, 0) + 1
        if non_null == 0:
            empty_columns.append(str(name))
        numeric = categorical = date = None
        try:
            if semantic_type == "numerical":
                numeric = _numeric_summary(series)
            elif semantic_type == "categorical":
                categorical = _categorical_summary(series, category_limit)
            elif semantic_type == "datetime":
                date = _date_summary(series)
        except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
            warning = f"Detailed {semantic_type} summary unavailable ({type(exc).__name__})."
        column_profiles.append(ColumnProfile(
            name=str(name),
            semantic_type=semantic_type,
            pandas_dtype=str(series.dtype),
            row_count=total_rows,
            non_null_count=non_null,
            missing_count=missing,
            missing_percentage=round(missing / total_rows * 100, 4) if total_rows else 0.0,
            unique_count=unique,
            cardinality=round(unique / non_null, 6) if non_null else 0.0,
            duplicate_value_count=max(0, non_null - unique),
            memory_bytes=int(column_memory.iloc[position]),
            numeric=numeric,
            categorical=categorical,
            datetime=date,
            profiling_warning=warning,
        ))
    memory_bytes = int(df.memory_usage(index=True, deep=True).sum())
    duplicate_rows = 0
    if len(df.columns):
        try:
            duplicate_rows = int(df.duplicated().sum())
        except (TypeError, ValueError, OverflowError) as exc:
            dataset_warnings.append(f"Dataset duplicate count unavailable ({type(exc).__name__}).")
    return DatasetProfile(
        row_count=total_rows,
        column_count=len(df.columns),
        memory_bytes=memory_bytes,
        duplicate_rows=duplicate_rows,
        completely_empty_columns=tuple(empty_columns),
        type_distribution=tuple(sorted(type_counts.items())),
        columns=tuple(column_profiles),
        source_row_count=ingestion.original_row_count if ingestion is not None else None,
        completely_empty_rows=ingestion.completely_empty_rows if ingestion is not None else 0,
        repeated_header_rows=ingestion.repeated_header_rows if ingestion is not None else 0,
        profiling_warnings=tuple(dataset_warnings),
    )
