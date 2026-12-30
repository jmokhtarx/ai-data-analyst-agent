"""Validated, deterministic exploratory and comparative analysis operations.

The planner may describe an operation, but this module validates every column,
filter and parameter before computing anything. It never asks a language model
to calculate or interpret numerical results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import pandas as pd

from tools.dataset_loader import (
    DatasetQualityEvidence,
    coerce_numeric,
    detect_column_type,
    parse_dates,
)
from tools.query_engine import filter_dataframe

Operation = Literal[
    "distribution", "missing_patterns", "outliers", "relationship",
    "comparison", "trend", "time_series", "segmentation", "ranking",
]
Aggregation = Literal["count", "sum", "mean", "median", "min", "max"]
Frequency = Literal["day", "week", "month", "year"]


@dataclass(frozen=True)
class AnalysisMetric:
    column: str | None
    aggregation: Aggregation


@dataclass(frozen=True)
class AnalysisPlan:
    operation: Operation
    columns: tuple[str, ...] = ()
    group_by: tuple[str, ...] = ()
    metrics: tuple[AnalysisMetric, ...] = ()
    date_column: str | None = None
    frequency: Frequency | None = None
    top_n: int | None = None
    direction: Literal["asc", "desc"] = "desc"
    filters: tuple[dict[str, Any], ...] = ()
    rank_by: str | None = None


@dataclass(frozen=True)
class AnalysisResult:
    operation: Operation
    columns: tuple[str, ...]
    filters: tuple[dict[str, Any], ...]
    rows_input: int
    rows_after_filters: int
    rows_analyzed: int
    rows_excluded: int
    missing_handling: str
    aggregation: str | None
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    details: dict[str, Any]
    source_quality: tuple[dict[str, int | str], ...] = ()


_OPERATIONS = {
    "distribution", "missing_patterns", "outliers", "relationship", "comparison",
    "trend", "time_series", "segmentation", "ranking",
}
_AGGREGATIONS = {"count", "sum", "mean", "median", "min", "max"}
_FREQUENCIES = {"day", "week", "month", "year"}
_PLAN_KEYS = {"operation", "columns", "group_by", "metrics", "date_column", "frequency",
              "top_n", "direction", "filters", "rank_by"}


def validate_analysis_plan(raw: dict, df: pd.DataFrame) -> AnalysisPlan:
    """Parse a strict planner object into a typed plan and validate its schema."""
    if not isinstance(raw, dict) or set(raw) - _PLAN_KEYS:
        raise ValueError("Analysis plan must be an object containing only supported fields.")
    operation = raw.get("operation")
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("Choose a supported analysis: distribution, missing_patterns, outliers, relationship, comparison, trend, time_series, segmentation or ranking.")
    if "direction" in raw and not isinstance(raw["direction"], str):
        raise ValueError("direction must be 'asc' or 'desc'.")
    if "direction" in raw and operation != "ranking":
        raise ValueError("direction is only valid for ranking.")

    def names(key: str) -> tuple[str, ...]:
        value = raw.get(key, [])
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"{key} must be a list of exact column names.")
        if len(set(value)) != len(value):
            raise ValueError(f"{key} must not contain duplicate columns.")
        for name in value:
            _column(df, name)
        return tuple(value)

    columns = names("columns")
    group_by = names("group_by")
    metric_values = raw.get("metrics", [])
    if not isinstance(metric_values, list):
        raise ValueError("metrics must be a list.")  # noqa: TRY004 - plan validation has one public error category
    metrics = []
    for item in metric_values:
        if not isinstance(item, dict) or set(item) != {"column", "aggregation"}:
            raise ValueError("Each metric must contain exactly column and aggregation.")
        column, aggregation = item["column"], item["aggregation"]
        if not isinstance(aggregation, str):
            raise ValueError("Aggregation must be one of count, sum, mean, median, min or max.")  # noqa: TRY004
        if column is not None:
            _column(df, column)
        if aggregation not in _AGGREGATIONS or (column is None and aggregation != "count"):
            raise ValueError("Metrics require a supported aggregation and a column, except row count.")
        if aggregation in {"sum", "mean", "median", "min", "max"} and detect_column_type(df[column]) != "numerical":
            raise ValueError(f"Metric column {column!r} must be numeric for {aggregation}.")
        metrics.append(AnalysisMetric(column, aggregation))
    if len({(m.column, m.aggregation) for m in metrics}) != len(metrics):
        raise ValueError("Metric definitions must be unique.")

    date_column = raw.get("date_column")
    if date_column is not None:
        _column(df, date_column)
        if detect_column_type(df[date_column]) != "datetime":
            raise ValueError(f"Date column {date_column!r} is not recognized as a date column.")
    frequency = raw.get("frequency")
    if frequency is not None and (not isinstance(frequency, str) or frequency not in _FREQUENCIES):
        raise ValueError("Frequency must be day, week, month or year.")
    top_n = raw.get("top_n")
    if top_n is not None and (type(top_n) is not int or top_n < 1):
        raise ValueError("top_n must be a positive integer.")
    direction = raw.get("direction", "desc")
    if not isinstance(direction, str) or direction not in {"asc", "desc"}:
        raise ValueError("direction must be asc or desc.")
    metric_names = {f"{metric.aggregation}({metric.column or 'rows'})" for metric in metrics}
    rank_by = raw.get("rank_by")
    if rank_by is not None and not isinstance(rank_by, str):
        raise ValueError("rank_by must be a metric name.")
    if operation == "ranking" and len(metrics) > 1 and rank_by is None:
        raise ValueError("Ranking multiple metrics requires rank_by naming the metric to sort on.")
    if rank_by is not None and rank_by not in metric_names:
        raise ValueError("rank_by must match one of the requested metric names, such as sum(Revenue).")

    filters = raw.get("filters", [])
    if not isinstance(filters, list):
        raise ValueError("filters must be a list.")  # noqa: TRY004 - malformed plans are user validation errors
    for condition in filters:
        if not isinstance(condition, dict) or set(condition) - {"column", "op", "value"}:
            raise ValueError("Each filter must contain only column, op and value.")
        _column(df, condition.get("column"))
        filter_operator = condition.get("op")
        if not isinstance(filter_operator, str) or filter_operator not in {
            "eq", "ne", "gt", "gte", "lt", "lte", "between", "is_missing", "not_missing",
        }:
            raise ValueError("Filter operator is unsupported.")
        filter_value = condition.get("value")
        if filter_operator == "between":
            if (not isinstance(filter_value, list) or len(filter_value) != 2
                    or any(type(value) not in (str, int, float, bool) for value in filter_value)):
                raise ValueError("between filters require exactly two scalar values.")
        elif (filter_operator not in {"is_missing", "not_missing"}
              and type(filter_value) not in (str, int, float, bool)):
            raise ValueError("Filter values must be a nonmissing scalar.")
    plan = AnalysisPlan(operation, columns, group_by, tuple(metrics), date_column,
                        frequency, top_n, direction, tuple(filters), rank_by)
    _validate_shape(plan)
    if operation in {"outliers", "relationship"}:
        for name in columns:
            if detect_column_type(df[name]) != "numerical":
                raise ValueError(f"{operation} requires numeric column {name!r}.")
    return plan


def _validate_shape(plan: AnalysisPlan) -> None:
    op = plan.operation
    allowed = {
        "distribution": {"columns"}, "missing_patterns": {"columns"},
        "outliers": {"columns"}, "relationship": {"columns"},
        "comparison": {"group_by", "metrics"}, "segmentation": {"group_by", "metrics"},
        "ranking": {"group_by", "metrics", "top_n", "direction", "rank_by"},
        "trend": {"metrics", "date_column", "frequency"},
        "time_series": {"metrics", "date_column", "frequency"},
    }[op]
    populated = {"columns" if plan.columns else None, "group_by" if plan.group_by else None,
                 "metrics" if plan.metrics else None, "date_column" if plan.date_column else None,
                 "frequency" if plan.frequency else None, "top_n" if plan.top_n is not None else None,
                 "rank_by" if plan.rank_by is not None else None}
    unsupported = (populated - {None}) - allowed
    if unsupported:
        raise ValueError(f"{op} does not support these plan fields: {', '.join(sorted(unsupported))}.")
    if op == "distribution" and not plan.columns:
        raise ValueError("Distribution analysis requires one or more columns.")
    if op == "outliers" and not plan.columns:
        raise ValueError("Outlier analysis requires one or more numeric columns.")
    if op == "relationship" and len(plan.columns) < 2:
        raise ValueError("Relationship analysis requires at least two columns.")
    if op in {"comparison", "segmentation", "ranking"} and (not plan.group_by or not plan.metrics):
        raise ValueError(f"{op} requires grouping columns and at least one metric.")
    if op == "ranking" and plan.top_n is None:
        raise ValueError("Ranking requires a positive top_n.")
    if op in {"trend", "time_series"} and (not plan.date_column or not plan.frequency or not plan.metrics):
        raise ValueError(f"{op} requires an explicit date_column, frequency and metric.")


def _column(df: pd.DataFrame, name: str) -> str:
    if not isinstance(name, str) or name not in df.columns:
        raise ValueError(f"Unknown column {name!r}. Available columns: {', '.join(map(str, df.columns))}.")
    if not isinstance(df[name], pd.Series):
        raise TypeError(f"Column {name!r} is duplicated.")
    return name


def _numeric(series: pd.Series) -> tuple[pd.Series, int, int]:
    normalized = series if pd.api.types.is_numeric_dtype(series) else (
        series.astype("string").str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False).str.strip()
    )
    parsed = pd.to_numeric(normalized, errors="coerce")
    nonfinite = int((parsed.notna() & ~np.isfinite(parsed)).sum())
    values = coerce_numeric(series)
    invalid = int((series.notna() & parsed.isna()).sum())
    values = values.where(np.isfinite(values))
    return values, invalid, nonfinite


def _base_result(df: pd.DataFrame, plan: AnalysisPlan, details: dict,
                 *, columns: tuple[str, ...] | None = None,
                 aggregation: str | None = None, assumptions: tuple[str, ...] = (),
                 limitations: tuple[str, ...] = ()) -> AnalysisResult:
    return AnalysisResult(plan.operation, columns or plan.columns or plan.group_by,
                          plan.filters, len(df), len(df), len(df), 0,
                          "Missing and invalid values are excluded per output; counts are reported with each result.",
                          aggregation, assumptions, limitations, details)


def _distribution(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    result = {}
    for name in plan.columns:
        series = df[name]
        kind = detect_column_type(series)
        if kind == "unknown" and pd.api.types.is_numeric_dtype(series.dtype):
            kind = "numerical"
        elif kind == "unknown" and pd.api.types.is_datetime64_any_dtype(series.dtype):
            kind = "datetime"
        if kind == "numerical":
            values, invalid, nonfinite = _numeric(series)
            clean = values.dropna()
            bins = min(10, max(1, math.ceil(math.sqrt(len(clean)))) if len(clean) else 1)
            counts, edges = np.histogram(clean.to_numpy(dtype=float), bins=bins) if len(clean) else ([], [])
            result[name] = {"kind": kind, "n": len(clean), "missing": int(series.isna().sum()),
                            "invalid": invalid, "nonfinite": nonfinite,
                            "mean": _finite(clean.mean()) if len(clean) else None,
                            "median": _finite(clean.median()) if len(clean) else None,
                            "std": _finite(clean.std()) if len(clean) > 1 else None,
                            "min": _finite(clean.min()) if len(clean) else None,
                            "q1": _finite(clean.quantile(.25)) if len(clean) else None,
                            "q3": _finite(clean.quantile(.75)) if len(clean) else None,
                            "max": _finite(clean.max()) if len(clean) else None,
                            "histogram": [{"lower": float(edges[i]), "upper": float(edges[i + 1]),
                                           "count": int(counts[i])} for i in range(len(counts))]}
        elif kind == "categorical" or kind == "text":
            clean = series.dropna()
            counts = clean.value_counts(dropna=True).head(10)
            result[name] = {"kind": kind, "n": len(clean), "missing": int(series.isna().sum()),
                            "distinct": int(clean.nunique()),
                            "top_categories": [{"value": str(key), "count": int(value),
                                                "percentage": float(value / len(clean) * 100)}
                                               for key, value in counts.items()],
                            "truncated": clean.nunique() > 10}
        elif kind == "datetime":
            dates = parse_dates(series)
            valid = dates.dropna()
            invalid = int((series.notna() & dates.isna()).sum())
            result[name] = {"kind": kind, "n": len(valid), "missing": int(series.isna().sum()),
                            "invalid": invalid, "earliest": str(valid.min()) if len(valid) else None,
                            "latest": str(valid.max()) if len(valid) else None,
                            "distinct_timestamps": int(valid.nunique())}
        else:
            raise ValueError(f"Distribution for {name!r} is unavailable because its type is unknown.")
    return _base_result(df, plan, {"columns": result},
                        aggregation="numeric summary and deterministic square-root histogram; categorical frequency")


def _missing_pattern_counts(work: pd.DataFrame) -> list[tuple[tuple[str, ...], int]]:
    """Count row-wise missingness patterns with packed NumPy masks instead of row Series."""
    missing = work.isna().to_numpy(dtype=bool)
    if missing.shape[1] == 0:
        return [((), len(work))] if len(work) else []

    packed = np.ascontiguousarray(np.packbits(missing, axis=1))
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).reshape(-1)
    _, first_rows, counts = np.unique(keys, return_index=True, return_counts=True)
    order = np.lexsort((first_rows, -counts))[:10]
    columns = tuple(map(str, work.columns))
    return [
        (tuple(column for column, is_missing in zip(columns, missing[first_rows[index]]) if is_missing),
         int(counts[index]))
        for index in order
    ]


def _missing_patterns(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    if plan.columns:
        work = df.loc[:, list(plan.columns)]
    else:
        work = df
    missing = work.isna()
    missing_counts = missing.sum(axis=0)
    row_has_missing = missing.any(axis=1)
    pattern_counts = _missing_pattern_counts(work)
    details = {"columns": [{"column": str(col), "missing": int(missing_counts.iloc[position]),
                            "missing_percentage": float(missing_counts.iloc[position] / len(work) * 100)
                            if len(work) else 0.0} for position, col in enumerate(work.columns)],
               "rows_with_missing": int(row_has_missing.sum()),
               "complete_rows": int(len(work) - row_has_missing.sum()),
               "patterns": [{"missing_columns": list(key), "rows": value} for key, value in pattern_counts]}
    return _base_result(df, plan, details, columns=tuple(map(str, work.columns)),
                        aggregation="per-column missing counts and co-missing row patterns")


def _outliers(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    findings = []
    for name in plan.columns:
        series = df[name]
        if detect_column_type(df[name]) != "numerical":
            raise ValueError(f"Outlier analysis requires numeric column {name!r}.")
        values, invalid, nonfinite = _numeric(df[name])
        clean = values.dropna()
        q1, q3 = clean.quantile(.25), clean.quantile(.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (clean < lower) | (clean > upper) if len(clean) >= 4 else pd.Series(False, index=clean.index)
        unusual = clean.loc[mask].sort_values(kind="stable")
        findings.append({"column": name, "n": len(clean), "invalid": invalid, "nonfinite": nonfinite,
                         "missing": int(series.isna().sum()),
                         "q1": _finite(q1) if len(clean) else None, "q3": _finite(q3) if len(clean) else None,
                         "iqr": _finite(iqr) if len(clean) else None,
                         "lower_fence": _finite(lower) if len(clean) else None,
                         "upper_fence": _finite(upper) if len(clean) else None,
                         "outlier_count": int(mask.sum()),
                         "examples": [_finite(value) for value in unusual.head(10).tolist()],
                         "method": "1.5 times IQR fences", "minimum_sample": 4})
    return _base_result(df, plan, {"findings": findings},
                        aggregation="1.5 times IQR fences", assumptions=("Statistical outliers are not confirmed data errors.",))


def _relationships(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    for name in plan.columns:
        if detect_column_type(df[name]) != "numerical":
            raise ValueError(f"Correlation and covariance require numeric column {name!r}.")
    findings = []
    for i, left in enumerate(plan.columns):
        for right in plan.columns[i + 1:]:
            x, invalid_x, nonfinite_x = _numeric(df[left])
            y, invalid_y, nonfinite_y = _numeric(df[right])
            pairs = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
            n = len(pairs)
            variable = n >= 2 and pairs.x.nunique() > 1 and pairs.y.nunique() > 1
            findings.append({"left": left, "right": right, "n": n,
                             "excluded": len(df) - n,
                             "missing_values": {left: int(df[left].isna().sum()),
                                                right: int(df[right].isna().sum())},
                             "invalid_values": {left: invalid_x, right: invalid_y},
                             "nonfinite_values": {left: nonfinite_x, right: nonfinite_y},
                             "pearson": _finite(pairs.x.corr(pairs.y)) if variable else None,
                             "spearman": _finite(pairs.x.corr(pairs.y, method="spearman")) if variable else None,
                             "covariance_sample": _finite(pairs.x.cov(pairs.y)) if n >= 2 else None,
                             "unavailable_reason": ("At least two complete pairs are required." if n < 2 else
                                 "Correlation is undefined for a constant column." if pairs.x.nunique() < 2 or pairs.y.nunique() < 2 else None)})
    return _base_result(df, plan, {"pairs": findings},
                        aggregation="pairwise complete-case Pearson, Spearman and sample covariance",
                        assumptions=("Pairwise statistics use only rows valid in both columns.",))


def _metric_values(df: pd.DataFrame, metric: AnalysisMetric) -> tuple[pd.Series, int, int]:
    if metric.column is None:
        return pd.Series(1, index=df.index, dtype="int64"), 0, 0
    if metric.aggregation == "count":
        return df[metric.column], 0, 0
    if detect_column_type(df[metric.column]) != "numerical":
        raise ValueError(f"Metric column {metric.column!r} must be numeric for {metric.aggregation}.")
    return _numeric(df[metric.column])


def _groups(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    group_columns = list(plan.group_by)
    mask = df[group_columns].notna().all(axis=1)
    work = df.loc[mask, group_columns]
    output = []
    metric_names = []
    for metric in plan.metrics:
        if metric.column is None:
            source = pd.Series(1, index=df.index)
            invalid = nonfinite = 0
            metric_name = f"{metric.aggregation}(rows)"
        else:
            source, invalid, nonfinite = _metric_values(df, metric)
            metric_name = f"{metric.aggregation}({metric.column})"
        metric_names.append(metric_name)
        combined = work.copy()
        combined[metric_name] = source.loc[mask]
        if metric.aggregation != "count":
            combined = combined.loc[combined[metric_name].notna()]
        grouped = combined.groupby(group_columns, dropna=False, sort=False, observed=True)[metric_name]
        if metric.aggregation == "count":
            values = grouped.count() if metric.column else grouped.size()
        else:
            values = getattr(grouped, metric.aggregation)(min_count=1) if metric.aggregation == "sum" else getattr(grouped, metric.aggregation)()
        valid_rows = int(combined[metric_name].notna().sum()) if metric.column else len(combined)
        missing = int(df[metric.column].isna().sum()) if metric.column else 0
        output.append((metric_name, values, invalid, nonfinite, valid_rows, missing))
    index = output[0][1].index
    rows = []
    for key in index:
        key_tuple = key if isinstance(key, tuple) else (key,)
        item = {name: value for name, value in zip(group_columns, key_tuple)}
        for metric_name, values, _, _, _, _ in output:
            item[metric_name] = _plain(values.loc[key])
        rows.append(item)
    if plan.operation == "ranking":
        sort_metric = plan.rank_by or metric_names[0]
        present = [row for row in rows if row[sort_metric] is not None]
        missing = [row for row in rows if row[sort_metric] is None]
        present.sort(key=lambda row: row[sort_metric], reverse=plan.direction == "desc")
        rows = (present + missing)[:plan.top_n]
    else:
        rows.sort(key=lambda row: tuple(str(row[column]) for column in group_columns))
    details = {"rows": rows, "group_count": len(index),
               "metrics": [{"name": name, "invalid": invalid, "nonfinite": nonfinite,
                            "missing": missing, "valid_rows": valid_rows}
                           for name, _, invalid, nonfinite, valid_rows, missing in output],
               "groups_missing_keys_excluded": int((~mask).sum())}
    return _base_result(df, plan, details,
                        columns=tuple(group_columns + [m.column for m in plan.metrics if m.column]),
                        aggregation="; ".join(metric_names),
                        assumptions=("Rows missing any grouping key are excluded.",))


def _time_series(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    date_col = plan.date_column
    date_values = parse_dates(df[date_col])
    invalid_dates = int((df[date_col].notna() & date_values.isna()).sum())
    duplicates = int(date_values.dropna().duplicated(keep=False).sum())
    freq = {"day": "D", "week": "W", "month": "M", "year": "Y"}[plan.frequency]
    periods_all = date_values.dt.tz_localize(None).dt.to_period(freq)
    observed_periods = periods_all.dropna().drop_duplicates().sort_values()
    irregular_intervals = sum(
        int(right.ordinal - left.ordinal > 1)
        for left, right in zip(observed_periods.iloc[:-1], observed_periods.iloc[1:])
    )
    findings = []
    for metric in plan.metrics:
        values, invalid, nonfinite = _metric_values(df, metric)
        valid = periods_all.notna() & values.notna()
        grouped_frame = pd.DataFrame({"period": periods_all[valid], "value": values[valid]})
        grouped = grouped_frame.groupby("period", sort=True).value
        if metric.aggregation == "count":
            aggregate = grouped.count()
        else:
            aggregate = getattr(grouped, metric.aggregation)(min_count=1) if metric.aggregation == "sum" else getattr(grouped, metric.aggregation)()
        if len(aggregate):
            full_periods = pd.period_range(aggregate.index.min(), aggregate.index.max(), freq=freq)
            aggregate = aggregate.reindex(full_periods)
        else:
            full_periods = pd.PeriodIndex([], freq=freq)
        values_list = [{"period": str(period), "value": _plain(value),
                        "records": int(grouped_frame.period.eq(period).sum())}
                       for period, value in aggregate.items()]
        slope = None
        present = [(i, float(row["value"])) for i, row in enumerate(values_list) if row["value"] is not None]
        if plan.operation == "trend" and len(present) >= 2:
            slope = _finite(np.polyfit([point[0] for point in present], [point[1] for point in present], 1)[0])
        changes = []
        for previous, current in pairwise(values_list):
            prior_value, current_value = previous["value"], current["value"]
            if prior_value is None or current_value is None:
                continue
            delta = float(current_value) - float(prior_value)
            changes.append({"from_period": previous["period"], "to_period": current["period"],
                            "change": delta,
                            "percentage_change": (delta / float(prior_value) * 100)
                            if float(prior_value) != 0 else None})
        largest_increase = max(changes, key=lambda item: item["change"], default=None)
        largest_decrease = min(changes, key=lambda item: item["change"], default=None)
        findings.append({"metric": f"{metric.aggregation}({metric.column or 'rows'})", "values": values_list,
                         "period_changes": changes, "largest_increase": largest_increase,
                         "largest_decrease": largest_decrease,
                         "valid_records": int(valid.sum()), "missing_metric_or_date": int(len(df) - valid.sum()),
                         "missing_dates": int(date_values.isna().sum()),
                         "missing_metric": int(df[metric.column].isna().sum()) if metric.column else 0,
                         "invalid_metric_values": invalid, "nonfinite_metric_values": nonfinite,
                         "slope_per_period": slope})
    missing_periods = max((sum(item["value"] is None for item in series["values"])
                           for series in findings), default=0)
    return _base_result(df, plan, {"date_column": date_col, "frequency": plan.frequency,
                        "invalid_dates": invalid_dates, "duplicate_timestamps": duplicates,
                        "irregular_intervals": irregular_intervals,
                        "missing_periods": missing_periods, "findings": findings},
                        columns=(date_col,) + tuple(
                            metric.column for metric in plan.metrics if metric.column),
                        aggregation="time-bucket " + "; ".join(f"{m.aggregation}({m.column or 'rows'})" for m in plan.metrics),
                        assumptions=(f"The requested {plan.frequency} frequency is explicit; no frequency was inferred.",
                                     "Periods between the first and last observed bucket are shown, including empty buckets."))


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _plain(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Period):
        return str(value)
    return value


def execute_analysis(
    df: pd.DataFrame,
    plan: AnalysisPlan,
    quality: DatasetQualityEvidence | None = None,
) -> AnalysisResult:
    """Run a previously validated plan and return structured deterministic evidence."""
    if not isinstance(plan, AnalysisPlan):
        raise TypeError("execute_analysis requires a validated AnalysisPlan.")
    analysis_df = filter_dataframe(df, list(plan.filters)) if plan.filters else df
    if plan.operation == "distribution":
        result = _distribution(analysis_df, plan)
    elif plan.operation == "missing_patterns":
        result = _missing_patterns(analysis_df, plan)
    elif plan.operation == "outliers":
        result = _outliers(analysis_df, plan)
    elif plan.operation == "relationship":
        result = _relationships(analysis_df, plan)
    elif plan.operation in {"comparison", "segmentation", "ranking"}:
        result = _groups(analysis_df, plan)
    elif plan.operation in {"trend", "time_series"}:
        result = _time_series(analysis_df, plan)
    else:
        raise ValueError("Unsupported analytical operation.")
    relevant = set(plan.columns + plan.group_by)
    relevant.update(metric.column for metric in plan.metrics if metric.column is not None)
    if plan.date_column:
        relevant.add(plan.date_column)
    source_quality = tuple(
        {"column": item.column, "missing": item.missing_values,
         "invalid_numeric": item.invalid_numeric_values, "invalid_date": item.invalid_date_values}
        for item in (quality.columns if quality else ()) if item.column in relevant
    )
    return replace(result, rows_input=len(df), rows_after_filters=len(analysis_df),
                   rows_analyzed=len(analysis_df), rows_excluded=len(df) - len(analysis_df),
                   source_quality=source_quality)


def format_analysis_result(result: AnalysisResult) -> str:
    """Render grounded findings with sample sizes, scope and explicit caveats."""
    lines = [f"{result.operation.replace('_', ' ').capitalize()} examined {result.rows_analyzed:,} rows after filtering from {result.rows_input:,} input rows; {result.rows_excluded:,} rows were excluded by filters."]
    if result.filters:
        lines.append("Filters applied: " + "; ".join(
            f"{item['column']} {item['op']} {item.get('value', '')}" for item in result.filters) + ".")
    if result.aggregation:
        lines.append("Method: " + result.aggregation + ".")
    lines.extend(
        f"Source ingestion for {item['column']}: {item['missing']:,} genuinely missing cells, "
        f"{item['invalid_numeric']:,} invalid numeric cells, {item['invalid_date']:,} invalid date cells."
        for item in result.source_quality
        if item["missing"] or item["invalid_numeric"] or item["invalid_date"]
    )
    details = result.details
    if result.operation == "distribution":
        for name, item in details["columns"].items():
            if item["kind"] == "numerical":
                lines.append(f"- {name}: n={item['n']:,}, mean={_display(item['mean'])}, median={_display(item['median'])}, range={_display(item['min'])} to {_display(item['max'])}; histogram has {len(item['histogram'])} bins.")
            elif item["kind"] in {"categorical", "text"}:
                tops = ", ".join(f"{v['value']} ({v['count']:,}, {v['percentage']:.1f}%)" for v in item["top_categories"])
                lines.append(f"- {name}: {item['distinct']:,} distinct values among {item['n']:,} nonmissing records. Top values: {tops or 'none' }.")
            else:
                lines.append(f"- {name}: {item['n']:,} valid dates from {item['earliest']} to {item['latest']}; {item['invalid']:,} invalid dates.")
    elif result.operation == "missing_patterns":
        lines.append(f"{details['rows_with_missing']:,} rows have at least one missing selected value; {details['complete_rows']:,} are complete.")
        lines.extend(f"- {item['column']}: {item['missing']:,} missing ({item['missing_percentage']:.1f}%)." for item in details["columns"])
        lines.extend(f"- Co-missing columns {', '.join(item['missing_columns']) or '(complete)'}: {item['rows']:,} rows." for item in details["patterns"][:5])
    elif result.operation == "outliers":
        for item in details["findings"]:
            lines.append(f"- {item['column']}: {item['outlier_count']:,} observations outside [{_display(item['lower_fence'])}, {_display(item['upper_fence'])}] using 1.5×IQR, from n={item['n']:,}; missing={item['missing']:,}, invalid={item['invalid']:,}, nonfinite={item['nonfinite']:,}; examples: {item['examples']}.")
    elif result.operation == "relationship":
        for item in details["pairs"]:
            lines.append(f"- {item['left']} vs {item['right']}: n={item['n']:,} complete pairs, excluded={item['excluded']:,}; missing {item['left']}={item['missing_values'][item['left']]:,}, {item['right']}={item['missing_values'][item['right']]:,}; Pearson r={_display(item['pearson'])}, Spearman rho={_display(item['spearman'])}, sample covariance={_display(item['covariance_sample'])}.")
    elif result.operation in {"comparison", "segmentation", "ranking"}:
        lines.extend("- " + ", ".join(f"{key}={_display(value)}" for key, value in row.items()) for row in details["rows"])
        lines.append(f"{details['group_count']:,} groups observed; {details['groups_missing_keys_excluded']:,} rows missing a grouping key were excluded.")
        lines.extend(f"Metric {item['name']}: n={item['valid_rows']:,}, missing={item['missing']:,}, invalid={item['invalid']:,}, nonfinite={item['nonfinite']:,}." for item in details["metrics"])
    elif result.operation in {"trend", "time_series"}:
        lines.append(f"Time buckets: {details['frequency']}; date column: {details['date_column']}; invalid dates: {details['invalid_dates']:,}; duplicate timestamps: {details['duplicate_timestamps']:,}; gaps between observed buckets: {details['irregular_intervals']:,}; empty periods within range: {details['missing_periods']:,}.")
        for item in details["findings"]:
            lines.append(f"- {item['metric']}: valid records={item['valid_records']:,}; missing metric values={item['missing_metric']:,}, missing dates={item['missing_dates']:,}, invalid metric values={item['invalid_metric_values']:,}; linear slope per period={_display(item['slope_per_period'])}.")
            lines.extend(f"  {value['period']}: {_display(value['value'])} (n={value['records']:,})" for value in item["values"])
            lines.extend(f"  Period change {change['from_period']} to {change['to_period']}: {_display(change['change'])} ({_display(change['percentage_change'])}% where prior value was nonzero)." for change in item["period_changes"])
    lines.extend("Assumption: " + item for item in result.assumptions)
    lines.extend("Limitation: " + item for item in result.limitations)
    return "\n".join(lines)


def _display(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.4g}"
    return str(value)
