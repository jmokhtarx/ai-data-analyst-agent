"""Validated, read-only analytical operations on a DataFrame."""

import math
import re

import pandas as pd

from tools.dataset_loader import coerce_numeric, detect_column_type, parse_dates

AGGREGATIONS = {"sum", "mean", "median", "min", "max", "count", "distinct_count", "std", "percentage"}
NUMERIC_AGGS = {"sum", "mean", "median", "min", "max", "std"}
FILTERS = {"eq", "ne", "gt", "gte", "lt", "lte", "between", "is_missing", "not_missing"}
DATE_FREQUENCIES = {"day": "D", "month": "M", "year": "Y"}
MAX_FORMATTED_QUERY_ROWS = 100


def _column(df, name):
    if not isinstance(name, str) or name not in df.columns:
        raise ValueError(f"Unknown column {name!r}. Available columns: {', '.join(map(str, df.columns))}.")
    if not isinstance(df[name], pd.Series):
        raise ValueError(f"Column {name!r} is duplicated. Use unique column names.")  # noqa: TRY004
    return name


def _numbers(series):
    values = coerce_numeric(series)
    if (series.notna() & values.isna()).any():
        raise ValueError(f"Column {series.name!r} contains invalid numeric values.")
    return values


def _dates(series):
    if pd.api.types.is_numeric_dtype(series):
        raise ValueError(f"Column {series.name!r} is numeric, not a date column.")
    values = parse_dates(series)
    if (series.notna() & values.isna()).any():
        raise ValueError(f"Column {series.name!r} contains invalid dates.")
    return values


def _filter_mask(df, condition):
    if not isinstance(condition, dict) or not isinstance(condition.get("op"), str) or condition["op"] not in FILTERS:
        raise ValueError("Unsupported filter operator.")
    if set(condition) - {"column", "op", "value"}:
        raise ValueError("Filter contains unsupported fields.")
    col = _column(df, condition.get("column"))
    op = condition["op"]
    series = df[col]
    if op == "is_missing":
        return series.isna()
    if op == "not_missing":
        return series.notna()
    if "value" not in condition or condition["value"] is None:
        raise ValueError(f"Filter on {col!r} requires a value.")
    value = condition["value"]
    if op == "between" and (not isinstance(value, list) or len(value) != 2):
        raise ValueError("Between requires two values.")
    kind = detect_column_type(series)
    try:
        if kind == "datetime":
            series = _dates(series)
            value = [pd.to_datetime(v, utc=True) for v in value] if op == "between" else pd.to_datetime(value, utc=True)
            if any(pd.isna(v) for v in (value if isinstance(value, list) else [value])):
                raise ValueError("Date filter requires valid dates.")
            if op == "between" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(condition["value"][1])):
                value[1] += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        elif kind == "numerical":
            series = _numbers(series)
            value = [float(v) for v in value] if op == "between" else float(value)
            if not all(math.isfinite(v) for v in (value if isinstance(value, list) else [value])):
                raise ValueError("Nonfinite filter value.")
        elif op not in {"eq", "ne"}:
            raise ValueError(f"Ordered filters require a numeric or date column, got {col!r}.")
        if op == "between":
            if value[0] > value[1]:
                raise ValueError("Filter range starts after it ends.")
            mask = series.between(value[0], value[1])
        else:
            mask = {"eq": series.eq, "ne": series.ne, "gt": series.gt, "gte": series.ge,
                    "lt": series.lt, "lte": series.le}[op](value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid filter for column {col!r}: {exc}") from exc
    return (mask & series.notna()).fillna(False)


def filter_dataframe(df: pd.DataFrame, filters: list) -> pd.DataFrame:
    """Return a copy of rows matching the same validated filters as execute_query."""
    if not isinstance(filters, list) or not filters:
        raise ValueError("At least one filter is required.")
    mask = pd.Series(True, index=df.index)
    for condition in filters:
        mask &= _filter_mask(df, condition)
    return df.loc[mask].copy()


def _plain(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Period):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _vectorized_group_rows(work: pd.DataFrame, group_cols: list[str], metrics: list[dict], names: list[str]) -> list[dict]:
    """Aggregate ordinary grouped metrics in pandas instead of slicing every group in Python."""
    grouped = work.groupby(group_cols, dropna=False, sort=False, observed=True)
    group_index = grouped.size().index
    values = pd.DataFrame(index=group_index)
    for metric, name in zip(metrics, names):
        op, column = metric["op"], metric.get("column")
        if op == "count" and column is None:
            values[name] = grouped.size()
        elif op == "count":
            values[name] = grouped[column].count()
        elif op == "distinct_count":
            values[name] = grouped[column].nunique(dropna=True)
        elif op == "sum":
            values[name] = grouped[column].sum(min_count=1)
        else:
            values[name] = getattr(grouped[column], op)()

    key_values = list(group_index)
    columns = {name: values[name].tolist() for name in names}
    rows = []
    for position, key in enumerate(key_values):
        key = (key,) if len(group_cols) == 1 else key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, map(_plain, key)))
        row.update({name: _plain(columns[name][position]) for name in names})
        rows.append(row)
    return rows


def execute_query(df: pd.DataFrame, spec: dict) -> dict:
    """Execute a constrained query. Missing group keys form their own group.

    Count excludes missing column values; count without a column counts rows.
    Percentage uses all filtered rows as its denominator, including missing values.
    Standard deviation uses the sample convention (ddof=1).
    """
    if not isinstance(spec, dict):
        raise ValueError("A query must be an object.")  # noqa: TRY004
    if set(spec) - {"filters", "group_by", "aggregations", "date_group", "sort", "limit", "select"}:
        raise ValueError("Query contains unsupported operations.")
    filters = spec.get("filters", [])
    groups = spec.get("group_by", [])
    metrics = spec.get("aggregations", [])
    select = spec.get("select")
    if not isinstance(filters, list) or not isinstance(groups, list) or not isinstance(metrics, list):
        raise ValueError("Provide lists of filters, groups and aggregations.")  # noqa: TRY004
    if select is not None and (not isinstance(select, list) or not select or groups or metrics or spec.get("date_group")):
        raise ValueError("Select requires columns and cannot be combined with grouping or aggregations.")
    if select is None and not metrics:
        raise ValueError("Provide at least one aggregation or select columns.")
    mask = pd.Series(True, index=df.index)
    for condition in filters:
        mask &= _filter_mask(df, condition)
    if select is not None:
        columns = [_column(df, c) for c in select]
        if len(set(columns)) != len(columns):
            raise ValueError("Selected columns must be distinct.")
        work = df.loc[mask, columns]
        sort = spec.get("sort")
        if sort is not None:
            if not isinstance(sort, dict) or sort.get("column") not in columns or sort.get("direction", "desc") not in ("asc", "desc"):
                raise ValueError("Sort must use a selected column and asc or desc direction.")
            if set(sort) - {"column", "direction"}:
                raise ValueError("Sort contains unsupported fields.")
            work = work.sort_values(sort["column"], ascending=sort.get("direction", "desc") == "asc",
                                    kind="stable", na_position="last")
        limit = spec.get("limit")
        if limit is not None:
            if type(limit) is not int or limit < 1:
                raise ValueError("Limit must be a positive integer.")
            work = work.head(limit)
        rows = [dict(zip(columns, map(_plain, row))) for row in work.itertuples(index=False, name=None)]
        return {"operation": "query_dataset", "spec": spec, "matched_rows": int(mask.sum()), "rows": rows}
    group_cols = [_column(df, c) for c in groups]
    if len(set(group_cols)) != len(group_cols):
        raise ValueError("Grouping columns must be distinct.")
    date_group = spec.get("date_group")
    date_col = None
    if date_group is not None:
        if not isinstance(date_group, dict) or not isinstance(date_group.get("frequency"), str) or date_group["frequency"] not in DATE_FREQUENCIES:
            raise ValueError("Date grouping frequency must be day, month or year.")
        if set(date_group) - {"column", "frequency"}:
            raise ValueError("Date grouping contains unsupported fields.")
        date_col = _column(df, date_group.get("column"))
        if date_col not in group_cols:
            group_cols.append(date_col)
    names = []
    needed = list(group_cols)
    for metric in metrics:
        if not isinstance(metric, dict) or not isinstance(metric.get("op"), str) or metric["op"] not in AGGREGATIONS:
            raise ValueError("Unsupported aggregation.")
        if set(metric) - {"op", "column", "alias", "value"}:
            raise ValueError("Aggregation contains unsupported fields.")
        op = metric["op"]
        col = metric.get("column")
        if col is not None:
            _column(df, col)
            needed.append(col)
        elif op != "count":
            raise ValueError(f"{op} requires a column.")
        if op == "percentage" and "value" not in metric:
            raise ValueError("Percentage requires a comparison value.")
        if op == "percentage" and (metric["value"] is None or isinstance(metric["value"], (list, dict))):
            raise ValueError("Percentage requires a single nonmissing comparison value.")
        name = metric.get("alias") or f"{op}({col or 'rows'})"
        if not isinstance(name, str) or name in names or name in group_cols:
            raise ValueError("Aggregation names must be unique and distinct from grouping columns.")
        names.append(name)
    work = df.loc[mask, list(dict.fromkeys(needed))].copy()
    if date_col:
        work[date_col] = _dates(work[date_col]).dt.tz_localize(None).dt.to_period(
            DATE_FREQUENCIES[date_group["frequency"]]
        )
    for metric in metrics:
        if metric["op"] in NUMERIC_AGGS:
            col = metric["column"]
            work[col] = _numbers(work[col])
    if group_cols and all(metric["op"] != "percentage" for metric in metrics):
        rows = _vectorized_group_rows(work, group_cols, metrics, names)
    else:
        parts = work.groupby(group_cols, dropna=False, sort=False, observed=True) if group_cols else [((), work)]
        rows = []
        for key, frame in parts:
            key = (key,) if len(group_cols) == 1 else key if isinstance(key, tuple) else (key,)
            row = dict(zip(group_cols, map(_plain, key)))
            for metric, name in zip(metrics, names):
                op, col = metric["op"], metric.get("column")
                series = frame[col] if col is not None else None
                if op == "count":
                    value = len(frame) if series is None else series.count()
                elif op == "distinct_count":
                    value = series.nunique(dropna=True)
                elif op == "percentage":
                    value = float(series.eq(metric["value"]).fillna(False).sum() / len(frame) * 100) if len(frame) else None
                elif series.dropna().empty:
                    value = None
                else:
                    try:
                        value = getattr(series, op)()
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Cannot calculate {op} for {col!r}.") from exc
                row[name] = _plain(value)
            rows.append(row)
    sort = spec.get("sort")
    if sort is not None:
        if not isinstance(sort, dict) or sort.get("column") not in group_cols + names:
            raise ValueError("Sort column must be a grouping column or aggregation name.")
        if set(sort) - {"column", "direction"}:
            raise ValueError("Sort contains unsupported fields.")
        if sort.get("direction", "desc") not in ("asc", "desc"):
            raise ValueError("Sort direction must be asc or desc.")
        column = sort["column"]
        # Stable sort preserves input order for ties, including at the limit.
        present = [row for row in rows if row[column] is not None]
        missing = [row for row in rows if row[column] is None]
        rows = sorted(present, key=lambda row: row[column], reverse=sort.get("direction", "desc") == "desc") + missing
    limit = spec.get("limit")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("Limit must be a positive integer.")
        rows = rows[:limit]
    return {"operation": "query_dataset", "spec": spec, "matched_rows": int(mask.sum()), "rows": rows}


def format_query_result(result):
    """Render calculated values directly so the model cannot alter numbers."""
    if not result["matched_rows"] or not result["rows"]:
        return "No records matched the requested filters. Try a different filter or date range."
    def display(value):
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:,.12g}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    spec = result["spec"]
    percentages = {m.get("alias") or f"percentage({m.get('column') or 'rows'})"
                   for m in spec.get("aggregations", []) if m["op"] == "percentage"}
    rows = result["rows"]
    shown_rows = rows[:MAX_FORMATTED_QUERY_ROWS]
    lines = ["- " + ", ".join(
        f"{key}: {display(value)}{'%' if key in percentages and value is not None else ''}"
        for key, value in row.items()) for row in shown_rows]
    methods = [f"{m['op']}({m.get('column') or 'rows'})" for m in spec.get("aggregations", [])]
    lead = []
    metrics = spec.get("aggregations", [])
    if len(metrics) == 1:
        metric = metrics[0]
        key = metric.get("alias") or f"{metric['op']}({metric.get('column') or 'rows'})"
        if len(result["rows"]) == 1 and not spec.get("group_by") and not spec.get("date_group"):
            value = result["rows"][0].get(key)
            if value is not None:
                suffix = "%" if metric["op"] == "percentage" else ""
                lead.append(f"The {metric['op'].replace('_', ' ')} of {metric.get('column') or 'rows'} "
                            f"is {display(value)}{suffix}, based on {result['matched_rows']:,} matching rows.")
        elif (spec.get("group_by") or spec.get("date_group")) and len(result["rows"]) > 1:
            high = low = None
            numeric_count = 0
            for row in rows:
                value = row.get(key)
                if not isinstance(value, (int, float)):
                    continue
                numeric_count += 1
                if high is None or value > high[key]:
                    high = row
                if low is None or value < low[key]:
                    low = row
            if numeric_count > 1:
                groups = spec.get("group_by") or [spec["date_group"]["column"]]
                high_label = ", ".join(str(high.get(group)) for group in groups)
                low_label = ", ".join(str(low.get(group)) for group in groups)
                scope = ("Among the displayed groups" if len(rows) <= len(shown_rows)
                         else f"Across {numeric_count:,} groups with numeric values")
                lead.append(f"{scope}, {high_label} has the highest {key} "
                            f"({display(high[key])}) and {low_label} the lowest ({display(low[key])}).")
    if methods:
        lines.append("Calculated using " + ", ".join(methods) + ".")
    if len(rows) > len(shown_rows):
        lines.append(
            f"Showing the first {len(shown_rows):,} of {len(rows):,} result rows; "
            "add sorting and a limit to focus the output."
        )
    return "\n".join(lead + lines)
