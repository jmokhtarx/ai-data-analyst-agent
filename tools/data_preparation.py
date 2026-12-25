"""Explicit, deterministic DataFrame preparation operations with audit records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from tools.dataset_loader import coerce_numeric, parse_dates
from tools.query_engine import filter_dataframe


class PreparationError(ValueError):
    """A requested preparation operation could not be safely applied."""

    def __init__(self, message: str, *, code: str = "invalid_preparation"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PreparationRecord:
    operation: str
    parameters: tuple[tuple[str, Any], ...]
    before_rows: int
    after_rows: int
    before_columns: int
    after_columns: int
    affected_rows: int
    affected_cells: int
    summary: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PreparationResult:
    dataframe: pd.DataFrame
    record: PreparationRecord


def _columns(df: pd.DataFrame, values, *, allow_empty: bool = False) -> list[str]:
    if isinstance(values, str):
        values = [values]
    if values is None:
        values = []
    if not isinstance(values, (list, tuple, set)):
        raise PreparationError("columns must be a column name or a sequence of names.")
    result = list(values)
    if not result and not allow_empty:
        raise PreparationError("Select at least one column for this operation.")
    if len(set(result)) != len(result):
        raise PreparationError("Column selection contains duplicates.")
    missing = [name for name in result if name not in df.columns]
    if missing:
        raise PreparationError(f"Unknown column(s): {', '.join(map(str, missing))}.", code="unknown_column")
    return result


def _numeric_values(series: pd.Series, column: str) -> pd.Series:
    converted = coerce_numeric(series)
    invalid = int((series.notna() & converted.isna()).sum())
    if invalid:
        raise PreparationError(
            f"Column {column!r} has {invalid} nonmissing value(s) that cannot be converted to numbers.",
            code="invalid_conversion",
        )
    return converted


def _record(source, output, operation, parameters, affected_rows, affected_cells, summary):
    return PreparationRecord(
        operation=operation,
        parameters=tuple(sorted(parameters.items())),
        before_rows=len(source),
        after_rows=len(output),
        before_columns=len(source.columns),
        after_columns=len(output.columns),
        affected_rows=int(affected_rows),
        affected_cells=int(affected_cells),
        summary=summary,
    )


def apply_preparation(df: pd.DataFrame, operation: str, **parameters) -> PreparationResult:
    """Apply one explicitly requested operation and return a new frame and evidence.

    Supported operation names: ``drop_missing_rows``, ``drop_missing_columns``,
    ``impute``, ``drop_duplicates``, ``convert_type``, ``detect_outliers``,
    ``treat_outliers``, ``normalize_strings``, ``select_columns``, ``rename_columns``,
    ``derive_column``, ``filter_rows``, and ``sort_rows``.
    """
    if not isinstance(df, pd.DataFrame):
        raise PreparationError("Preparation requires a pandas DataFrame.")
    if not operation or not isinstance(operation, str):
        raise PreparationError("A preparation operation name is required.")

    source = df
    output = df
    affected_rows = affected_cells = 0
    summary = ""

    if operation == "drop_missing_rows":
        selected = _columns(df, parameters.get("columns"))
        missing_mask = df[selected].isna().any(axis=1)
        affected_rows = int(missing_mask.sum())
        output = df.loc[~missing_mask].copy()
        affected_cells = affected_rows * len(df.columns)
        summary = f"Dropped {affected_rows} row(s) missing values in the selected columns."

    elif operation == "drop_missing_columns":
        threshold = parameters.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise PreparationError("threshold must be a missing fraction from 0 to 1.")
        fractions = df.isna().mean() if len(df) else pd.Series(0.0, index=df.columns)
        dropped = [column for column in df.columns if fractions[column] >= threshold]
        if len(dropped) == len(df.columns):
            raise PreparationError("The threshold would remove every column; choose a stricter threshold.")
        output = df.drop(columns=dropped).copy()
        affected_cells = len(df) * len(dropped)
        summary = f"Dropped {len(dropped)} column(s) at or above {threshold:.1%} missingness."

    elif operation == "impute":
        selected = _columns(df, parameters.get("columns"))
        method = parameters.get("method")
        if method not in {"mean", "median", "mode", "value", "ffill", "bfill"}:
            raise PreparationError("method must be mean, median, mode, value, ffill, or bfill.")
        if method == "value" and "value" not in parameters:
            raise PreparationError("An explicit value is required for value imputation.")
        output = df.copy(deep=True)
        for column in selected:
            series = output[column]
            missing_count = int(series.isna().sum())
            affected_cells += missing_count
            if method in {"mean", "median"}:
                values = _numeric_values(series, column)
                fill_value = values.mean() if method == "mean" else values.median()
                if pd.isna(fill_value):
                    raise PreparationError(f"Column {column!r} has no numeric value to impute from.")
            elif method == "mode":
                modes = series.mode(dropna=True)
                if modes.empty:
                    raise PreparationError(f"Column {column!r} has no observed value for mode imputation.")
                fill_value = modes.iloc[0]
            elif method == "value":
                fill_value = parameters["value"]
                if pd.api.types.is_numeric_dtype(series.dtype):
                    try:
                        fill_value = float(fill_value)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise PreparationError(
                            f"The explicit fill value is not numeric for column {column!r}.",
                            code="invalid_fill_value",
                        ) from exc
                elif pd.api.types.is_datetime64_any_dtype(series.dtype):
                    fill_value = parse_dates(pd.Series([fill_value])).iloc[0]
                    if pd.isna(fill_value):
                        raise PreparationError(
                            f"The explicit fill value is not a valid date for column {column!r}.",
                            code="invalid_fill_value",
                        )
            else:
                output[column] = series.ffill() if method == "ffill" else series.bfill()
                affected_cells -= int(output[column].isna().sum())
                continue
            output[column] = series.fillna(fill_value)
        affected_rows = int((df[selected].isna().any(axis=1) & output[selected].notna().all(axis=1)).sum())
        summary = f"Imputed {affected_cells} missing cell(s) using {method}."

    elif operation == "drop_duplicates":
        selected = _columns(df, parameters.get("columns"), allow_empty=True)
        duplicate_mask = df.duplicated(subset=selected or None, keep="first")
        affected_rows = int(duplicate_mask.sum())
        output = df.loc[~duplicate_mask].copy()
        affected_cells = affected_rows * len(df.columns)
        summary = f"Dropped {affected_rows} duplicate row(s)."

    elif operation == "convert_type":
        selected = _columns(df, parameters.get("column"))
        column = selected[0]
        target = parameters.get("target")
        series = df[column]
        output = df.copy(deep=True)
        if target == "numeric":
            output[column] = _numeric_values(series, column)
        elif target == "date":
            converted = parse_dates(series)
            invalid = int((series.notna() & converted.isna()).sum())
            if invalid:
                raise PreparationError(
                    f"Column {column!r} has {invalid} nonmissing value(s) that cannot be parsed as dates.",
                    code="invalid_conversion",
                )
            output[column] = converted
        elif target == "category":
            output[column] = series.astype("category")
        elif target == "string":
            output[column] = series.astype("string")
        else:
            raise PreparationError("target must be numeric, date, category, or string.")
        affected_cells = int(series.notna().sum())
        summary = f"Converted {column!r} to {target}."

    elif operation in {"detect_outliers", "treat_outliers"}:
        selected = _columns(df, parameters.get("columns"))
        method = parameters.get("method", "iqr")
        threshold = parameters.get("threshold", 1.5 if method == "iqr" else 3.0)
        if method not in {"iqr", "zscore"}:
            raise PreparationError("Outlier method must be iqr or zscore.")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold <= 0:
            raise PreparationError("Outlier threshold must be a positive number.")
        masks = {}
        bounds = {}
        for column in selected:
            values = _numeric_values(df[column], column)
            valid = values.dropna()
            if valid.empty:
                raise PreparationError(f"Column {column!r} has no numeric values for outlier analysis.")
            if method == "iqr":
                q1, q3 = valid.quantile([0.25, 0.75])
                spread = float(q3 - q1)
                lower, upper = float(q1 - threshold * spread), float(q3 + threshold * spread)
            else:
                mean, std = float(valid.mean()), float(valid.std(ddof=0))
                if len(valid) < 3 or std == 0:
                    raise PreparationError(f"Column {column!r} does not support z-score screening.")
                lower, upper = mean - threshold * std, mean + threshold * std
            mask = values.lt(lower) | values.gt(upper)
            masks[column] = mask.fillna(False)
            bounds[column] = (lower, upper)
        row_mask = pd.DataFrame(masks, index=df.index).any(axis=1)
        affected_rows = int(row_mask.sum())
        affected_cells = sum(int(mask.sum()) for mask in masks.values())
        if operation == "detect_outliers":
            summary = f"Detected {affected_cells} outlier cell(s) across {affected_rows} row(s); values were not changed."
        else:
            if parameters.get("confirmed") is not True:
                raise PreparationError("Outlier treatment requires confirmed=True.", code="confirmation_required")
            treatment = parameters.get("treatment")
            if treatment not in {"filter", "cap"}:
                raise PreparationError("treatment must be filter or cap.")
            output = df.copy(deep=True)
            if treatment == "filter":
                output = output.loc[~row_mask].copy()
            else:
                for column, mask in masks.items():
                    lower, upper = bounds[column]
                    values = _numeric_values(output[column], column)
                    output[column] = values.clip(lower=lower, upper=upper)
            summary = f"Applied confirmed {treatment} treatment to {affected_cells} outlier cell(s)."

    elif operation == "normalize_strings":
        selected = _columns(df, parameters.get("columns"))
        mode = parameters.get("mode", "strip")
        if mode not in {"strip", "casefold", "strip_casefold"}:
            raise PreparationError("mode must be strip, casefold, or strip_casefold.")
        output = df.copy(deep=True)
        affected_cells = 0
        for column in selected:
            if not (pd.api.types.is_object_dtype(df[column])
                    or pd.api.types.is_string_dtype(df[column])
                    or isinstance(df[column].dtype, pd.CategoricalDtype)):
                raise PreparationError(f"Column {column!r} is not a string or category column.")
            values = df[column].astype("string")
            normalized = values.str.strip() if mode in {"strip", "strip_casefold"} else values
            if mode in {"casefold", "strip_casefold"}:
                normalized = normalized.str.casefold()
            affected_cells += int((values.fillna("<NA>") != normalized.fillna("<NA>")).sum())
            output[column] = normalized
        summary = f"Normalized {affected_cells} string cell(s) using {mode}."

    elif operation == "select_columns":
        selected = _columns(df, parameters.get("columns"))
        output = df.loc[:, selected].copy()
        summary = f"Selected {len(selected)} column(s)."

    elif operation == "rename_columns":
        mapping = parameters.get("mapping")
        if not isinstance(mapping, dict) or not mapping:
            raise PreparationError("mapping must map one or more existing names to new names.")
        _columns(df, list(mapping))
        if any(not isinstance(name, str) or not name.strip() for name in mapping.values()):
            raise PreparationError("New column names must be nonempty strings.")
        renamed = [mapping.get(column, column) for column in df.columns]
        if len(set(renamed)) != len(renamed):
            raise PreparationError("Renaming would create duplicate column names.")
        output = df.rename(columns=mapping).copy()
        affected_cells = len(df) * len(mapping)
        summary = f"Renamed {len(mapping)} column(s)."

    elif operation == "derive_column":
        name = parameters.get("name")
        left = parameters.get("left")
        right = parameters.get("right")
        operator = parameters.get("operator")
        if not isinstance(name, str) or not name.strip() or name in df.columns:
            raise PreparationError("The derived column name must be nonempty and must not already exist.")
        if left not in df.columns:
            raise PreparationError(f"Unknown left operand column {left!r}.", code="unknown_column")
        if operator not in {"add", "subtract", "multiply", "divide"}:
            raise PreparationError("operator must be add, subtract, multiply, or divide.")
        lhs = _numeric_values(df[left], left)
        if isinstance(right, str) and right in df.columns:
            rhs = _numeric_values(df[right], right)
        elif isinstance(right, (int, float)) and not isinstance(right, bool):
            rhs = float(right)
        else:
            raise PreparationError("right must be a numeric constant or an existing column name.")
        if operator == "divide" and isinstance(rhs, pd.Series) and bool(rhs.eq(0).any()):
            raise PreparationError("Division by zero is not allowed in a derived column.")
        if operator == "divide" and isinstance(rhs, (int, float)) and rhs == 0:
            raise PreparationError("Division by zero is not allowed in a derived column.")
        operation_fn = {"add": lambda a, b: a + b, "subtract": lambda a, b: a - b,
                        "multiply": lambda a, b: a * b, "divide": lambda a, b: a / b}[operator]
        derived = operation_fn(lhs, rhs)
        if not np.isfinite(derived.dropna().to_numpy(dtype=float)).all():
            raise PreparationError("The derived values contain nonfinite results.")
        output = df.copy(deep=True)
        output[name] = derived
        affected_cells = len(df)
        summary = f"Created {name!r} using the safe {operator} operation."

    elif operation == "filter_rows":
        filters = parameters.get("filters")
        try:
            output = filter_dataframe(df, filters)
        except ValueError as exc:
            raise PreparationError(f"The requested row filter is invalid: {exc}",
                                   code="invalid_filter") from exc
        affected_rows = len(df) - len(output)
        affected_cells = affected_rows * len(df.columns)
        summary = f"Filtered out {affected_rows} row(s)."

    elif operation == "sort_rows":
        selected = _columns(df, parameters.get("column"))
        ascending = parameters.get("ascending", True)
        if not isinstance(ascending, bool):
            raise PreparationError("ascending must be a boolean.")
        output = df.sort_values(selected[0], ascending=ascending, kind="stable").copy()
        summary = f"Sorted rows by {selected[0]!r}."

    else:
        raise PreparationError(f"Unsupported preparation operation {operation!r}.", code="unsupported_operation")

    record = _record(source, output, operation, parameters, affected_rows, affected_cells, summary)
    return PreparationResult(output, record)
