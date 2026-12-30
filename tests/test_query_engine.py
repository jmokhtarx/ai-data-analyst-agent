import pandas as pd
import pytest

from tools.query_engine import execute_query, format_query_result


@pytest.fixture
def transactions():
    return pd.DataFrame({
        "Revenue": [10, 20, 30, 40, 50, 60],
        "Region": ["Cairo", "Giza", "Cairo", None, "Giza", "Cairo"],
        "Status": ["Completed", "Pending", "Completed", "Completed", "Pending", "Completed"],
        "Date": ["2025-01-01", "2025-01-15", "2025-02-01", "2025-02-28", "2025-03-01", None],
    })


def query(df, **kwargs):
    return execute_query(df, {"aggregations": [{"op": "sum", "column": "Revenue", "alias": "total"}], **kwargs})


@pytest.mark.parametrize(("op", "expected"), [
    ("sum", 210), ("mean", 35), ("median", 35), ("min", 10), ("max", 60),
    ("count", 6), ("distinct_count", 6), ("std", 18.708286933869708),
])
def test_aggregations(transactions, op, expected):
    result = execute_query(transactions, {"aggregations": [{"op": op, "column": "Revenue"}]})
    assert result["rows"][0][f"{op}(Revenue)"] == pytest.approx(expected)


def test_filters(transactions):
    result = query(transactions, filters=[
        {"column": "Revenue", "op": "gt", "value": 15},
        {"column": "Region", "op": "eq", "value": "Cairo"},
    ])
    assert result["rows"] == [{"total": 90}]
    assert result["matched_rows"] == 2
    assert query(transactions, filters=[{"column": "Region", "op": "is_missing"}])["rows"] == [{"total": 40}]


def test_groups_and_ranking(transactions):
    result = query(transactions, group_by=["Region"],
                   aggregations=[{"op": "sum", "column": "Revenue", "alias": "total"},
                                 {"op": "count", "alias": "orders"}],
                   sort={"column": "total", "direction": "desc"}, limit=2)
    assert result["rows"] == [{"Region": "Cairo", "total": 100, "orders": 3},
                              {"Region": "Giza", "total": 70, "orders": 2}]
    all_rows = query(transactions, group_by=["Region"])["rows"]
    assert {"Region": None, "total": 40} in all_rows
    bottom = query(transactions, group_by=["Region"], sort={"column": "total", "direction": "asc"}, limit=1)
    assert bottom["rows"][0]["total"] == 40


def test_vectorized_group_metrics_match_pandas_with_missing_keys_and_values():
    frame = pd.DataFrame({"group": ["A", "A", "B", None, "B"],
                          "value": [1.5, None, 4.0, 2.0, 8.0],
                          "label": ["x", "x", "y", "x", None]})
    result = execute_query(frame, {"group_by": ["group"], "aggregations": [
        {"op": "sum", "column": "value", "alias": "sum"},
        {"op": "mean", "column": "value", "alias": "mean"},
        {"op": "count", "column": "value", "alias": "valid"},
        {"op": "count", "alias": "rows"},
        {"op": "distinct_count", "column": "label", "alias": "labels"},
        {"op": "max", "column": "value", "alias": "max"},
    ]})
    actual = {row["group"]: row for row in result["rows"]}
    expected = frame.groupby("group", dropna=False, sort=False).agg(
        sum=("value", lambda values: values.sum(min_count=1)), mean=("value", "mean"),
        valid=("value", "count"), rows=("value", "size"), labels=("label", "nunique"),
        max=("value", "max"),
    )
    for group, row in expected.iterrows():
        key = None if pd.isna(group) else group
        for column in expected.columns:
            if pd.isna(row[column]):
                assert actual[key][column] is None
            else:
                assert actual[key][column] == pytest.approx(row[column])


def test_vectorized_multiple_group_columns_and_supported_metrics_match_pandas():
    frame = pd.DataFrame({
        "region": ["East", "East", "East", "West", "West", None],
        "channel": ["A", "A", "B", "A", "B", "A"],
        "amount": [10.0, None, 30.0, 20.0, 40.0, 50.0],
        "label": ["x", "x", "y", "x", None, "y"],
    })
    metrics = [
        {"op": "sum", "column": "amount", "alias": "sum"},
        {"op": "mean", "column": "amount", "alias": "mean"},
        {"op": "median", "column": "amount", "alias": "median"},
        {"op": "min", "column": "amount", "alias": "min"},
        {"op": "max", "column": "amount", "alias": "max"},
        {"op": "std", "column": "amount", "alias": "std"},
        {"op": "count", "column": "amount", "alias": "valid"},
        {"op": "count", "alias": "rows"},
        {"op": "distinct_count", "column": "label", "alias": "distinct"},
    ]
    actual = execute_query(frame, {"group_by": ["region", "channel"], "aggregations": metrics})["rows"]
    actual_by_key = {(row["region"], row["channel"]): row for row in actual}
    expected_by_key = {}
    for key, group in frame.groupby(["region", "channel"], dropna=False, sort=False, observed=True):
        normalized_key = tuple(None if pd.isna(value) else value for value in key)
        values = group["amount"]
        expected_by_key[normalized_key] = {
            "sum": values.sum(min_count=1), "mean": values.mean(), "median": values.median(),
            "min": values.min(), "max": values.max(), "std": values.std(),
            "valid": values.count(), "rows": len(group), "distinct": group["label"].nunique(dropna=True),
        }

    assert set(actual_by_key) == set(expected_by_key)
    for key, expected in expected_by_key.items():
        for metric, value in expected.items():
            if pd.isna(value):
                assert actual_by_key[key][metric] is None
            else:
                assert actual_by_key[key][metric] == pytest.approx(value)


def test_multi_group_percentage_uses_each_full_group_denominator():
    frame = pd.DataFrame({
        "region": ["East", "East", "East", "West", "West", None],
        "channel": ["A", "A", "B", "A", "B", "A"],
        "status": ["Done", None, "Done", "Open", "Done", "Done"],
    })
    result = execute_query(frame, {
        "group_by": ["region", "channel"],
        "aggregations": [{"op": "percentage", "column": "status", "value": "Done", "alias": "done_pct"}],
    })
    actual = {(row["region"], row["channel"]): row["done_pct"] for row in result["rows"]}
    for key, group in frame.groupby(["region", "channel"], dropna=False, sort=False, observed=True):
        normalized_key = tuple(None if pd.isna(value) else value for value in key)
        expected = group["status"].eq("Done").fillna(False).sum() / len(group) * 100
        assert actual[normalized_key] == pytest.approx(expected)


def test_tuple_valued_single_group_key_is_not_split_into_multiple_keys():
    frame = pd.DataFrame({"group": pd.Series([("A", 1), ("A", 1), ("B", 2)], dtype=object),
                          "value": [2, 3, 7]})
    result = execute_query(frame, {"group_by": ["group"],
                                   "aggregations": [{"op": "sum", "column": "value", "alias": "total"}]})
    assert result["rows"] == [{"group": ("A", 1), "total": 5}, {"group": ("B", 2), "total": 7}]


def test_high_cardinality_formatted_query_response_is_bounded():
    frame = pd.DataFrame({"key": [f"group-{index}" for index in range(150)], "amount": range(150)})
    result = execute_query(frame, {"group_by": ["key"],
                                   "aggregations": [{"op": "sum", "column": "amount", "alias": "total"}]})
    text = format_query_result(result)
    assert text.count("\n-") == 100
    assert "first 100 of 150 result rows" in text
    displayed_rows = [line for line in text.splitlines() if line.startswith("- ")]
    assert not any("group-149" in line for line in displayed_rows)


@pytest.mark.parametrize(("adjusted_group", "adjusted_value", "expected_extreme"), [
    (149, 1000, "group-149 has the highest total (1,000)"),
    (148, -1, "group-148 the lowest (-1)"),
])
def test_extrema_use_all_groups_beyond_display_preview(adjusted_group, adjusted_value, expected_extreme):
    values = list(range(150))
    values[adjusted_group] = adjusted_value
    frame = pd.DataFrame({"key": [f"group-{index}" for index in range(150)], "amount": values})
    result = execute_query(frame, {"group_by": ["key"],
                                   "aggregations": [{"op": "sum", "column": "amount", "alias": "total"}]})

    text = format_query_result(result)

    assert sum(line.startswith("- ") for line in text.splitlines()) == 100
    assert "Showing the first 100 of 150 result rows" in text
    assert "Across 150 groups with numeric values" in text
    assert expected_extreme in text


def test_ties_are_stable(transactions):
    df = transactions.assign(Revenue=10)
    result = query(df, group_by=["Status"], sort={"column": "total", "direction": "desc"})
    assert [r["Status"] for r in result["rows"]] == ["Completed", "Pending"]


def test_date_group_and_range(transactions):
    result = query(transactions, filters=[{"column": "Date", "op": "between",
                                          "value": ["2025-01-01", "2025-02-28"]}],
                   date_group={"column": "Date", "frequency": "month"})
    assert result["rows"] == [{"Date": "2025-01", "total": 30}, {"Date": "2025-02", "total": 70}]
    with pytest.raises(ValueError, match="invalid dates"):
        query(transactions.assign(Date=["bad"] * 6), date_group={"column": "Date", "frequency": "day"})


@pytest.mark.parametrize("spec", [
    {"filters": [{"column": "Missing", "op": "eq", "value": 1}]},
    {"group_by": ["Missing"]},
    {"sort": {"column": "Missing"}},
    {"filters": [{"column": "Revenue", "op": "unknown", "value": 1}]},
])
def test_invalid_requests(transactions, spec):
    with pytest.raises(ValueError):
        query(transactions, **spec)


def test_invalid_numeric_and_empty(transactions):
    with pytest.raises(ValueError, match="invalid numeric"):
        query(transactions.assign(Revenue=["bad"] * 6))
    result = query(transactions, filters=[{"column": "Revenue", "op": "gt", "value": 1000}])
    assert "No records matched" in format_query_result(result)


def test_percentage(transactions):
    result = execute_query(transactions, {"aggregations": [
        {"op": "percentage", "column": "Status", "value": "Completed"}]})
    assert result["rows"][0]["percentage(Status)"] == pytest.approx(100 * 4 / 6)
    assert "%" in format_query_result(result)


def test_filtered_records(transactions):
    result = execute_query(transactions, {
        "select": ["Revenue", "Status"],
        "filters": [{"column": "Revenue", "op": "gte", "value": 40}],
        "sort": {"column": "Revenue", "direction": "desc"}, "limit": 2,
    })
    assert [r["Revenue"] for r in result["rows"]] == [60, 50]
