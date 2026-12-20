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
