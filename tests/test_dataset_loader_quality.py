import csv
from pathlib import Path

import pandas as pd
import pytest

from backend import agent, session
from tools.analysis_tools import analyze_dataset
from tools.analyst_insights import product_price_analysis, product_revenue_analysis
from tools.dataset_loader import (
    DatasetLoadError,
    load_dataset,
    load_dataset_with_quality,
    profile_dataset,
)
from tools.query_engine import execute_query


def _write_csv(path, headers, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(records)


@pytest.fixture
def noisy_sales_csv(tmp_path):
    headers = ["Quantity Ordered", "Price Each", "Order Date", "Product", "产品", "Note"]
    records = [
        [1, 2.5, f"2025-01-{(index % 28) + 1:02}", "Model α", "型号 α",
         "17" if index == 0 else "ordinary"]
        for index in range(20)
    ]
    records[2][0] = "not-a-number"
    records[3][0] = ""
    records[4][1] = ""
    records[5][2] = "not-a-date"
    records.insert(1, ["", "", "", "", "", ""])
    records.insert(3, headers.copy())
    path = tmp_path / "noisy-sales.csv"
    _write_csv(path, headers, records)
    return path


def test_csv_quality_separates_structural_rows_and_cell_issues(noisy_sales_csv):
    loaded = load_dataset_with_quality(noisy_sales_csv)
    quality = loaded.quality
    profile = profile_dataset(loaded.data, quality)
    by_column = {item.column: item for item in quality.columns}

    assert quality.original_row_count == 22
    assert quality.valid_data_rows == 20
    assert quality.completely_empty_rows == 1
    assert quality.repeated_header_rows == 1
    assert len(quality.excluded_rows) == 2
    assert {row.reason for row in quality.excluded_rows} == {"completely_empty", "repeated_header"}
    assert by_column["Quantity Ordered"].missing_values == 1
    assert by_column["Quantity Ordered"].invalid_numeric_values == 1
    assert by_column["Price Each"].missing_values == 1
    assert by_column["Price Each"].invalid_numeric_values == 0
    assert by_column["Order Date"].invalid_date_values == 1
    assert profile["rows"] == 20
    assert profile["columns_profile"][0]["missing_values"] == 1
    assert profile["columns_profile"][0]["missing_percentage"] == 5.0
    assert profile["columns_profile"][0]["invalid_numeric_values"] == 1

    # The parsed source is preserved; only the analysis frame is normalized.
    assert loaded.source_data.shape[0] == 22
    assert (loaded.source_data["Quantity Ordered"] == "not-a-number").sum() == 1
    assert loaded.data["Quantity Ordered"].isna().sum() == 2
    assert pd.api.types.is_numeric_dtype(loaded.data["Quantity Ordered"])
    assert pd.api.types.is_datetime64_any_dtype(loaded.data["Order Date"])
    assert "产品" in loaded.data.columns


def test_legacy_loader_returns_canonical_dataframe(noisy_sales_csv):
    data = load_dataset(noisy_sales_csv)
    assert isinstance(data, pd.DataFrame)
    assert len(data) == 20
    assert pd.api.types.is_numeric_dtype(data["Price Each"])


def test_agent_stores_quality_evidence_with_canonical_data(noisy_sales_csv, monkeypatch, tmp_path):
    real_named_temporary_file = agent.tempfile.NamedTemporaryFile

    def temporary_file_in_test_directory(*args, **kwargs):
        kwargs["dir"] = tmp_path
        return real_named_temporary_file(*args, **kwargs)

    monkeypatch.setattr(agent.tempfile, "NamedTemporaryFile", temporary_file_in_test_directory)
    chat = session.new_chat()
    agent.load_dataset_into_chat(chat, noisy_sales_csv.name, noisy_sales_csv.read_bytes())

    assert chat["df"].shape[0] == 20
    assert chat["source_df"].shape[0] == 22
    assert chat["quality"].original_row_count == 22
    assert chat["quality"].repeated_header_rows == 1
    assert chat["profile_result"].row_count == 20
    assert chat["profile_result"].source_row_count == 22
    assert chat["quality_assessment"].source_row_count == 22
    assert chat["profile"]["ingestion_quality"]["completely_empty_rows"] == 1
    assert "1 exact repeated headers" in chat["messages"][0]["content"]


def test_query_and_specialized_analysis_share_canonical_numeric_values(noisy_sales_csv):
    loaded = load_dataset_with_quality(noisy_sales_csv)
    data = loaded.data
    profile = profile_dataset(data, loaded.quality)

    quantity_result = execute_query(data, {
        "aggregations": [{"op": "sum", "column": "Quantity Ordered", "alias": "quantity_total"}],
    })
    revenue_result = product_revenue_analysis(data, profile, "Rank products by estimated revenue")
    expected_quantity = pd.to_numeric(loaded.source_data["Quantity Ordered"], errors="coerce").sum()
    source_quantity = pd.to_numeric(loaded.source_data["Quantity Ordered"], errors="coerce")
    source_price = pd.to_numeric(loaded.source_data["Price Each"], errors="coerce")
    expected_revenue = (source_quantity * source_price).sum()

    assert quantity_result["rows"][0]["quantity_total"] == expected_quantity == 18
    assert revenue_result["product_revenue"]["all_valid_total"] == expected_revenue == 42.5
    assert analyze_dataset(data, {c["name"]: c["detected_type"] for c in profile["columns_profile"]})[
        "Quantity Ordered"]["stats"]["sum"] == 18


def test_price_analysis_reports_structural_rows_separately(noisy_sales_csv):
    loaded = load_dataset_with_quality(noisy_sales_csv)
    profile = profile_dataset(loaded.data, loaded.quality)
    analysis = product_price_analysis(loaded.data, profile)["price_analysis"]

    assert analysis["n"] == 19
    assert analysis["missing"] == 1
    assert analysis["invalid"] == 0
    assert analysis["repeated_headers"] == 1
    assert analysis["empty_rows"] == 1


def test_april_csv_structural_rows_and_analytics_use_one_population():
    path = Path(__file__).resolve().parents[1] / "data" / "Sales_April_2019.csv"
    loaded = load_dataset_with_quality(path)
    profile = profile_dataset(loaded.data, loaded.quality)
    price_analysis = product_price_analysis(loaded.data, profile)["price_analysis"]
    revenue_analysis = product_revenue_analysis(loaded.data, profile, "Rank products by estimated revenue")
    quantity_result = execute_query(loaded.data, {
        "aggregations": [{"op": "sum", "column": "Quantity Ordered", "alias": "quantity"}],
    })
    april_result = execute_query(loaded.data, {
        "filters": [{"column": "Order Date", "op": "between",
                     "value": ["2019-04-01", "2019-04-30"]}],
        "aggregations": [{"op": "sum", "column": "Quantity Ordered", "alias": "quantity"}],
    })

    source = loaded.source_data
    quantity = pd.to_numeric(source["Quantity Ordered"], errors="coerce")
    price = pd.to_numeric(source["Price Each"], errors="coerce")
    expected_revenue = float((quantity * price).sum())
    expected_quantity = int(quantity.sum())
    dates = pd.to_datetime(source["Order Date"], errors="coerce", format="mixed", utc=True)
    valid_april = dates.between("2019-04-01", "2019-04-30 23:59:59.999999999")
    expected_april_quantity = int(quantity[valid_april].sum())

    assert loaded.quality.original_row_count == 18_383
    assert loaded.quality.valid_data_rows == 18_289
    assert loaded.quality.completely_empty_rows == 59
    assert loaded.quality.repeated_header_rows == 35
    assert quantity_result["rows"][0]["quantity"] == expected_quantity == 20_568
    assert april_result["rows"][0]["quantity"] == expected_april_quantity == 20_539
    assert revenue_analysis["product_revenue"]["all_valid_total"] == pytest.approx(expected_revenue)
    assert expected_revenue == pytest.approx(3_396_059.11)
    assert price_analysis["n"] == 18_289
    assert price_analysis["invalid"] == 0
    assert price_analysis["missing"] == 0
    assert price_analysis["repeated_headers"] == 35
    assert price_analysis["empty_rows"] == 59


def test_xlsx_excludes_exact_repeated_header_and_empty_records(tmp_path):
    path = tmp_path / "structural.xlsx"
    pd.DataFrame({
        "Amount": [10, None, "Amount", 30],
        "When": [pd.Timestamp("2025-01-01"), None, "When", pd.Timestamp("2025-01-03")],
        "列名": ["α", None, "列名", "γ"],
    }).to_excel(path, index=False)

    loaded = load_dataset_with_quality(path)

    assert loaded.quality.original_row_count == 4
    assert loaded.quality.valid_data_rows == 2
    assert loaded.quality.completely_empty_rows == 1
    assert loaded.quality.repeated_header_rows == 1
    assert loaded.data["Amount"].tolist() == [10, 30]
    assert loaded.data["列名"].tolist() == ["α", "γ"]


def test_normal_xlsx_is_canonical_and_profiles_missing_values(tmp_path):
    path = tmp_path / "normal.xlsx"
    pd.DataFrame({"Amount": [10, None, 30], "When": pd.to_datetime([
        "2025-01-01", None, "2025-01-03"]), "列名": ["α", "β", "γ"]}).to_excel(path, index=False)

    loaded = load_dataset_with_quality(path)
    profile = profile_dataset(loaded.data, loaded.quality)
    by_column = {item.column: item for item in loaded.quality.columns}

    assert loaded.data.shape == (3, 3)
    assert by_column["Amount"].missing_values == 1
    assert by_column["Amount"].invalid_numeric_values == 0
    assert by_column["When"].missing_values == 1
    assert by_column["When"].invalid_date_values == 0
    assert "列名" in loaded.data
    assert profile["columns_profile"][0]["missing_values"] == 1


def test_mixed_text_is_not_coerced_to_numeric(tmp_path):
    path = tmp_path / "mixed.csv"
    _write_csv(path, ["Mixed", "Value"], [["17", 1], ["ordinary", 2], ["23", 3]])

    loaded = load_dataset_with_quality(path)
    profile = profile_dataset(loaded.data, loaded.quality)

    assert profile["columns_profile"][0]["detected_type"] == "categorical"
    assert loaded.data["Mixed"].tolist() == ["17", "ordinary", "23"]
    assert loaded.quality.columns[0].invalid_numeric_values == 0


@pytest.mark.parametrize("content", [
    "A,B\n1,2,3\n",
    'A,B\n1,"unterminated\n',
])
def test_malformed_csv_has_structured_error(tmp_path, content):
    path = tmp_path / "malformed.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetLoadError) as caught:
        load_dataset_with_quality(path)

    assert caught.value.code == "malformed_file"
    assert caught.value.structural_problems
    assert "Malformed CSV structure" in str(caught.value)


def test_malformed_xlsx_has_structured_error(tmp_path):
    path = tmp_path / "malformed.xlsx"
    path.write_bytes(b"not an xlsx workbook")

    with pytest.raises(DatasetLoadError) as caught:
        load_dataset_with_quality(path)

    assert caught.value.code == "malformed_file"
    assert caught.value.structural_problems


def test_empty_dataset_reports_structural_counts(tmp_path):
    path = tmp_path / "empty.csv"
    _write_csv(path, ["A", "B"], [["", ""], ["A", "B"]])

    with pytest.raises(DatasetLoadError) as caught:
        load_dataset_with_quality(path)

    assert caught.value.code == "empty_dataset"
    assert caught.value.quality.original_row_count == 2
    assert caught.value.quality.completely_empty_rows == 1
    assert caught.value.quality.repeated_header_rows == 1


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_duplicate_source_column_names_are_rejected_explicitly(tmp_path, suffix):
    path = tmp_path / f"duplicate{suffix}"
    if suffix == ".csv":
        path.write_text("Value,Value\n1,2\n", encoding="utf-8")
    else:
        pd.DataFrame([["Value", "Value"], [1, 2]]).to_excel(path, header=False, index=False)

    with pytest.raises(DatasetLoadError) as caught:
        load_dataset_with_quality(path)

    assert caught.value.code == "duplicate_columns"
    assert "Rename the source columns" in str(caught.value)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_empty_files_are_rejected_with_empty_dataset_code(tmp_path, suffix):
    path = tmp_path / f"empty{suffix}"
    if suffix == ".csv":
        path.write_bytes(b"")
    else:
        pd.DataFrame({"Value": pd.Series(dtype="float64")}).to_excel(path, index=False)

    with pytest.raises(DatasetLoadError) as caught:
        load_dataset_with_quality(path)

    assert caught.value.code == "empty_dataset"


def test_duplicate_rows_are_preserved_and_reported(tmp_path):
    path = tmp_path / "duplicate-rows.csv"
    path.write_text("Group,Value\nA,1\nA,1\nB,2\n", encoding="utf-8")
    loaded = load_dataset_with_quality(path)
    profile = profile_dataset(loaded.data, loaded.quality)
    assert len(loaded.data) == 3
    assert profile["duplicate_rows"] == 1
