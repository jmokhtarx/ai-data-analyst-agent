from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

from backend import agent
from tools import chart_tools


@pytest.fixture
def chart_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(chart_tools, "CHARTS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def mixed_data():
    return pd.DataFrame({
        "Order Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"]),
        "Region": ["East", "West", "East", "North"],
        "Revenue": [10.25, 12.5, 7.75, 20.0],
        "Quantity": [2, 3, 1, 5],
    })


@pytest.mark.parametrize(("question", "x", "y", "expected"), [
    ("show a distribution", "Revenue", None, "histogram"),
    ("show the trend over time", "Order Date", "Revenue", "line"),
    ("show the relationship between revenue and quantity", "Revenue", "Quantity", "scatter"),
    ("show revenue share by region", "Region", "Revenue", "pie"),
    ("show a correlation matrix", None, None, "heatmap"),
    ("show distribution by region", "Region", None, "bar"),
])
def test_automatic_selection_uses_question_and_column_types(mixed_data, question, x, y, expected):
    assert chart_tools.select_chart_type(mixed_data, question, x, y) == expected


def test_explicit_type_is_preserved_except_numeric_bar_guardrail(mixed_data):
    assert chart_tools.select_chart_type(mixed_data, "make a chart", "Region", "Revenue", "pie") == "pie"
    assert chart_tools.select_chart_type(mixed_data, "make a chart", "Revenue", "Quantity", "bar") == "scatter"
    assert chart_tools.select_chart_type(mixed_data, "show distribution", "Revenue", requested_type=[]) == "histogram"


def test_agent_infers_omitted_chart_type_and_categorical_counts(monkeypatch, mixed_data, chart_dir):
    captured = {}
    original = chart_tools.create_chart

    def capture(df, **kwargs):
        captured.update(kwargs)
        return original(df, **kwargs)

    monkeypatch.setattr(agent, "create_chart", capture)
    arguments = {"x_column": "Region"}
    agent._apply_chart_guardrail(mixed_data, arguments, "show distribution by region")
    result = agent.create_chart(mixed_data, **arguments)
    assert arguments["chart_type"] == "bar"
    assert result["y_column"] is None
    assert Path(result["path"]).is_file()


def test_chart_titles_labels_number_format_and_pie_legend(monkeypatch, mixed_data, chart_dir):
    figures = []
    original_save = Figure.savefig

    def capture_save(self, *args, **kwargs):
        figures.append(self)
        return original_save(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_save)
    chart_tools.create_chart(mixed_data, "bar", "Region", "Revenue")
    ax = figures[-1].axes[0]
    assert ax.get_title() == "Revenue by Region"
    assert ax.get_xlabel() == "Region"
    assert ax.get_ylabel() == "Revenue"
    assert ax.yaxis.get_major_formatter()(1250.25, 0) == "1,250.25"

    chart_tools.create_chart(mixed_data, "pie", "Region", "Revenue")
    pie_ax = figures[-1].axes[0]
    assert pie_ax.get_legend() is not None
    assert pie_ax.get_legend().get_title().get_text() == "Region"
    assert pie_ax.get_title() == "Revenue share by Region"


def test_categorical_count_chart_does_not_select_unrelated_measure(mixed_data, chart_dir):
    result = chart_tools.create_chart(mixed_data, "bar", "Region")
    assert result["y_column"] is None
    assert Path(result["path"]).is_file()


def test_high_cardinality_text_column_can_be_plotted_as_counts(chart_dir):
    frame = pd.DataFrame({"Reference": [f"ref-{i}" for i in range(30)]})
    assert chart_tools.select_chart_type(frame, "show distribution", "Reference") == "bar"
    result = chart_tools.create_chart(frame, "bar", "Reference")
    assert result["y_column"] is None
    assert Path(result["path"]).is_file()


@pytest.mark.parametrize("other_position", [2, 14])
def test_high_cardinality_other_category_is_combined_without_duplicate_label(other_position):
    labels = [f"category-{index}" for index in range(15)]
    labels[other_position] = "Other"
    counts = pd.Series(range(100, 85, -1), index=labels)

    limited = chart_tools._limit_categories(counts, 12)

    assert len(limited) == (12 if other_position < 12 else 13)
    assert limited.index.is_unique
    expected_other = counts.iloc[12:].sum()
    if other_position < 12:
        expected_other += counts.loc["Other"]
    assert limited["Other"] == expected_other
    assert limited.sum() == counts.sum()
