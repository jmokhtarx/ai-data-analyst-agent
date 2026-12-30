from pathlib import Path

import pandas as pd
import pytest
from matplotlib.axes import Axes

from tools import chart_tools


@pytest.fixture
def chart_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(chart_tools, "CHARTS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def data():
    return pd.DataFrame({"Sales Amount": [10, 20, 30], "Sales Quantity": [1, 2, 3], "Region": ["A", "B", "A"]})


def test_column_matching(data):
    assert chart_tools.find_column(data, "Sales Amount") == "Sales Amount"
    assert chart_tools.find_column(data, "sales amount") == "Sales Amount"
    assert chart_tools.find_column(data, "Region") == "Region"
    assert chart_tools.find_column(data, "Quantity") == "Sales Quantity"
    with pytest.raises(ValueError, match="Ambiguous.*Sales Amount.*Sales Quantity"):
        chart_tools.find_column(data, "Sales")


def test_missing_explicit_column(data, chart_dir):
    with pytest.raises(ValueError, match="Missing.*not found.*Sales Amount"):
        chart_tools.create_chart(data, "bar", "Region", "Missing")
    assert not list(chart_dir.glob("*.png"))


def test_automatic_selection(data, chart_dir):
    result = chart_tools.create_chart(data, "bar")
    assert result["x_column"] == "Region"
    assert result["y_column"] == "Sales Amount"
    assert Path(result["path"]).is_file()


def test_mixed_numeric_values(chart_dir):
    df = pd.DataFrame({"value": ["$1,200", "bad", None, "42"]})
    with pytest.warns(UserWarning, match="Ignoring 2 missing or nonnumeric"):
        result = chart_tools.create_chart(df, "histogram", "value")
    assert Path(result["path"]).is_file()


@pytest.mark.parametrize("values, message", [([None, None], "no usable numeric"), (["bad", "text"], "no usable numeric"), ([1, float("inf")], "infinite"), ([1, float("-inf")], "infinite")])
def test_invalid_numeric_values(values, message, chart_dir):
    with pytest.raises(ValueError, match=message):
        chart_tools.create_chart(pd.DataFrame({"value": values}), "histogram", "value")
    assert not list(chart_dir.glob("*.png"))


def test_empty_dataframe(chart_dir):
    with pytest.raises(ValueError, match="empty dataset"):
        chart_tools.create_chart(pd.DataFrame(), "bar")


def test_heatmap_generates_from_two_numeric_columns(chart_dir):
    frame = pd.DataFrame({"first metric": [1, 2, 3, 4, 1], "second metric": [4, 3, 2, 1, 4]})
    result = chart_tools.create_chart(frame, "heatmap")
    assert result["chart_type"] == "heatmap"
    assert Path(result["path"]).is_file()


def test_very_long_column_names_do_not_break_chart_export(chart_dir):
    column = "Long metric " + ("x" * 300)
    result = chart_tools.create_chart(pd.DataFrame({column: [1, 2, 3]}), "histogram", column)
    assert Path(result["path"]).is_file()
    assert len(Path(result["path"]).name) < 150


def test_filename_argument_cannot_escape_chart_directory(chart_dir):
    result = chart_tools.create_chart(
        pd.DataFrame({"x": [1, 2, 3]}), "histogram", "x", filename="../" + "z" * 300
    )
    assert Path(result["path"]).parent == chart_dir
    assert len(Path(result["path"]).name) < 150


@pytest.mark.parametrize("chart_type", ["bar", "heatmap"])
def test_failed_chart_write_closes_figure_and_removes_partial_file(chart_type, chart_dir, monkeypatch):
    from matplotlib import pyplot as plt

    frame = (pd.DataFrame({"Group": ["A", "B", "A"], "Value": [1, 2, 3]})
             if chart_type == "bar" else
             pd.DataFrame({"First": [1, 2, 3, 4, 1], "Second": [4, 3, 2, 1, 4]}))
    open_figures = set(plt.get_fignums())

    def fail_after_partial_write(_figure, path, **_kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("simulated chart write failure")

    monkeypatch.setattr(chart_tools.plt.Figure, "savefig", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated chart write failure"):
        chart_tools.create_chart(frame, chart_type, "Group" if chart_type == "bar" else None,
                                 "Value" if chart_type == "bar" else None)

    assert set(plt.get_fignums()) == open_figures
    assert not list(chart_dir.glob("*.png"))


def test_histogram_uses_explicit_x(data, chart_dir, monkeypatch):
    captured = []
    original = Axes.hist

    def capture(self, values, *args, **kwargs):
        captured.extend(values.tolist())
        return original(self, values, *args, **kwargs)

    monkeypatch.setattr(Axes, "hist", capture)
    result = chart_tools.create_chart(data, "histogram", "Sales Quantity", "Sales Amount")
    assert result["x_column"] == "Sales Quantity"
    assert captured == [1, 2, 3]
    assert Path(result["path"]).is_file()


def test_histogram_invalid_columns(data, chart_dir):
    with pytest.raises(ValueError, match="Missing.*not found"):
        chart_tools.create_chart(data, "histogram", "Missing")
    with pytest.raises(ValueError, match="no usable numeric"):
        chart_tools.create_chart(data, "histogram", "Region")


@pytest.mark.parametrize("kind", ["bar", "line", "scatter", "pie"])
def test_chart_numeric_validation(kind, chart_dir):
    df = pd.DataFrame({"x": [1, 2], "y": [1, float("inf")]})
    with pytest.raises(ValueError, match="infinite"):
        chart_tools.create_chart(df, kind, "x", "y")


@pytest.mark.parametrize("kind", ["bar", "line", "scatter", "pie"])
def test_existing_chart_workflows(kind, data, chart_dir):
    x = "Sales Quantity" if kind == "scatter" else "Region"
    result = chart_tools.create_chart(data, kind, x, "Sales Amount")
    assert Path(result["path"]).is_file()
