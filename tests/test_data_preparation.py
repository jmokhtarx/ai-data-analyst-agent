import pandas as pd
import pytest

from backend import agent, session
from backend.preparation import (
    apply_preparation_to_chat,
    restore_canonical_dataset,
    undo_preparation,
)
from tools.analysis_tools import analyze_dataset
from tools.data_preparation import PreparationError, apply_preparation
from tools.data_profiling import profile_dataframe
from tools.data_quality import assess_data_quality
from tools.dataset_loader import profile_dataset
from tools.query_engine import execute_query


@pytest.fixture
def source_frame():
    return pd.DataFrame({
        "amount": [10.0, None, 30.0, 30.0],
        "group": [" A ", "B", "B", "B"],
        "date": ["2025-01-01", "2025-01-02", "bad-date", "2025-01-04"],
    })


def test_drop_missing_operations_are_explicit_and_audited(source_frame):
    rows = apply_preparation(source_frame, "drop_missing_rows", columns=["amount"])
    columns = apply_preparation(pd.DataFrame({
        "keep": [1, 2, 3, 4], "sparse": [None, None, 3, 4],
    }), "drop_missing_columns", threshold=.5)

    assert rows.dataframe["amount"].notna().all()
    assert rows.record.affected_rows == 1
    assert rows.record.before_rows == 4 and rows.record.after_rows == 3
    assert columns.dataframe.columns.tolist() == ["keep"]
    assert columns.record.affected_cells == 4
    assert source_frame["date"].iloc[2] == "bad-date"


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("mean", 70 / 3),
        ("median", 30.0),
        ("mode", 30.0),
        ("value", -5.0),
        ("ffill", 10.0),
        ("bfill", 30.0),
    ],
)
def test_missing_imputation_methods_are_deterministic(source_frame, method, expected):
    parameters = {"columns": ["amount"], "method": method}
    if method == "value":
        parameters["value"] = -5
    result = apply_preparation(source_frame, "impute", **parameters)

    assert result.dataframe["amount"].iloc[1] == pytest.approx(expected)
    assert result.record.affected_cells == 1
    assert pd.isna(source_frame["amount"].iloc[1])


def test_duplicate_and_conversion_operations_validate_before_return(source_frame):
    duplicates = apply_preparation(source_frame, "drop_duplicates", columns=["group"])
    numeric = apply_preparation(pd.DataFrame({"x": ["1", "2", "3"]}),
                                "convert_type", column="x", target="numeric")
    dates = apply_preparation(pd.DataFrame({"x": ["2025-01-01", "2025-01-02"]}),
                              "convert_type", column="x", target="date")
    category = apply_preparation(source_frame, "convert_type", column="group", target="category")
    string = apply_preparation(pd.DataFrame({"x": [1, 2]}), "convert_type", column="x", target="string")

    assert duplicates.record.affected_rows == 2
    assert pd.api.types.is_numeric_dtype(numeric.dataframe["x"])
    assert pd.api.types.is_datetime64_any_dtype(dates.dataframe["x"])
    assert isinstance(category.dataframe["group"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_string_dtype(string.dataframe["x"])
    with pytest.raises(PreparationError, match="cannot be converted"):
        apply_preparation(pd.DataFrame({"x": ["1", "bad"]}), "convert_type", column="x", target="numeric")
    with pytest.raises(PreparationError, match="cannot be parsed"):
        apply_preparation(pd.DataFrame({"x": ["not a date"]}), "convert_type", column="x", target="date")


def test_outlier_detection_is_non_mutating_and_treatment_requires_confirmation():
    df = pd.DataFrame({"measure": [1, 1, 1, 1, 100]})
    detected = apply_preparation(df, "detect_outliers", columns="measure", method="iqr")

    assert detected.record.affected_cells == 1
    assert detected.dataframe.equals(df)
    with pytest.raises(PreparationError, match="confirmed=True"):
        apply_preparation(df, "treat_outliers", columns="measure", treatment="cap")
    capped = apply_preparation(df, "treat_outliers", columns="measure", treatment="cap", confirmed=True)
    filtered = apply_preparation(df, "treat_outliers", columns="measure", treatment="filter", confirmed=True)
    assert capped.dataframe["measure"].max() == 1
    assert len(filtered.dataframe) == 4
    assert df["measure"].max() == 100


def test_string_normalization_column_selection_rename_derive_filter_and_sort(source_frame):
    normalized = apply_preparation(source_frame, "normalize_strings", columns="group", mode="strip_casefold")
    selected = apply_preparation(source_frame, "select_columns", columns=["amount", "group"])
    renamed = apply_preparation(source_frame, "rename_columns", mapping={"amount": "revenue"})
    derived = apply_preparation(pd.DataFrame({"quantity": [2, 3], "price": [4.0, 5.0]}),
                                "derive_column", name="line_total", left="quantity",
                                operator="multiply", right="price")
    filtered = apply_preparation(source_frame, "filter_rows", filters=[
        {"column": "amount", "op": "gte", "value": 30},
    ])
    sorted_result = apply_preparation(source_frame, "sort_rows", column="amount", ascending=False)

    assert normalized.dataframe["group"].iloc[0] == "a"
    assert source_frame["group"].iloc[0] == " A "
    assert selected.dataframe.columns.tolist() == ["amount", "group"]
    assert "revenue" in renamed.dataframe
    assert derived.dataframe["line_total"].tolist() == [8.0, 15.0]
    assert filtered.record.affected_rows == 2
    assert sorted_result.dataframe["amount"].dropna().tolist() == [30.0, 30.0, 10.0]


def test_invalid_requests_and_unsafe_derived_operations_are_rejected(source_frame):
    with pytest.raises(PreparationError):
        apply_preparation(source_frame, "drop_missing_rows", columns=["missing"])
    with pytest.raises(PreparationError, match="every column"):
        apply_preparation(source_frame, "drop_missing_columns", threshold=0)
    with pytest.raises(PreparationError, match="Division by zero"):
        apply_preparation(pd.DataFrame({"a": [1, 2]}), "derive_column", name="bad",
                          left="a", operator="divide", right=0)
    with pytest.raises(PreparationError, match="Unsupported preparation"):
        apply_preparation(source_frame, "python", expression="__import__('os').remove('x')")


def test_session_preparation_is_reversible_integrated_and_source_safe(source_frame, monkeypatch):
    chat = session.new_chat()
    source_snapshot = source_frame.copy(deep=True)
    chat.update(
        df=source_frame,
        canonical_df=source_frame,
        source_df=source_snapshot,
        profile=profile_dataset(source_frame),
        profile_result=profile_dataframe(source_frame),
        analysis=analyze_dataset(source_frame),
        quality_assessment=assess_data_quality(source_frame),
        dataset_name="test.csv",
    )
    record = apply_preparation_to_chat(chat, "drop_missing_rows", columns="amount")
    result = execute_query(chat["df"], {
        "aggregations": [{"op": "sum", "column": "amount", "alias": "total"}],
    })

    assert record.operation == "drop_missing_rows"
    assert result["rows"][0]["total"] == 70
    assert chat["preparation_history"][0]["after_rows"] == 3
    assert chat["df"] is not source_snapshot
    pd.testing.assert_frame_equal(chat["source_df"], source_snapshot)

    undo_preparation(chat)
    assert len(chat["df"]) == 4
    apply_preparation_to_chat(chat, "select_columns", columns=["amount", "group"])
    restore_canonical_dataset(chat)
    assert chat["df"] is chat["canonical_df"]
    assert chat["df"].columns.tolist() == ["amount", "group", "date"]
    assert [entry["operation"] for entry in chat["preparation_history"]] == [
        "drop_missing_rows", "undo", "select_columns", "restore_canonical",
    ]


def test_preparation_failure_rolls_back_chat_state(source_frame, monkeypatch):
    chat = session.new_chat()
    chat.update(df=source_frame, canonical_df=source_frame, profile=profile_dataset(source_frame),
                analysis=analyze_dataset(source_frame), dataset_name="test.csv")

    def fail_analysis(*_args, **_kwargs):
        raise RuntimeError("profile refresh failure")

    monkeypatch.setattr("backend.preparation.analyze_dataset", fail_analysis)
    with pytest.raises(RuntimeError, match="profile refresh failure"):
        apply_preparation_to_chat(chat, "select_columns", columns=["amount"])

    assert chat["df"] is source_frame
    assert chat["preparation_history"] == []
    assert chat["preparation_undo_states"] == []


def test_prepared_dataset_is_used_by_existing_agent_query_path(source_frame, monkeypatch):
    chat = session.new_chat()
    chat.update(df=source_frame, canonical_df=source_frame,
                profile=profile_dataset(source_frame), analysis=analyze_dataset(source_frame),
                dataset_name="test.csv")
    apply_preparation_to_chat(chat, "drop_missing_rows", columns="amount")

    monkeypatch.setattr(agent, "plan_next_action", lambda *_args: {
        "tool": "query_dataset",
        "arguments": {"aggregations": [{"op": "sum", "column": "amount", "alias": "total"}]},
    })
    response = agent.answer_question(chat, "What is the total amount?")

    assert "total: 70" in response["content"]


def test_history_and_undo_snapshot_retention_are_bounded():
    from backend.preparation import (
        MAX_PREPARATION_HISTORY,
        MAX_UNDO_STATES,
        _append_history,
    )
    from tools.data_preparation import PreparationRecord

    assert MAX_UNDO_STATES == 3
    assert MAX_PREPARATION_HISTORY == 100
    chat = {"preparation_history": []}
    record = PreparationRecord("test", (), 1, 1, 1, 1, 0, 0, "test")
    for _ in range(MAX_PREPARATION_HISTORY + 5):
        _append_history(chat, record)
    assert len(chat["preparation_history"]) == MAX_PREPARATION_HISTORY
    assert chat["preparation_history_truncated"] is True


def test_session_retains_only_a_bounded_number_of_undo_frames():
    from backend.preparation import MAX_UNDO_STATES

    frame = pd.DataFrame({"value": [3, 1, 2]})
    chat = session.new_chat()
    chat.update(df=frame, canonical_df=frame, profile=profile_dataset(frame),
                analysis=analyze_dataset(frame), dataset_name="small.csv")
    for index in range(MAX_UNDO_STATES + 2):
        apply_preparation_to_chat(chat, "sort_rows", column="value", ascending=bool(index % 2))

    assert len(chat["preparation_undo_states"]) == MAX_UNDO_STATES
