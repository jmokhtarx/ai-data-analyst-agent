"""Session integration for explicit, reversible dataset preparation."""

from __future__ import annotations

from dataclasses import asdict

from tools.analysis_tools import analyze_dataset
from tools.data_preparation import (
    PreparationError,
    PreparationRecord,
    apply_preparation,
)
from tools.data_profiling import profile_dataframe
from tools.data_quality import assess_data_quality

MAX_UNDO_STATES = 3
MAX_PREPARATION_HISTORY = 100


def _append_history(chat: dict, record: PreparationRecord) -> None:
    history = chat.setdefault("preparation_history", [])
    history.append(record.to_dict())
    if len(history) > MAX_PREPARATION_HISTORY:
        del history[:len(history) - MAX_PREPARATION_HISTORY]
        chat["preparation_history_truncated"] = True


def _derived_state(dataframe, ingestion):
    profile_result = profile_dataframe(dataframe, ingestion=ingestion)
    profile = profile_result.to_legacy_dict()
    if ingestion is not None:
        profile["ingestion_quality"] = ingestion.summary()
        by_column = {item.column: item for item in ingestion.columns}
        for item in profile["columns_profile"]:
            evidence = by_column.get(item["name"])
            if evidence is not None:
                item["invalid_numeric_values"] = evidence.invalid_numeric_values
                item["invalid_date_values"] = evidence.invalid_date_values
    column_types = {item["name"]: item["detected_type"]
                    for item in profile["columns_profile"]}
    return {
        "profile_result": profile_result,
        "profile": profile,
        "analysis": analyze_dataset(dataframe, column_types),
        "quality_assessment": assess_data_quality(dataframe, profile_result, ingestion),
    }


def _commit_data_and_profile(chat: dict, dataframe, derived: dict) -> None:
    chat["df"] = dataframe
    chat.update(derived)
    chat["last_query"] = None
    chat["last_insight"] = None
    chat["last_result_table"] = None
    chat["last_analysis_context"] = None


def apply_preparation_to_chat(chat: dict, operation: str, **parameters):
    """Apply a preparation operation, preserve the previous frame for undo, and refresh analysis."""
    if chat.get("df") is None:
        raise PreparationError("Load a dataset before preparing it.", code="dataset_required")
    result = apply_preparation(chat["df"], operation, **parameters)
    derived = _derived_state(result.dataframe, chat.get("quality"))
    if chat.get("canonical_df") is None:
        chat["canonical_df"] = chat["df"]
    undo_states = chat.setdefault("preparation_undo_states", [])
    undo_states.append(chat["df"])
    if len(undo_states) > MAX_UNDO_STATES:
        del undo_states[:len(undo_states) - MAX_UNDO_STATES]
    _commit_data_and_profile(chat, result.dataframe, derived)
    _append_history(chat, result.record)
    return result.record


def undo_preparation(chat: dict) -> dict:
    """Restore the immediately preceding prepared frame without changing source data."""
    undo_states = chat.get("preparation_undo_states", [])
    if not undo_states:
        raise PreparationError("There is no preparation operation available to undo.", code="nothing_to_undo")
    previous = undo_states[-1]
    derived = _derived_state(previous, chat.get("quality"))
    current = chat["df"]
    record = PreparationRecord(
        operation="undo",
        parameters=(),
        before_rows=len(current),
        after_rows=len(previous),
        before_columns=len(current.columns),
        after_columns=len(previous.columns),
        affected_rows=abs(len(current) - len(previous)),
        affected_cells=0,
        summary="Restored the previous preparation state.",
    )
    undo_states.pop()
    _commit_data_and_profile(chat, previous, derived)
    _append_history(chat, record)
    return record.to_dict()


def restore_canonical_dataset(chat: dict) -> dict:
    """Restore the canonical post-ingestion frame while retaining the raw source snapshot."""
    original = chat.get("canonical_df")
    if original is None:
        raise PreparationError("No canonical dataset is available to restore.", code="dataset_required")
    current = chat["df"]
    if current is original:
        raise PreparationError("The dataset is already at its canonical post-ingestion state.",
                               code="already_canonical")
    derived = _derived_state(original, chat.get("quality"))
    undo_states = chat.setdefault("preparation_undo_states", [])
    undo_states.append(current)
    if len(undo_states) > MAX_UNDO_STATES:
        del undo_states[:len(undo_states) - MAX_UNDO_STATES]
    _commit_data_and_profile(chat, original, derived)
    record = PreparationRecord(
        operation="restore_canonical",
        parameters=(),
        before_rows=len(current),
        after_rows=len(original),
        before_columns=len(current.columns),
        after_columns=len(original.columns),
        affected_rows=abs(len(current) - len(original)),
        affected_cells=0,
        summary="Restored the canonical post-ingestion dataset.",
    )
    _append_history(chat, record)
    return asdict(record)
