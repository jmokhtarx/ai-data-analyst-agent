"""
backend/session.py

Chat bookkeeping for the AI Data Analyst Agent. Every function works on
plain dicts, so nothing here depends on Streamlit - the UI decides where
the `chats` dict lives (e.g. st.session_state).
"""

import uuid


def new_chat() -> dict:
    """Return an empty chat record."""
    return {
        "title": "New chat",
        "messages": [],
        "df": None,
        "canonical_df": None,
        "source_df": None,
        "profile": None,
        "profile_result": None,
        "dataset_name": None,
        "analysis": None,
        "quality": None,
        "quality_assessment": None,
        "preparation_history": [],
        "preparation_history_truncated": False,
        "preparation_undo_states": [],
        "last_query": None,
        "last_insight": None,
        "last_result_table": None,
        "last_analysis_context": None,
        "analysis_history": [],
        "overview_pending": False,
    }


def create_chat(chats: dict) -> str:
    """Add a new empty chat to `chats` and return its id."""
    chat_id = str(uuid.uuid4())[:8]
    chats[chat_id] = new_chat()
    return chat_id


def delete_chat(chats: dict, chat_id: str, active_id: str):
    """Remove a chat and return the id that should be active afterwards."""
    del chats[chat_id]
    if active_id == chat_id:
        remaining = list(chats.keys())
        return remaining[0] if remaining else None
    return active_id


def rename_chat(chat: dict, new_title: str):
    """Rename a chat, ignoring blank titles."""
    if new_title and new_title.strip():
        chat["title"] = new_title.strip()


def clear_messages(chat: dict):
    """Clear the conversation but keep the 'Dataset loaded' message."""
    chat["messages"] = chat["messages"][:1] if chat["messages"] else []


def reset_dataset(chat: dict):
    """Drop the chat's dataset and conversation so a new file can be uploaded."""
    chat.update(new_chat())
