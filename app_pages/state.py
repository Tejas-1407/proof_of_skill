"""Stable per-session UI state shared by native Streamlit pages."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

RESUME_BYTES_KEY = "ui_resume_bytes"
RESUME_FILENAME_KEY = "ui_resume_filename"
JOB_TEXT_KEY = "ui_job_description_text"
ASSISTANT_CONSENT_KEY = "ui_assistant_consent"
ASSISTANT_QUESTION_DRAFT_KEY = "ui_assistant_question_draft"
ASSISTANT_FOCUS_SKILL_KEY = "ui_assistant_focus_skill"
ASSISTANT_FALLBACK_DISPLAY_KEY = "ui_assistant_fallback_displays"
ASSISTANT_RESPONSE_LABELS_KEY = "ui_assistant_response_labels"
ASSISTANT_CITATIONS_KEY = "ui_assistant_citations"
DASHBOARD_INPUTS_OPEN_KEY = "ui_dashboard_inputs_open"
RESET_UPLOAD_WIDGET_KEY = "ui_reset_upload_widget"
RESUME_WIDGET_HAS_FILE_KEY = "ui_resume_widget_has_file"

RESUME_UPLOAD_WIDGET_KEY = "dashboard_resume_upload"
JOB_TEXT_WIDGET_KEY = "dashboard_job_description"
ASSISTANT_CONSENT_WIDGET_KEY = "assistant_consent_widget"
ASSISTANT_QUESTION_WIDGET_KEY = "assistant_question_widget"
ASSISTANT_CHAT_INPUT_KEY = "assistant_chat_input"


def initialize_page_state(session_state: MutableMapping[str, Any]) -> None:
    """Initialize durable input and consent values shared across pages."""
    defaults = {
        RESUME_BYTES_KEY: None,
        RESUME_FILENAME_KEY: None,
        JOB_TEXT_KEY: "",
        ASSISTANT_CONSENT_KEY: False,
        ASSISTANT_QUESTION_DRAFT_KEY: "",
        ASSISTANT_FOCUS_SKILL_KEY: None,
        ASSISTANT_FALLBACK_DISPLAY_KEY: {},
        ASSISTANT_RESPONSE_LABELS_KEY: {},
        ASSISTANT_CITATIONS_KEY: {},
        ASSISTANT_CHAT_INPUT_KEY: "",
        RESET_UPLOAD_WIDGET_KEY: False,
        RESUME_WIDGET_HAS_FILE_KEY: False,
    }
    for key, value in defaults.items():
        if key not in session_state:
            session_state[key] = value


def capture_dashboard_drafts(session_state: MutableMapping[str, Any]) -> None:
    """Persist current dashboard widgets before Streamlit switches pages."""
    if session_state.get(RESET_UPLOAD_WIDGET_KEY):
        session_state.pop(RESUME_UPLOAD_WIDGET_KEY, None)
        session_state[RESET_UPLOAD_WIDGET_KEY] = False
        session_state[RESUME_WIDGET_HAS_FILE_KEY] = False
    elif RESUME_UPLOAD_WIDGET_KEY not in session_state:
        session_state[RESUME_WIDGET_HAS_FILE_KEY] = False
    else:
        uploaded_file = session_state.get(RESUME_UPLOAD_WIDGET_KEY)
        if uploaded_file is None:
            if session_state.get(RESUME_WIDGET_HAS_FILE_KEY):
                session_state[RESUME_BYTES_KEY] = None
                session_state[RESUME_FILENAME_KEY] = None
                session_state[RESUME_WIDGET_HAS_FILE_KEY] = False
        else:
            session_state[RESUME_BYTES_KEY] = uploaded_file.getvalue()
            session_state[RESUME_FILENAME_KEY] = uploaded_file.name
            session_state[RESUME_WIDGET_HAS_FILE_KEY] = True

    if JOB_TEXT_WIDGET_KEY in session_state:
        session_state[JOB_TEXT_KEY] = session_state[JOB_TEXT_WIDGET_KEY]
    if ASSISTANT_QUESTION_WIDGET_KEY in session_state:
        session_state[ASSISTANT_QUESTION_DRAFT_KEY] = session_state[
            ASSISTANT_QUESTION_WIDGET_KEY
        ]


def reset_assistant_consent(session_state: MutableMapping[str, Any]) -> None:
    """Revoke consent and clear its page widget after source inputs change."""
    session_state[ASSISTANT_CONSENT_KEY] = False
    session_state.pop(ASSISTANT_CONSENT_WIDGET_KEY, None)
