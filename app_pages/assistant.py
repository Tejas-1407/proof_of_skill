"""Consent-gated assistant using the existing Gemini/orchestrator workflow."""

from __future__ import annotations

import streamlit as st

from app_pages.state import (
    ASSISTANT_CITATIONS_KEY,
    ASSISTANT_CHAT_INPUT_KEY,
    ASSISTANT_CONSENT_KEY,
    ASSISTANT_CONSENT_WIDGET_KEY,
    ASSISTANT_FALLBACK_DISPLAY_KEY,
    ASSISTANT_FOCUS_SKILL_KEY,
    ASSISTANT_QUESTION_DRAFT_KEY,
    ASSISTANT_RESPONSE_LABELS_KEY,
)
from src.models.agent import AgentState, ChatMessage
from src.services.app_helpers import (
    AGENT_STATE_KEY,
    TOOL_REGISTRY_KEY,
    generate_match_explanation,
)
from src.ui.components import empty_state, page_header


def _friendly_fallback_message() -> str:
    return (
        "I couldn't generate an explanation right now. Your deterministic coverage "
        "and evidence are still available on the Dashboard and Skill Intelligence pages."
    )


def _is_standalone_greeting(message: str) -> bool:
    normalized = message.strip().casefold().strip(" .,!?")
    return normalized in {
        "hi",
        "hello",
        "hey",
        "hi there",
        "hello there",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
    }


def _persist_consent() -> None:
    st.session_state[ASSISTANT_CONSENT_KEY] = st.session_state[
        ASSISTANT_CONSENT_WIDGET_KEY
    ]


def _revoke_consent_and_reset() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    state.messages.clear()
    st.session_state[ASSISTANT_CONSENT_KEY] = False
    st.session_state.pop(ASSISTANT_CONSENT_WIDGET_KEY, None)
    st.session_state[ASSISTANT_CHAT_INPUT_KEY] = ""
    st.session_state[ASSISTANT_QUESTION_DRAFT_KEY] = ""
    st.session_state[ASSISTANT_FALLBACK_DISPLAY_KEY] = {}
    st.session_state[ASSISTANT_RESPONSE_LABELS_KEY] = {}
    st.session_state[ASSISTANT_CITATIONS_KEY] = {}


def _prompt_starters(state: AgentState) -> list[str]:
    result = state.matching_result if state.is_match_current else None
    if result is None:
        return []

    gaps: list[tuple[str, bool]] = [
        (item.skill, True) for item in result.missing_mandatory_skills
    ]
    gaps.extend(
        (match.required_skill, False)
        for match in (*result.mandatory_matches, *result.preferred_matches)
        if match.explicit_technical_skill
        and not match.project_evidence
        and not match.experience_evidence
    )
    gaps.extend((item.skill, True) for item in result.missing_preferred_skills)

    starters: list[str] = []
    seen: set[str] = set()
    for skill, missing in gaps:
        if skill.casefold() in seen:
            continue
        seen.add(skill.casefold())
        if missing:
            starters.append(
                f"How should I address the lack of resume evidence for {skill}?"
            )
        else:
            starters.append(f"How can I better show my experience with {skill}?")
        if len(starters) == 3:
            break

    if not starters:
        starters.append("What resume evidence supports my strongest skill match?")
    return starters


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    registry = st.session_state[TOOL_REGISTRY_KEY]
    page_header(
        "AI Career Assistant",
        "Explore your evidence and prepare questions about the target role.",
    )

    if not state.is_match_current:
        empty_state(
            "Current analysis required",
            "Run resume and job-description analysis from the Dashboard before asking "
            "for an explanation.",
        )
        return

    focus_skill = st.session_state.pop(ASSISTANT_FOCUS_SKILL_KEY, None)
    if focus_skill:
        st.session_state[ASSISTANT_CHAT_INPUT_KEY] = (
            f"How can I improve the evidence for {focus_skill}?"
        )
        st.info(f"Current skill gap: {focus_skill}")

    fallback_displays = st.session_state[ASSISTANT_FALLBACK_DISPLAY_KEY]
    citations_by_message = st.session_state[ASSISTANT_CITATIONS_KEY]
    response_labels = st.session_state[ASSISTANT_RESPONSE_LABELS_KEY]
    active_message_ids = {message.timestamp.isoformat() for message in state.messages}
    fallback_displays = {
        message_id: content
        for message_id, content in fallback_displays.items()
        if message_id in active_message_ids
    }
    for message in state.messages:
        message_id = message.timestamp.isoformat()
        if message.role == "assistant" and message_id in fallback_displays:
            message.content = fallback_displays[message_id]
    st.session_state[ASSISTANT_FALLBACK_DISPLAY_KEY] = fallback_displays
    assistant_message_ids = {
        message.timestamp.isoformat()
        for message in state.messages
        if message.role == "assistant"
    }
    citations_by_message = {
        message_id: citations
        for message_id, citations in citations_by_message.items()
        if message_id in assistant_message_ids
    }
    st.session_state[ASSISTANT_CITATIONS_KEY] = citations_by_message
    response_labels = {
        message_id: label
        for message_id, label in response_labels.items()
        if message_id in assistant_message_ids
    }
    st.session_state[ASSISTANT_RESPONSE_LABELS_KEY] = response_labels

    starters = _prompt_starters(state)
    if starters and not state.messages:
        st.caption("Questions to get started")
        prompt_columns = st.columns(len(starters))
        for index, (column, starter) in enumerate(zip(prompt_columns, starters)):
            with column:
                if st.button(
                    starter,
                    key=f"assistant_prompt_starter_{index}",
                    use_container_width=True,
                ):
                    st.session_state[ASSISTANT_CHAT_INPUT_KEY] = starter

    consent = bool(st.session_state[ASSISTANT_CONSENT_KEY])
    with st.expander("Privacy and consent", expanded=not consent):
        sent_col, excluded_col = st.columns(2)
        with sent_col:
            st.markdown(
                "**Sent to Gemini after consent**\n"
                "- Your question and prior conversation\n"
                "- Resume extraction status, page counts, and counts of skills, "
                "projects, experience, education, and certifications\n"
                "- Job title, company, and mandatory/preferred requirements\n"
                "- Match coverage, matched/missing skills, and relevant evidence "
                "excerpts with source pages and project names where available"
            )
        with excluded_col:
            st.markdown(
                "**Never sent**\n"
                "- Contact details, resume filenames, or local file paths\n"
                "- Raw resume files or full raw resume/job-description text\n"
                "- Access to local files or analysis tools"
            )
        if consent:
            st.caption("Consent is active for this session.")
        else:
            st.caption(
                "No question is sent until you grant consent and submit it in chat."
            )
            if ASSISTANT_CONSENT_WIDGET_KEY not in st.session_state:
                st.session_state[ASSISTANT_CONSENT_WIDGET_KEY] = False
            st.checkbox(
                "I consent to sending the information described above to Gemini.",
                key=ASSISTANT_CONSENT_WIDGET_KEY,
                on_change=_persist_consent,
            )

    if consent:
        st.button(
            "Revoke consent and reset conversation",
            key="assistant_revoke_consent",
            on_click=_revoke_consent_and_reset,
        )

    question = st.chat_input(
        "Ask a follow-up about your match, evidence, or next steps...",
        key=ASSISTANT_CHAT_INPUT_KEY,
        disabled=not consent,
    )
    configuration_warning = False
    if question and question.strip():
        if not st.session_state[ASSISTANT_CONSENT_KEY]:
            st.warning("Grant consent before sending a question to Gemini.")
            return
        submitted_question = question.strip()
        if _is_standalone_greeting(submitted_question):
            state.messages.append(
                ChatMessage(role="user", content=submitted_question)
            )
            greeting = (
                "Hi! What would you like help with about your target role or resume evidence?"
            )
            assistant_message = ChatMessage(role="assistant", content=greeting)
            state.messages.append(assistant_message)
            response_labels[assistant_message.timestamp.isoformat()] = "Assistant reply"
            st.session_state[ASSISTANT_RESPONSE_LABELS_KEY] = response_labels
        else:
            response = generate_match_explanation(
                user_message=submitted_question,
                state=state,
                registry=registry,
            )
            if response is None:
                state.messages.append(
                    ChatMessage(role="user", content=submitted_question)
                )
                configuration_warning = True
            else:
                if not response.used_llm:
                    displayed_answer = _friendly_fallback_message()
                    assistant_messages = [
                        message
                        for message in reversed(state.messages)
                        if message.role == "assistant"
                    ]
                    if assistant_messages:
                        assistant_message = assistant_messages[0]
                        assistant_message.content = displayed_answer
                        message_id = assistant_message.timestamp.isoformat()
                        fallback_displays[message_id] = displayed_answer
                        st.session_state[ASSISTANT_FALLBACK_DISPLAY_KEY] = (
                            fallback_displays
                        )
                assistant_message = next(
                    (
                        message
                        for message in reversed(state.messages)
                        if message.role == "assistant"
                    ),
                    None,
                )
                if assistant_message is not None:
                    message_id = assistant_message.timestamp.isoformat()
                    citations_by_message[message_id] = response.citations
                    st.session_state[ASSISTANT_CITATIONS_KEY] = citations_by_message

    if state.messages:
        for message in sorted(state.messages, key=lambda item: item.timestamp):
            if message.role not in {"user", "assistant"}:
                continue
            with st.chat_message(message.role):
                if message.role == "assistant":
                    message_id = message.timestamp.isoformat()
                    is_fallback = message_id in fallback_displays
                    label = response_labels.get(message_id)
                    if label is None:
                        label = (
                            "Deterministic fallback"
                            if is_fallback
                            else "Gemini response"
                        )
                    st.caption(label)
                    st.write(
                        fallback_displays.get(message_id, message.content)
                    )
                else:
                    st.write(message.content)

    if configuration_warning:
        st.warning(
            "Gemini is not configured for this session. Your deterministic "
            "analysis is still available; no request was sent."
        )


main()
