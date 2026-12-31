"""Consent-gated assistant using the existing Gemini/orchestrator workflow."""

from __future__ import annotations

import streamlit as st

from app_pages.assistant_context import _request_preview
from app_pages.state import (
    ASSISTANT_CONSENT_KEY,
    ASSISTANT_CONSENT_WIDGET_KEY,
    ASSISTANT_FOCUS_SKILL_KEY,
    ASSISTANT_QUESTION_DRAFT_KEY,
    ASSISTANT_QUESTION_WIDGET_KEY,
)
from src.models.agent import AgentState, ChatMessage
from src.models.matching import SkillEvidence
from src.services.app_helpers import (
    AGENT_STATE_KEY,
    TOOL_REGISTRY_KEY,
    generate_match_explanation,
)
from src.ui.components import empty_state, section_header


def _persist_consent() -> None:
    st.session_state[ASSISTANT_CONSENT_KEY] = st.session_state[
        ASSISTANT_CONSENT_WIDGET_KEY
    ]


def _show_citations(citations: list[SkillEvidence]) -> None:
    if not citations:
        return
    section_header("Evidence citations")
    for citation in citations:
        with st.container(border=True):
            st.caption(citation.source.replace("_", " ").title())
            pages = ", ".join(str(page) for page in citation.source_pages) or "not recorded"
            st.caption(f"Source page(s): {pages}")
            st.write(citation.text)


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    registry = st.session_state[TOOL_REGISTRY_KEY]
    st.title("AI Career Assistant")

    if not state.is_match_current:
        empty_state(
            "Current analysis required",
            "Run resume and job-description analysis from the Dashboard before asking "
            "for an explanation.",
        )
        return

    focus_skill = st.session_state.pop(ASSISTANT_FOCUS_SKILL_KEY, None)
    if focus_skill:
        st.session_state.pop(ASSISTANT_QUESTION_WIDGET_KEY, None)
        st.session_state[ASSISTANT_QUESTION_DRAFT_KEY] = (
            f"How can I improve the evidence for {focus_skill}?"
        )
        st.info(f"Current skill gap: {focus_skill}")

    if state.messages:
        section_header("Conversation history")
        for message in state.messages:
            if message.role in {"user", "assistant"}:
                with st.chat_message(message.role):
                    st.write(message.content)

    if ASSISTANT_QUESTION_WIDGET_KEY not in st.session_state:
        st.session_state[ASSISTANT_QUESTION_WIDGET_KEY] = st.session_state[
            ASSISTANT_QUESTION_DRAFT_KEY
        ] or "Explain my skill coverage and the most important gaps."
    question = st.text_area(
        "Question",
        key=ASSISTANT_QUESTION_WIDGET_KEY,
        height=100,
    )
    st.session_state[ASSISTANT_QUESTION_DRAFT_KEY] = question

    section_header("Privacy preview")
    st.write(
        "With consent, Gemini receives the current question, prior conversation, "
        "resume extraction status and profile counts, job title/company/recognized "
        "requirements, and the current match with evidence excerpts and page numbers. "
        "Contact details, the resume filename, and full raw resume/job-description "
        "text are not included. No tools are enabled."
    )
    with st.expander("Exact request data"):
        st.json(_request_preview(state, question.strip()))

    if ASSISTANT_CONSENT_WIDGET_KEY not in st.session_state:
        st.session_state[ASSISTANT_CONSENT_WIDGET_KEY] = bool(
            st.session_state[ASSISTANT_CONSENT_KEY]
        )
    consent = st.checkbox(
        "I consent to sending the request data shown above to Gemini.",
        key=ASSISTANT_CONSENT_WIDGET_KEY,
        on_change=_persist_consent,
    )
    if st.button(
        "Generate explanation",
        disabled=not consent or not question.strip(),
        key="assistant_generate_explanation",
    ):
        response = generate_match_explanation(
            user_message=question,
            state=state,
            registry=registry,
        )
        if response is None:
            state.messages.append(
                ChatMessage(role="user", content=question.strip())
            )
            st.warning(
                "Gemini is not configured. Set GEMINI_API_KEY in the process "
                "environment or repository .env; deterministic analysis remains available."
            )
            with st.chat_message("user"):
                st.write(question.strip())
        else:
            if response.used_llm:
                st.success("Gemini response")
            else:
                st.warning("Deterministic fallback — Gemini could not provide a response.")
            with st.chat_message("user"):
                st.write(question.strip())
            with st.chat_message("assistant"):
                st.write(response.answer)
            for warning in response.warnings:
                st.warning(warning)
            _show_citations(response.citations)


main()
