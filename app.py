"""Streamlit entry point for Proof-of-Skill."""

from __future__ import annotations

import streamlit as st

from src.agents.llm_provider import LLMConfigurationError
from src.models.agent import AgentState
from src.models.matching import SkillMatch
from src.services.app_helpers import (
    AGENT_STATE_KEY,
    PROCESSED_JOB_TEXT_KEY,
    TOOL_REGISTRY_KEY,
    UPLOAD_FINGERPRINT_KEY,
    generate_match_explanation,
    initialize_session_state,
    process_application_inputs,
)


def _render_evidence(match: SkillMatch) -> None:
    st.write(
        f"Matched candidate term: **{match.matched_candidate_skill}** "
        f"(explicit technical skill: {'yes' if match.explicit_technical_skill else 'no'})"
    )
    for evidence in match.evidence:
        pages = ", ".join(str(page) for page in evidence.source_pages) or "not recorded"
        st.write(f"- **{evidence.source}**, source page(s): {pages}")
        st.write(evidence.text)


def _render_analysis(state: AgentState) -> None:
    st.header("Deterministic analysis")
    summary = state.resume_summary
    if summary is not None:
        st.write(f"Resume: **{summary.filename}**")
        st.write(f"Extraction status: **{summary.extraction_status}**")
        st.write(f"Pages: {summary.total_pages}")
        if summary.message:
            st.warning(summary.message)
        if summary.failed_pages:
            st.warning(
                "Pages with extraction failures: "
                + ", ".join(str(page) for page in sorted(summary.failed_pages))
            )

    displayed_warnings: set[str] = set()
    for warning in state.warnings:
        if warning and warning not in displayed_warnings and (
            summary is None or warning != summary.message
        ):
            st.warning(warning)
            displayed_warnings.add(warning)

    if state.candidate is not None:
        st.subheader("Extracted technical skills")
        st.write(state.candidate.technical_skills or "No technical skills extracted.")

    if state.job is not None:
        st.subheader("Job requirements")
        st.write("Mandatory:", state.job.mandatory_skills or "None recognized")
        st.write("Preferred:", state.job.preferred_skills or "None recognized")

    if not state.is_match_current or state.matching_result is None:
        if state.candidate is None:
            st.info("Upload a text-based PDF resume to enable skill matching.")
        elif state.job is None:
            st.info("Enter a job description to enable skill matching.")
        return

    result = state.matching_result
    st.subheader("Skill coverage (not a hiring-probability prediction)")
    if result.overall_score is None:
        st.info("No recognizable job skills were found; skill coverage is unavailable.")
    else:
        st.metric("Overall skill coverage", f"{result.overall_score:.2f}%")
        left, right = st.columns(2)
        left.metric(
            "Mandatory skill coverage",
            f"{result.mandatory_coverage:.2f}%"
            if result.mandatory_coverage is not None
            else "Not available",
        )
        right.metric(
            "Preferred skill coverage",
            f"{result.preferred_coverage:.2f}%"
            if result.preferred_coverage is not None
            else "Not available",
        )

    with st.expander("Missing skills"):
        st.write(
            "Missing mandatory:",
            [item.skill for item in result.missing_mandatory_skills] or "None",
        )
        st.write(
            "Missing preferred:",
            [item.skill for item in result.missing_preferred_skills] or "None",
        )

    for label, matches in (
        ("Mandatory skill evidence", result.mandatory_matches),
        ("Preferred skill evidence", result.preferred_matches),
    ):
        with st.expander(label):
            if not matches:
                st.write("No matched skills in this category.")
            for match in matches:
                st.markdown(f"**{match.required_skill}**")
                _render_evidence(match)


def main() -> None:
    initialize_session_state(st.session_state)
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    registry = st.session_state[TOOL_REGISTRY_KEY]

    st.title("Proof-of-Skill")
    st.caption("Compare resume evidence with a job description using deterministic tools.")

    uploaded_file = st.file_uploader(
        "Resume PDF",
        type=["pdf"],
        key="resume_upload",
    )
    job_text = st.text_area(
        "Job description",
        height=240,
        key="job_description_input",
    )
    update = process_application_inputs(
        upload_bytes=uploaded_file.getvalue() if uploaded_file is not None else None,
        upload_filename=uploaded_file.name if uploaded_file is not None else None,
        job_text=job_text,
        previous_upload_fingerprint=st.session_state[UPLOAD_FINGERPRINT_KEY],
        previous_job_text=st.session_state[PROCESSED_JOB_TEXT_KEY],
        state=state,
        registry=registry,
    )
    st.session_state[UPLOAD_FINGERPRINT_KEY] = update.upload_fingerprint
    st.session_state[PROCESSED_JOB_TEXT_KEY] = update.job_text

    _render_analysis(state)

    if state.is_match_current:
        st.header("Optional Gemini explanation")
        st.info(
            "With consent, Gemini receives the job title/requirements and matched "
            "evidence excerpts (including source-page references) to explain this "
            "result. Contact details and the resume filename are omitted."
        )
        consent = st.checkbox(
            "I agree to send these job requirements and evidence excerpts to Gemini.",
            key="gemini_privacy_consent",
        )
        question = st.text_input(
            "What would you like explained?",
            value="Explain my skill coverage and the most important gaps.",
            key="gemini_question",
        )
        if st.button(
            "Generate explanation",
            disabled=not consent or not question.strip(),
        ):
            try:
                response = generate_match_explanation(
                    user_message=question,
                    state=state,
                    registry=registry,
                )
            except LLMConfigurationError:
                st.warning(
                    "Gemini is not configured. Set GEMINI_API_KEY in the process "
                    "environment; deterministic analysis remains available."
                )
            else:
                for warning in response.warnings:
                    st.warning(warning)
                if response.citations:
                    st.caption("Evidence cited")
                    for citation in response.citations:
                        pages = ", ".join(str(page) for page in citation.source_pages)
                        st.write(f"- {citation.source}, page(s): {pages or 'not recorded'}")
                        st.write(citation.text)

    if state.messages:
        st.header("Conversation")
        for message in state.messages:
            if message.role in {"user", "assistant"}:
                with st.chat_message(message.role):
                    st.write(message.content)


main()