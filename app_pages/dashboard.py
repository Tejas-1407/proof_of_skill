"""Resume and job-description workspace with current match overview."""

from __future__ import annotations

import streamlit as st

from app_pages.state import (
    ASSISTANT_FOCUS_SKILL_KEY,
    JOB_TEXT_KEY,
    JOB_TEXT_WIDGET_KEY,
    RESET_UPLOAD_WIDGET_KEY,
    RESUME_BYTES_KEY,
    RESUME_FILENAME_KEY,
    RESUME_UPLOAD_WIDGET_KEY,
    reset_assistant_consent,
)
from src.models.agent import AgentState
from src.services.app_helpers import (
    AGENT_STATE_KEY,
    PROCESSED_JOB_TEXT_KEY,
    TOOL_REGISTRY_KEY,
    UPLOAD_FINGERPRINT_KEY,
    process_application_inputs,
)
from src.ui.charts import build_coverage_option
from src.ui.components import empty_state, kpi_card, section_header, status_badge


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    registry = st.session_state[TOOL_REGISTRY_KEY]

    st.title("Dashboard")
    section_header(
        "Resume and job workspace",
        "Upload a PDF resume and enter a job description for deterministic analysis.",
    )
    with st.container(border=True):
        current_filename = st.session_state[RESUME_FILENAME_KEY]
        if st.session_state[RESUME_BYTES_KEY] is not None:
            st.caption(f"Current resume: {current_filename or 'Uploaded PDF'}")

        uploaded_file = st.file_uploader(
            "Resume PDF",
            type=["pdf"],
            key=RESUME_UPLOAD_WIDGET_KEY,
        )
        if uploaded_file is not None:
            st.session_state[RESUME_BYTES_KEY] = uploaded_file.getvalue()
            st.session_state[RESUME_FILENAME_KEY] = uploaded_file.name

        if st.session_state[RESUME_BYTES_KEY] is not None and st.button(
            "Remove current resume",
            key="remove_resume",
        ):
            st.session_state[RESUME_BYTES_KEY] = None
            st.session_state[RESUME_FILENAME_KEY] = None
            st.session_state[RESET_UPLOAD_WIDGET_KEY] = True

        if JOB_TEXT_WIDGET_KEY not in st.session_state:
            st.session_state[JOB_TEXT_WIDGET_KEY] = st.session_state[JOB_TEXT_KEY]
        job_text = st.text_area(
            "Job description",
            height=240,
            key=JOB_TEXT_WIDGET_KEY,
        )
        st.session_state[JOB_TEXT_KEY] = job_text

    update = process_application_inputs(
        upload_bytes=st.session_state[RESUME_BYTES_KEY],
        upload_filename=st.session_state[RESUME_FILENAME_KEY],
        job_text=job_text,
        previous_upload_fingerprint=st.session_state[UPLOAD_FINGERPRINT_KEY],
        previous_job_text=st.session_state[PROCESSED_JOB_TEXT_KEY],
        state=state,
        registry=registry,
    )
    st.session_state[UPLOAD_FINGERPRINT_KEY] = update.upload_fingerprint
    st.session_state[PROCESSED_JOB_TEXT_KEY] = update.job_text
    if update.inputs_changed:
        reset_assistant_consent(st.session_state)

    section_header("Current analysis status")
    latest_resume_record = next(
        (
            record
            for record in reversed(state.tool_history)
            if record.tool_name == "analyze_resume"
        ),
        None,
    )
    if state.resume_summary is not None:
        resume_status = state.resume_summary.extraction_status
    elif (
        st.session_state[RESUME_BYTES_KEY] is not None
        and latest_resume_record is not None
        and not latest_resume_record.ok
    ):
        resume_status = "failed"
    else:
        resume_status = "pending"

    resume_status_col, job_status_col, match_status_col = st.columns(3)
    with resume_status_col:
        status_badge("Resume", resume_status)
    with job_status_col:
        status_badge("Job description", "ready" if state.job is not None else "pending")
    with match_status_col:
        status_badge("Skill match", "ready" if state.is_match_current else "pending")

    result = state.matching_result if state.is_match_current else None
    if result is not None and state.job is not None:
        matched_count = len(result.mandatory_matches) + len(result.preferred_matches)
        gap_count = len(result.missing_mandatory_skills) + len(
            result.missing_preferred_skills
        )
        st.caption(
            f"Recent analysis: {state.resume_summary.filename if state.resume_summary else 'Resume'} "
            f"against {state.job.job_title or 'the job description'} · "
            f"{matched_count} skills matched · {gap_count} gaps"
        )
    elif state.resume_summary is not None or state.job is not None:
        st.caption("Recent analysis is incomplete; update the missing input to continue.")
    else:
        st.caption("No analysis has been run yet.")

    overall, mandatory, preferred, missing = st.columns(4)
    with overall:
        kpi_card(
            "Overall coverage",
            f"{result.overall_score:.1f}%"
            if result is not None and result.overall_score is not None
            else None,
            help_text="Skill coverage only; not hiring probability.",
        )
    with mandatory:
        kpi_card(
            "Mandatory coverage",
            f"{result.mandatory_coverage:.1f}%"
            if result is not None and result.mandatory_coverage is not None
            else None,
        )
    with preferred:
        kpi_card(
            "Preferred coverage",
            f"{result.preferred_coverage:.1f}%"
            if result is not None and result.preferred_coverage is not None
            else None,
        )
    with missing:
        kpi_card(
            "Missing mandatory skills",
            len(result.missing_mandatory_skills) if result is not None else None,
        )

    section_header(
        "Coverage overview",
        "Percent of recognized mandatory and preferred skills with resume evidence.",
    )
    st.echarts_chart(
        build_coverage_option(
            result.mandatory_coverage if result is not None else None,
            result.preferred_coverage if result is not None else None,
        ),
        height=320,
        key="dashboard_coverage_chart",
        alt=(
            "Skill coverage chart showing the percentage of mandatory and preferred "
            "job skills with resume evidence."
        ),
    )

    section_header("Important skill gaps", "Mandatory gaps are listed before preferred gaps.")
    if result is None:
        empty_state("Analysis needed", "Add a resume and job description to identify skill gaps.")
    else:
        gaps = [
            *result.missing_mandatory_skills,
            *result.missing_preferred_skills,
        ]
        if not gaps:
            empty_state("No recognized gaps", "Every recognized job skill has matching evidence.")
        for gap in gaps:
            with st.container(border=True):
                status_badge("Priority", gap.priority)
                st.text(gap.skill)
                if st.button(
                    f"Discuss {gap.skill} with the assistant",
                    key=f"dashboard_gap_{gap.priority}_{gap.skill}",
                ):
                    st.session_state[ASSISTANT_FOCUS_SKILL_KEY] = gap.skill
                    st.switch_page("app_pages/assistant.py")

    warnings = list(state.warnings)
    if (
        latest_resume_record is not None
        and not latest_resume_record.ok
        and latest_resume_record.error
        and not any(latest_resume_record.error in warning for warning in warnings)
    ):
        warnings.append(latest_resume_record.error)
    if warnings:
        section_header("Analysis notes")
        for warning in dict.fromkeys(warnings):
            st.warning(warning)


main()
