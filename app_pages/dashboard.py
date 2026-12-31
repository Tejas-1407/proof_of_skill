"""Candidate-first overview of current resume and job evidence."""

from __future__ import annotations

import streamlit as st

from app_pages.state import (
    ASSISTANT_FOCUS_SKILL_KEY,
    DASHBOARD_INPUTS_OPEN_KEY,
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
from src.ui.components import (
    empty_state,
    kpi_card,
    page_header,
    section_header,
    skill_tag,
    status_badge,
)


def _render_inputs(state: AgentState) -> str:
    if DASHBOARD_INPUTS_OPEN_KEY not in st.session_state:
        st.session_state[DASHBOARD_INPUTS_OPEN_KEY] = not state.is_match_current

    inputs_open = st.toggle(
        "Edit resume and job inputs",
        key=DASHBOARD_INPUTS_OPEN_KEY,
    )
    if inputs_open:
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
                height=180,
                key=JOB_TEXT_WIDGET_KEY,
            )
            st.session_state[JOB_TEXT_KEY] = job_text
            return job_text

    return st.session_state[JOB_TEXT_KEY]


def _resume_status(state: AgentState) -> str:
    if state.resume_summary is not None:
        return state.resume_summary.extraction_status
    latest_resume_record = next(
        (
            record
            for record in reversed(state.tool_history)
            if record.tool_name == "analyze_resume"
        ),
        None,
    )
    if (
        st.session_state[RESUME_BYTES_KEY] is not None
        and latest_resume_record is not None
        and not latest_resume_record.ok
    ):
        return "failed"
    return "pending"


def _render_status(state: AgentState) -> None:
    section_header("Analysis status")
    status_cols = st.columns(3)
    with status_cols[0]:
        status_badge("Resume", _resume_status(state))
    with status_cols[1]:
        status_badge("Job description", "ready" if state.job is not None else "pending")
    with status_cols[2]:
        status_badge("Skill match", "ready" if state.is_match_current else "pending")


def _render_analysis_notes(state: AgentState) -> None:
    latest_resume_record = next(
        (
            record
            for record in reversed(state.tool_history)
            if record.tool_name == "analyze_resume"
        ),
        None,
    )
    warnings = list(state.warnings)
    if (
        latest_resume_record is not None
        and not latest_resume_record.ok
        and latest_resume_record.error
        and not any(latest_resume_record.error in warning for warning in warnings)
    ):
        warnings.append(latest_resume_record.error)
    if warnings:
        with st.expander("Analysis notes"):
            for warning in dict.fromkeys(warnings):
                st.warning(warning)


def _render_current_analysis(state: AgentState) -> None:
    _render_status(state)
    result = state.matching_result if state.is_match_current else None
    if result is None:
        section_header("Your analysis")
        empty_state(
            "Ready when you are",
            "Add a resume and target job to see the evidence that aligns and the "
            "requirements to strengthen.",
        )
        _render_analysis_notes(state)
        return

    section_header("Current analysis")

    if state.job is not None:
        matched_count = len(result.mandatory_matches) + len(result.preferred_matches)
        gap_count = len(result.missing_mandatory_skills) + len(
            result.missing_preferred_skills
        )
        resume_name = (
            state.resume_summary.filename if state.resume_summary else "Resume"
        )
        st.caption(
            f"Recent analysis: {resume_name} against "
            f"{state.job.job_title or 'the job description'} · "
            f"{matched_count} matched skills · {gap_count} evidence gaps"
        )

    metric_cols = st.columns(4)
    with metric_cols[0]:
        kpi_card(
            "Overall skill coverage",
            f"{result.overall_score:.1f}%"
            if result.overall_score is not None
            else None,
            help_text="Resume evidence coverage, not hiring probability.",
        )
    with metric_cols[1]:
        kpi_card(
            "Mandatory coverage",
            f"{result.mandatory_coverage:.1f}%"
            if result.mandatory_coverage is not None
            else None,
        )
    with metric_cols[2]:
        kpi_card(
            "Preferred coverage",
            f"{result.preferred_coverage:.1f}%"
            if result.preferred_coverage is not None
            else None,
        )
    with metric_cols[3]:
        kpi_card("Mandatory gaps", len(result.missing_mandatory_skills))

    coverage_col, gaps_col = st.columns([1.05, 1])
    with coverage_col:
        section_header(
            "Coverage",
            "Recognized job skills with matching resume evidence.",
        )
        st.echarts_chart(
            build_coverage_option(
                result.mandatory_coverage,
                result.preferred_coverage,
            ),
            height=300,
            key="dashboard_coverage_chart",
            alt=(
                "Skill coverage chart showing the percentage of mandatory and "
                "preferred job skills with resume evidence."
            ),
        )

    with gaps_col:
        section_header(
            "Priority evidence gaps",
            "Mandatory requirements appear before preferred requirements.",
        )
        gaps = [
            *result.missing_mandatory_skills,
            *result.missing_preferred_skills,
        ]
        if not gaps:
            empty_state(
                "No recognized gaps",
                "Every recognized job skill has matching resume evidence.",
            )
        else:
            for gap in gaps[:5]:
                gap_col, action_col = st.columns([3, 1])
                with gap_col:
                    skill_tag(gap.skill, tone=gap.priority)
                with action_col:
                    if st.button(
                        "Discuss",
                        key=f"dashboard_gap_{gap.priority}_{gap.skill}",
                        help=f"Discuss evidence for {gap.skill} with the assistant.",
                    ):
                        st.session_state[ASSISTANT_FOCUS_SKILL_KEY] = gap.skill
                        st.switch_page("app_pages/assistant.py")
            if len(gaps) > 5:
                st.caption(f"{len(gaps) - 5} additional gaps are in Skill Intelligence.")

        link_cols = st.columns(2)
        with link_cols[0]:
            st.page_link(
                "app_pages/skill_intelligence.py",
                label="Explore skill evidence",
            )
        with link_cols[1]:
            st.page_link(
                "app_pages/roadmap.py",
                label="Open preparation roadmap",
            )

    _render_analysis_notes(state)


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    registry = st.session_state[TOOL_REGISTRY_KEY]

    page_header(
        "Dashboard",
        "See how your resume evidence relates to the job you want.",
    )
    analysis_slot = st.empty()
    job_text = _render_inputs(state)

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
        st.rerun()

    with analysis_slot.container():
        _render_current_analysis(state)


main()
