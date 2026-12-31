"""Candidate-facing overview of extracted job requirements."""

from __future__ import annotations

import streamlit as st

from src.models.agent import AgentState
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import (
    clean_display_title,
    empty_state,
    page_header,
    section_header,
    skill_tag,
)


def _render_skills(title: str, skills: list[str], *, tone: str) -> None:
    section_header(title)
    if not skills:
        empty_state(
            f"No {title.casefold()} extracted",
            "No items were extracted in this category. Review the raw job description "
            "if you expected details.",
        )
        return

    tag_cols = st.columns(min(len(skills), 5))
    for index, skill in enumerate(skills):
        with tag_cols[index % len(tag_cols)]:
            skill_tag(skill, tone=tone)


def _render_bullet_group(title: str, values: list[str]) -> None:
    section_header(title)
    if not values:
        st.caption(
            f"No {title.casefold()} were extracted. Review the raw job description "
            "if you expected details."
        )
        return

    for value in values[:4]:
        st.write(value)
    if len(values) > 4:
        with st.expander(f"Show all {len(values)} items"):
            for value in values[4:]:
                st.write(value)


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    page_header(
        "Job Analysis",
        "The target role and requirements identified from the job description.",
    )

    job = state.job
    if job is None:
        empty_state(
            "No job description analyzed",
            "Enter a job description on the Dashboard to see its analysis.",
        )
        return

    with st.container(border=True):
        title = clean_display_title(job.job_title) or "Target role not identified"
        st.subheader(title)
        st.caption(f"Company: {job.company or 'Not identified from the provided text'}")

    mandatory_col, preferred_col = st.columns(2)
    with mandatory_col:
        _render_skills("Mandatory requirements", job.mandatory_skills, tone="mandatory")
    with preferred_col:
        _render_skills("Preferred requirements", job.preferred_skills, tone="preferred")

    responsibilities_col, qualifications_col = st.columns(2)
    with responsibilities_col:
        _render_bullet_group("Responsibilities", job.responsibilities)
    with qualifications_col:
        _render_bullet_group("Qualifications", job.qualifications)

    with st.expander("Raw job description"):
        st.text(job.raw_text)


main()
