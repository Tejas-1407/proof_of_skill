"""Deterministic job-description extraction results."""

from __future__ import annotations

import streamlit as st

from src.models.agent import AgentState
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import empty_state, section_header


def _list_section(title: str, values: list[str]) -> None:
    section_header(title)
    if not values:
        empty_state(f"No {title.casefold()} found", "No items were extracted for this section.")
        return
    for value in values:
        st.markdown(f"- {value}")


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    st.title("Job Analysis")

    job = state.job
    if job is None:
        empty_state(
            "No job description analyzed",
            "Enter a job description on the Dashboard to see its analysis.",
        )
        return

    section_header("Job details")
    st.caption("Job title")
    st.text(job.job_title or "Not identified")
    st.caption("Company")
    st.text(job.company or "Not identified")

    _list_section("Mandatory requirements", job.mandatory_skills)
    _list_section("Preferred requirements", job.preferred_skills)
    _list_section("Responsibilities", job.responsibilities)
    _list_section("Qualifications", job.qualifications)

    with st.expander("Raw job description"):
        st.text(job.raw_text)


main()
