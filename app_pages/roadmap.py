"""Deterministic, priority-ordered queue of current skill gaps."""

from __future__ import annotations

import streamlit as st

from app_pages.state import ASSISTANT_FOCUS_SKILL_KEY
from src.models.agent import AgentState
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import empty_state, section_header, status_badge


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    st.title("Preparation Roadmap")
    section_header(
        "Prioritized gap queue",
        "Missing mandatory requirements come before preferred requirements.",
    )

    result = state.matching_result if state.is_match_current else None
    if result is None:
        empty_state(
            "No current skill gaps",
            "Run resume and job-description analysis from the Dashboard first.",
        )
    else:
        gaps = [
            *result.missing_mandatory_skills,
            *result.missing_preferred_skills,
        ]
        if not gaps:
            empty_state(
                "No recognized gaps",
                "Every recognized job skill has matching resume evidence.",
            )
        for index, gap in enumerate(gaps, start=1):
            with st.container(border=True):
                st.caption(f"Priority {index}")
                status_badge("Requirement", gap.priority)
                st.text(gap.skill)
                if st.button(
                    f"Discuss {gap.skill} with the assistant",
                    key=f"roadmap_gap_{gap.priority}_{gap.skill}",
                ):
                    st.session_state[ASSISTANT_FOCUS_SKILL_KEY] = gap.skill
                    st.switch_page("app_pages/assistant.py")

    section_header("Future capabilities")
    st.info(
        "Personalized learning plans and interview-question generation are planned "
        "and are not implemented."
    )


main()
