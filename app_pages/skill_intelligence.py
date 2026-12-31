"""Skill-level match, gap, and evidence-source exploration."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from src.models.agent import AgentState
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.charts import build_evidence_source_option, build_matched_missing_option
from src.ui.components import empty_state, evidence_card, section_header, status_badge


def _missing_card(skill: str, priority: str) -> None:
    with st.container(border=True):
        status_badge("Priority", priority)
        st.text(skill)


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    st.title("Skill Intelligence")

    result = state.matching_result if state.is_match_current else None
    if result is None:
        empty_state(
            "Current match unavailable",
            "Add or update resume and job-description inputs on the Dashboard.",
        )
        return

    matched = [*result.mandatory_matches, *result.preferred_matches]
    missing = [
        *result.missing_mandatory_skills,
        *result.missing_preferred_skills,
    ]
    source_counts = Counter(
        evidence.source for match in matched for evidence in match.evidence
    )

    section_header("Match distribution", "Counts of recognized matched and missing skills.")
    st.info("Missing resume evidence does not necessarily mean missing ability.")
    left, right = st.columns(2)
    with left:
        st.echarts_chart(
            build_matched_missing_option(len(matched), len(missing)),
            height=340,
            key="skill_intelligence_match_chart",
            alt=(
                f"Matched versus missing recognized skills: {len(matched)} matched "
                f"and {len(missing)} missing."
            ),
        )
    with right:
        st.echarts_chart(
            build_evidence_source_option(source_counts),
            height=340,
            key="skill_intelligence_evidence_chart",
            alt=(
                f"Evidence source breakdown across {len(matched)} matched skills, "
                "grouped by resume section."
            ),
        )

    section_header("Matched skills", "Badges distinguish direct, project, and experience evidence.")
    if not matched:
        empty_state("No matched skills", "No recognized job skills have resume evidence.")
    for label, matches in (
        ("Mandatory matches", result.mandatory_matches),
        ("Preferred matches", result.preferred_matches),
    ):
        with st.expander(label):
            if not matches:
                empty_state("No matches in this group", "No skills matched in this category.")
            for match in matches:
                evidence_card(match)

    section_header("Missing skills")
    if not missing:
        empty_state("No missing skills", "Every recognized job skill has matching evidence.")
    for skill in result.missing_mandatory_skills:
        _missing_card(skill.skill, skill.priority)
    for skill in result.missing_preferred_skills:
        _missing_card(skill.skill, skill.priority)


main()
