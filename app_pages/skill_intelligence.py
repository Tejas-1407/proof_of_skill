"""Filterable, candidate-facing view of job-skill evidence."""

from __future__ import annotations

import streamlit as st

from src.models.agent import AgentState
from src.models.matching import MissingSkill, SkillMatch
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import empty_state, page_header, section_header, skill_tag

_EVIDENCE_LABELS = {
    "technical_skills": "Listed in resume",
    "project_technology": "Listed under project technologies",
    "project_description": "Project evidence",
    "experience_highlight": "Experience evidence",
}


def _show_match(match: SkillMatch, priority: str) -> None:
    with st.container(border=True):
        skill_tag(match.required_skill)
        skill_tag(priority.title(), tone=priority)

        evidence_labels: list[str] = []
        if match.explicit_technical_skill:
            evidence_labels.append("Listed in resume")
        if match.project_evidence:
            evidence_labels.append("Project evidence")
        if match.experience_evidence:
            evidence_labels.append("Experience evidence")
        if any(item.source == "project_technology" for item in match.evidence):
            evidence_labels.append("Listed under project technologies")
        if evidence_labels:
            st.caption(" · ".join(evidence_labels))
        else:
            st.caption("Related resume evidence found")

        if match.evidence:
            with st.expander("View resume evidence"):
                for evidence in match.evidence:
                    st.caption(_EVIDENCE_LABELS[evidence.source])
                    if evidence.project_name:
                        st.caption(f"Project: {evidence.project_name}")
                    pages = ", ".join(str(page) for page in evidence.source_pages)
                    if pages:
                        st.caption(f"Resume page(s): {pages}")
                    st.write(evidence.text)


def _show_missing(skill: MissingSkill) -> None:
    with st.container(border=True):
        skill_tag(skill.skill)
        skill_tag(skill.priority.title(), tone=skill.priority)
        st.caption("No matching evidence was found in the current resume.")


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    page_header(
        "Skill Intelligence",
        "Explore how the current resume relates to the target role.",
    )

    result = state.matching_result if state.is_match_current else None
    if result is None:
        empty_state(
            "Current match unavailable",
            "Add or update resume and job-description inputs on the Dashboard.",
        )
        return

    matched = [
        (match, "mandatory") for match in result.mandatory_matches
    ] + [(match, "preferred") for match in result.preferred_matches]
    missing = [
        *result.missing_mandatory_skills,
        *result.missing_preferred_skills,
    ]

    kpis = st.columns(3)
    with kpis[0]:
        st.metric(
            "Skill coverage",
            "Not available"
            if result.overall_score is None
            else f"{result.overall_score:.1f}%",
            help="A measure of recognized skill coverage, not proficiency or hiring probability.",
            border=True,
        )
    with kpis[1]:
        st.metric(
            "Skills mentioned",
            len(matched),
            help="Target skills with a resume mention or supporting example.",
            border=True,
        )
    with kpis[2]:
        st.metric(
            "Skills without evidence",
            len(missing),
            help="No matching evidence was found in the current resume.",
            border=True,
        )

    st.info(
        "Evidence matching is not a measure of proficiency. Missing resume evidence "
        "does not necessarily mean missing ability."
    )

    section_header("Explore skills")
    status_col, priority_col, listed_col = st.columns([1, 1, 1.4])
    with status_col:
        status_filter = st.segmented_control(
            "Evidence status",
            options=["All", "Matched", "Missing"],
            default="All",
            key="skill_filter_status",
        )
    with priority_col:
        priority_filter = st.segmented_control(
            "Requirement",
            options=["All", "Mandatory", "Preferred"],
            default="All",
            key="skill_filter_priority",
        )
    with listed_col:
        listed_only = st.checkbox(
            "Listed in resume, without project or experience evidence",
            key="skill_filter_listed_only",
        )

    show_matched = status_filter != "Missing"
    show_missing = status_filter != "Matched" and not listed_only
    selected_matched = [
        (match, priority)
        for match, priority in matched
        if (priority_filter == "All" or priority.title() == priority_filter)
        and (
            not listed_only
            or (
                match.explicit_technical_skill
                and not match.project_evidence
                and not match.experience_evidence
            )
        )
    ]
    selected_missing = [
        skill
        for skill in missing
        if priority_filter == "All" or skill.priority.title() == priority_filter
    ]

    has_visible_skills = (show_matched and selected_matched) or (
        show_missing and selected_missing
    )
    if not has_visible_skills:
        empty_state(
            "No skills match these filters",
            "Try a different evidence status or requirement filter.",
        )
        return

    if show_matched and selected_matched:
        section_header("Skills mentioned in the resume")
        for match, priority in selected_matched:
            _show_match(match, priority)

    if show_missing and selected_missing:
        section_header("Skills without matching evidence")
        for skill in selected_missing:
            _show_missing(skill)


main()
