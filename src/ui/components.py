"""Reusable Streamlit presentation components."""

from __future__ import annotations

import re

import streamlit as st

from src.models.agent import AgentState
from src.models.matching import SkillMatch
from src.ui.tokens import SKILL_TAG_COLORS, STATUS_BADGE_COLORS

_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*")


def section_header(title: str, description: str | None = None) -> None:
    """Render a consistent heading and optional supporting description."""
    st.subheader(title)
    if description:
        st.caption(description)


def page_header(title: str, description: str | None = None) -> None:
    """Render a consistent page-level heading and optional context."""
    st.title(title)
    if description:
        st.caption(description)


def status_badge(label: str, status: str) -> None:
    """Render an accessible, color-coded status label."""
    normalized_status = status.strip().casefold()
    color = STATUS_BADGE_COLORS.get(normalized_status)
    if color is None:
        raise ValueError(f"Unsupported status for badge: {status!r}.")
    display_status = status.replace("_", " ").title()
    st.badge(f"{label}: {display_status}", color=color)


def skill_tag(label: str, *, tone: str = "neutral") -> None:
    """Render a compact skill label with a semantic, non-color-only text label."""
    color = SKILL_TAG_COLORS.get(tone)
    if color is None:
        raise ValueError(f"Unsupported skill tag tone: {tone!r}.")
    st.badge(label, color=color)


def clean_display_title(title: str | None) -> str:
    """Remove common Markdown title decoration without changing stored source data."""
    cleaned = _MARKDOWN_HEADING_RE.sub("", title or "").strip()
    for marker in ("**", "__", "~~", "`"):
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


def kpi_card(
    label: str,
    value: str | int | float | None,
    *,
    help_text: str | None = None,
) -> None:
    """Render a bordered metric card with a consistent label and value."""
    st.metric(
        label=label,
        value="Not available" if value is None else value,
        help=help_text,
        border=True,
    )


def evidence_card(match: SkillMatch) -> None:
    """Render one matched skill and its supporting evidence in a bordered card."""
    with st.container(border=True):
        st.caption("Required skill")
        st.text(match.required_skill)
        st.caption(f"Matched candidate term: {match.matched_candidate_skill}")
        if match.explicit_technical_skill:
            status_badge("Evidence type", "explicit")
        if match.project_evidence:
            status_badge("Evidence type", "project-derived")
        if match.experience_evidence:
            status_badge("Evidence type", "experience-derived")
        if not (
            match.explicit_technical_skill
            or match.project_evidence
            or match.experience_evidence
        ):
            status_badge("Evidence type", "contextual")

        if not match.evidence:
            st.caption("No evidence details are available.")
            return

        for evidence in match.evidence:
            source = evidence.source.replace("_", " ").title()
            pages = ", ".join(str(page) for page in evidence.source_pages) or "not recorded"
            st.caption(f"{source} · source page(s): {pages}")
            st.write(evidence.text)


def empty_state(title: str, message: str) -> None:
    """Render an accessible prompt when a section has no data."""
    st.info(f"**{title}**\n\n{message}")


def render_sidebar_context(state: AgentState, current_page: str) -> None:
    """Render session context and a route/data-aware four-stage journey."""
    if current_page == "Resume Analysis":
        active_stage = "Resume"
    elif current_page == "Job Analysis":
        active_stage = "Job"
    elif current_page == "Skill Intelligence":
        active_stage = "Evidence"
    elif current_page in {"AI Career Assistant", "Preparation Roadmap"}:
        active_stage = "Prepare"
    elif state.candidate is None:
        active_stage = "Resume"
    elif state.job is None:
        active_stage = "Job"
    elif not state.is_match_current:
        active_stage = "Evidence"
    else:
        active_stage = "Prepare"

    role = clean_display_title(state.job.job_title) if state.job else "Not set"
    match_status = (
        "Current"
        if state.is_match_current
        else "Stale"
        if state.matching_result is not None
        else "Not available"
    )
    journey = " → ".join(
        f"**{stage}**" if stage == active_stage else stage
        for stage in ("Resume", "Job", "Evidence", "Prepare")
    )

    with st.sidebar:
        st.markdown("#### Your career context")
        st.caption(f"Resume: {'Loaded' if state.candidate is not None else 'Not loaded'}")
        st.caption("Target role")
        st.text(role)
        st.caption(f"Match: {match_status}")
        st.markdown("**Journey**")
        st.markdown(journey)
