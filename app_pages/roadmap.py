"""Three-tier deterministic queue for preparing job-skill evidence."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from app_pages.state import ASSISTANT_FOCUS_SKILL_KEY
from src.models.agent import AgentState
from src.models.matching import MissingSkill, SkillMatch
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import empty_state, page_header, section_header, skill_tag
from src.ui.roadmap import (
    classify_gap_tiers,
    existing_experience_action,
    skill_practice_idea,
)


def _render_tier(
    *,
    number: int,
    title: str,
    description: str,
    reason: str,
    items: Sequence[MissingSkill | tuple[SkillMatch, str]],
) -> None:
    section_header(title, description)
    if not items:
        st.caption("No skills currently fall in this tier.")
        return

    for item in items:
        if isinstance(item, tuple):
            match, priority = item
            skill = match.required_skill
        else:
            skill = item.skill
            priority = item.priority
        with st.container(border=True):
            skill_tag(skill)
            skill_tag(priority.title(), tone=priority)
            st.caption(reason)
            if number == 2:
                st.caption("Existing experience, if applicable")
                st.write(existing_experience_action(skill))
            st.caption("Suggested practice")
            st.write(skill_practice_idea(skill))
            if st.button(
                f"Discuss {skill} with the assistant",
                key=f"roadmap_tier_{number}_{priority}_{skill}",
            ):
                st.session_state[ASSISTANT_FOCUS_SKILL_KEY] = skill
                st.switch_page("app_pages/assistant.py")


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    page_header(
        "Preparation Roadmap",
        "A deterministic queue for deciding what evidence to strengthen next.",
    )

    result = state.matching_result if state.is_match_current else None
    if result is None:
        empty_state(
            "No current skill gaps",
            "Run resume and job-description analysis from the Dashboard first.",
        )
    else:
        tiers = classify_gap_tiers(result)
        if not any(tiers):
            empty_state(
                "No recognized gaps",
                "No missing or listed-only target skills were found in the current match.",
            )
        else:
            tier_one, tier_two, tier_three = tiers
            _render_tier(
                number=1,
                title="Tier 1 · Missing mandatory requirements",
                description=(
                    "Start with required skills that have no recognized resume evidence."
                ),
                reason=(
                    "This mandatory requirement has no matching evidence in the current "
                    "resume."
                ),
                items=tier_one,
            )
            _render_tier(
                number=2,
                title="Tier 2 · Listed skills without examples",
                description=(
                    "These skills are listed in the resume but are not linked to project "
                    "or experience evidence."
                ),
                reason=(
                    "The skill is listed, but no project or experience evidence is "
                    "currently linked to it."
                ),
                items=tier_two,
            )
            _render_tier(
                number=3,
                title="Tier 3 · Missing preferred requirements",
                description=(
                    "Consider preferred skills after addressing mandatory requirements."
                ),
                reason=(
                    "This preferred requirement has no matching evidence in the current "
                    "resume."
                ),
                items=tier_three,
            )

    section_header("Future capabilities")
    st.info(
        "Personalized learning plans and interview-question generation are planned, "
        "not implemented. No progress or proficiency is tracked."
    )


main()
