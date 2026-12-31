"""Pure helpers for deterministic preparation-roadmap presentation."""

from __future__ import annotations

from src.models.matching import MatchingResult, MissingSkill, SkillMatch

_PRACTICE_IDEAS = {
    "django": (
        "Build a small Django application using models, views, URL routing, and "
        "database integration."
    ),
    "sql": "Practice queries, filtering, joins, and CRUD operations using a database.",
    "rest": (
        "Build or integrate a REST API and document its endpoints, HTTP methods, "
        "and request/response handling."
    ),
    "rest api": (
        "Build or integrate a REST API and document its endpoints, HTTP methods, "
        "and request/response handling."
    ),
}


def classify_gap_tiers(
    result: MatchingResult,
) -> tuple[
    list[MissingSkill],
    list[tuple[SkillMatch, str]],
    list[MissingSkill],
]:
    """Group current job skills into required, listed-only, and preferred gaps."""
    listed_without_examples = [
        (match, "mandatory")
        for match in result.mandatory_matches
        if match.explicit_technical_skill
        and not match.project_evidence
        and not match.experience_evidence
    ] + [
        (match, "preferred")
        for match in result.preferred_matches
        if match.explicit_technical_skill
        and not match.project_evidence
        and not match.experience_evidence
    ]
    return (
        list(result.missing_mandatory_skills),
        listed_without_examples,
        list(result.missing_preferred_skills),
    )


def skill_practice_idea(skill: str) -> str:
    """Return a deterministic practice suggestion without implying prior ability."""
    normalized = " ".join(skill.casefold().split())
    return _PRACTICE_IDEAS.get(
        normalized,
        f"Complete a small hands-on task using {skill}, then note the steps and "
        "result.",
    )


def existing_experience_action(skill: str) -> str:
    """Suggest documenting actual experience only when such experience exists."""
    return (
        f"If you have used {skill}, describe a specific project or work example and "
        "what you did. Add it only if accurate."
    )
