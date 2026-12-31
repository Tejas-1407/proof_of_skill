"""Deterministic skill matching between candidate profiles and job descriptions."""

from __future__ import annotations

import re
from typing import Literal

from src.models.candidate import CandidateProfile
from src.models.job_description import JobDescription
from src.models.matching import MatchingResult, MissingSkill, SkillEvidence, SkillMatch

_MANDATORY_WEIGHT = 0.8
_PREFERRED_WEIGHT = 0.2

_SKILL_ALIASES = {
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
}


def _normalize_skill(skill: str) -> str:
    normalized = re.sub(r"\s+", " ", skill.strip()).casefold()
    return _SKILL_ALIASES.get(normalized, normalized)


def _skill_variants(skill: str) -> tuple[str, ...]:
    canonical = _normalize_skill(skill)
    aliases = tuple(alias for alias, target in _SKILL_ALIASES.items() if target == canonical)
    return (canonical, *aliases)


def _contains_skill(text: str, skill: str) -> str | None:
    """Return the actual skill spelling found in text, using token boundaries."""
    for variant in _skill_variants(skill):
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(variant)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def _evidence_for_skill(candidate: CandidateProfile, skill: str) -> list[SkillEvidence]:
    evidence: list[SkillEvidence] = []
    technical_pages = candidate.field_pages.get("technical_skills", [])

    for candidate_skill in candidate.technical_skills:
        if _normalize_skill(candidate_skill) == _normalize_skill(skill):
            evidence.append(
                SkillEvidence(
                    source="technical_skills",
                    text=candidate_skill,
                    source_pages=technical_pages.copy(),
                )
            )

    for project in candidate.projects:
        for technology in project.technologies:
            if _normalize_skill(technology) == _normalize_skill(skill):
                evidence.append(
                    SkillEvidence(
                        source="project_technology",
                        text=technology,
                        source_pages=project.source_pages.copy(),
                        project_name=project.name,
                    )
                )
        for description_line in project.description:
            found = _contains_skill(description_line, skill)
            if found:
                evidence.append(
                    SkillEvidence(
                        source="project_description",
                        text=description_line,
                        source_pages=project.source_pages.copy(),
                        project_name=project.name,
                    )
                )

    for experience in candidate.experience:
        for highlight in experience.highlights:
            found = _contains_skill(highlight, skill)
            if found:
                evidence.append(
                    SkillEvidence(
                        source="experience_highlight",
                        text=highlight,
                        source_pages=experience.source_pages.copy(),
                    )
                )

    return evidence


def _unique_job_skills(skills: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        cleaned = skill.strip()
        if not cleaned:
            continue
        key = _normalize_skill(cleaned)
        if key not in seen:
            unique.append(cleaned)
            seen.add(key)
    return unique


def _match_category(
    candidate: CandidateProfile,
    skills: list[str],
    priority: Literal["mandatory", "preferred"],
) -> tuple[list[SkillMatch], list[MissingSkill], float | None]:
    unique_skills = _unique_job_skills(skills)
    matches: list[SkillMatch] = []
    missing: list[MissingSkill] = []

    for skill in unique_skills:
        evidence = _evidence_for_skill(candidate, skill)
        if not evidence:
            missing.append(MissingSkill(skill=skill, priority=priority))
            continue

        explicit = any(item.source == "technical_skills" for item in evidence)
        project = any(item.source == "project_description" for item in evidence)
        experience = any(item.source == "experience_highlight" for item in evidence)
        matches.append(
            SkillMatch(
                required_skill=skill,
                matched_candidate_skill=evidence[0].text,
                explicit_technical_skill=explicit,
                project_evidence=project,
                experience_evidence=experience,
                evidence=evidence,
            )
        )

    if not unique_skills:
        return matches, missing, None
    return matches, missing, round(len(matches) / len(unique_skills) * 100, 2)


def match_candidate_to_job(
    candidate: CandidateProfile,
    job: JobDescription,
) -> MatchingResult:
    """Match job skills to candidate evidence and calculate transparent coverage.

    Skills are matched as complete normalized terms; no arbitrary substring or
    semantic similarity is used. The overall score uses fixed 80/20 mandatory/
    preferred weights, renormalized if one category has no listed skills.
    """
    mandatory_matches, missing_mandatory, mandatory_coverage = _match_category(
        candidate,
        job.mandatory_skills,
        "mandatory",
    )
    preferred_matches, missing_preferred, preferred_coverage = _match_category(
        candidate,
        job.preferred_skills,
        "preferred",
    )

    weighted_coverage: list[tuple[float, float]] = []
    if mandatory_coverage is not None:
        weighted_coverage.append((mandatory_coverage, _MANDATORY_WEIGHT))
    if preferred_coverage is not None:
        weighted_coverage.append((preferred_coverage, _PREFERRED_WEIGHT))
    overall_score = None
    if weighted_coverage:
        total_weight = sum(weight for _, weight in weighted_coverage)
        overall_score = round(
            sum(coverage * weight for coverage, weight in weighted_coverage) / total_weight,
            2,
        )

    return MatchingResult(
        mandatory_matches=mandatory_matches,
        preferred_matches=preferred_matches,
        missing_mandatory_skills=missing_mandatory,
        missing_preferred_skills=missing_preferred,
        mandatory_coverage=mandatory_coverage,
        preferred_coverage=preferred_coverage,
        overall_score=overall_score,
        mandatory_weight=_MANDATORY_WEIGHT,
        preferred_weight=_PREFERRED_WEIGHT,
    )
