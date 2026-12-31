"""Pydantic result models for deterministic candidate-to-job matching."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SkillEvidence(BaseModel):
    """Observed candidate data that supports a skill match."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source: Literal[
        "technical_skills",
        "project_technology",
        "project_description",
        "experience_highlight",
    ]
    text: str
    source_pages: list[int] = Field(default_factory=list)
    project_name: str | None = None


class SkillMatch(BaseModel):
    """A job skill found in one or more candidate profile fields."""

    model_config = ConfigDict(str_strip_whitespace=True)

    required_skill: str
    matched_candidate_skill: str
    explicit_technical_skill: bool = False
    project_evidence: bool = False
    experience_evidence: bool = False
    evidence: list[SkillEvidence] = Field(default_factory=list)


class MissingSkill(BaseModel):
    """A job skill with no matching evidence in the candidate profile."""

    model_config = ConfigDict(str_strip_whitespace=True)

    skill: str
    priority: Literal["mandatory", "preferred"]


class MatchingResult(BaseModel):
    """Skill coverage and evidence for one candidate/job pair.

    Coverage and overall scores are percentages in the range 0-100. The
    overall score uses 80% mandatory and 20% preferred weights, renormalized
    over categories that contain at least one skill. It is not a hiring
    probability. Scores are ``None`` when the job contains no skills to assess.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    mandatory_matches: list[SkillMatch] = Field(default_factory=list)
    preferred_matches: list[SkillMatch] = Field(default_factory=list)
    missing_mandatory_skills: list[MissingSkill] = Field(default_factory=list)
    missing_preferred_skills: list[MissingSkill] = Field(default_factory=list)
    mandatory_coverage: float | None = None
    preferred_coverage: float | None = None
    overall_score: float | None = None
    mandatory_weight: float = 0.8
    preferred_weight: float = 0.2
