"""Pydantic models for structured job description information."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class JobDescription(BaseModel):
    """Structured information extracted from a plain-text job description."""

    model_config = ConfigDict(str_strip_whitespace=True)

    job_title: str | None = None
    company: str | None = None
    mandatory_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    qualifications: list[str] = Field(default_factory=list)
    raw_text: str
