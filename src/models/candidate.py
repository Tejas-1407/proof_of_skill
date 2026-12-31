"""Pydantic models for structured candidate information extracted from resumes."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EducationEntry(BaseModel):
    """Structured education record extracted from a resume."""

    model_config = ConfigDict(str_strip_whitespace=True)

    institution: str | None = None
    degree: str | None = None
    dates: str | None = None
    details: list[str] = Field(default_factory=list)
    raw_text: str
    source_pages: list[int] = Field(default_factory=list)


class ExperienceEntry(BaseModel):
    """Structured work or internship experience record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str | None = None
    company: str | None = None
    dates: str | None = None
    highlights: list[str] = Field(default_factory=list)
    raw_text: str
    source_pages: list[int] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    """Structured technical project record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = None
    category: str | None = None
    project_type: str | None = None
    status: str | None = None
    technologies: list[str] = Field(default_factory=list)
    url: str | None = None
    description: list[str] = Field(default_factory=list)
    raw_text: str
    source_pages: list[int] = Field(default_factory=list)


class CertificationEntry(BaseModel):
    """Structured certification or license record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str
    issuer: str | None = None
    date: str | None = None
    source_pages: list[int] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    """Structured candidate profile extracted deterministically from a resume.

    Missing scalar values remain ``None`` and missing collections remain empty
    lists. ``field_pages`` maps populated field names to sorted 1-indexed
    source page numbers where those values were observed.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    source_filename: str | None = None
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    linkedin: str | None = None
    github: str | None = None
    technical_skills: list[str] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    field_pages: dict[str, list[int]] = Field(default_factory=dict)
