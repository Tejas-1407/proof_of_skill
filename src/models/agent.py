"""Pydantic models for Proof-of-Skill agent state and conversational responses."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models.candidate import CandidateProfile
from src.models.job_description import JobDescription
from src.models.matching import MatchingResult, SkillEvidence
from src.models.tool_call import ToolCall


class ResumeParseSummary(BaseModel):
    """JSON-serializable summary of PDF resume parsing output.

    Decouples persistent agent state from the dataclass returned by
    :func:`src.parsers.resume_parser.parse_resume`.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    filename: str
    total_pages: int = Field(ge=0)
    extraction_status: Literal["success", "partial", "empty", "scanned"]
    message: str | None = None
    failed_pages: dict[int, str] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """Single message in the agent conversation history."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_name: str | None = None
    tool_call_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ToolExecutionRecord(BaseModel):
    """Audit record for one deterministic tool invocation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    error_type: str | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


class AgentState(BaseModel):
    """Structured state for a single Proof-of-Skill coaching session.

    Version counters track changes to ``candidate`` and ``job`` so stale
    ``matching_result`` values can never be treated as current.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    resume_summary: ResumeParseSummary | None = None
    candidate: CandidateProfile | None = None
    candidate_version: int = Field(default=0, ge=0)

    job: JobDescription | None = None
    job_version: int = Field(default=0, ge=0)

    matching_result: MatchingResult | None = None
    matched_candidate_version: int | None = None
    matched_job_version: int | None = None

    messages: list[ChatMessage] = Field(default_factory=list)
    tool_history: list[ToolExecutionRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_match_current(self) -> bool:
        """Return True only when matching_result aligns with current inputs."""
        return (
            self.candidate is not None
            and self.job is not None
            and self.matching_result is not None
            and self.matched_candidate_version == self.candidate_version
            and self.matched_job_version == self.job_version
        )

    def _invalidate_match(self) -> None:
        self.matching_result = None
        self.matched_candidate_version = None
        self.matched_job_version = None

    def set_candidate(
        self,
        candidate: CandidateProfile,
        resume_summary: ResumeParseSummary | None = None,
    ) -> None:
        """Store a new candidate profile, bump its version, and invalidate matches."""
        self.candidate = candidate
        if resume_summary is not None:
            self.resume_summary = resume_summary
        self.candidate_version += 1
        self._invalidate_match()

    def clear_candidate(
        self,
        resume_summary: ResumeParseSummary | None = None,
    ) -> None:
        """Deactivate the current candidate, store latest summary, and invalidate matches."""
        if self.candidate is not None:
            self.candidate = None
            self.candidate_version += 1
        self.resume_summary = resume_summary
        self._invalidate_match()

    def invalidate_match(self) -> None:
        """Clear any current matching result and its version bindings."""
        self._invalidate_match()

    def set_job(self, job: JobDescription) -> None:
        """Store a new job description, bump its version, and invalidate matches."""
        self.job = job
        self.job_version += 1
        self._invalidate_match()

    def set_matching_result(self, result: MatchingResult) -> None:
        """Record a matching result bound to the current candidate and job versions."""
        if self.candidate is None or self.job is None:
            raise ValueError("Cannot record matching_result without both candidate and job loaded.")
        self.matching_result = result
        self.matched_candidate_version = self.candidate_version
        self.matched_job_version = self.job_version


class AgentResponse(BaseModel):
    """Structured response returned by an agent turn."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: str
    used_llm: bool
    provider: str | None = None
    citations: list[SkillEvidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    tool_calls: list[ToolExecutionRecord] = Field(default_factory=list)
    state: AgentState
