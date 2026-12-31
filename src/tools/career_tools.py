"""Validated tool wrappers and registry over existing Proof-of-Skill modules."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.models.agent import AgentState, ResumeParseSummary, ToolExecutionRecord
from src.parsers.information_extractor import extract_candidate_info
from src.parsers.job_description_parser import parse_job_description
from src.parsers.resume_parser import (
    ExtractionStatus,
    ParsedResume,
    ResumeParserError,
    parse_resume,
)
from src.services.skill_matcher import match_candidate_to_job

_RESUME_ERRORS: tuple[type[Exception], ...] = (
    FileNotFoundError,
    ValueError,
    PermissionError,
    ResumeParserError,
)


class ToolResult(BaseModel):
    """Uniform result envelope returned by every registered career tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ok: bool
    tool_name: str
    data: dict[str, Any] | None = None
    error_type: str | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ToolSpec(BaseModel):
    """Provider-independent schema description for a registered tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str
    description: str
    parameters_schema: dict[str, Any]


class AnalyzeResumeInput(BaseModel):
    """Validated input for the ``analyze_resume`` tool."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    file_path: str = Field(..., min_length=1, description="Path to a local PDF resume file.")


class AnalyzeJobInput(BaseModel):
    """Validated input for the ``analyze_job_description`` tool."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    text: str = Field(..., min_length=1, description="Plain-text job description content.")


class MatchSkillsInput(BaseModel):
    """Empty strict input for ``match_skills`` (reads context from AgentState only)."""

    model_config = ConfigDict(extra="forbid", strict=True)


def _to_resume_summary(parsed: ParsedResume) -> ResumeParseSummary:
    return ResumeParseSummary(
        filename=parsed.filename,
        total_pages=parsed.total_pages,
        extraction_status=parsed.extraction_status.value,
        message=parsed.message,
        failed_pages=dict(parsed.failed_pages),
    )


def _handle_analyze_resume(args: AnalyzeResumeInput, state: AgentState) -> ToolResult:
    """Parse a PDF resume and update active candidate state."""
    tool_name = "analyze_resume"
    try:
        parsed = parse_resume(args.file_path)
    except _RESUME_ERRORS as exc:
        state.clear_candidate(resume_summary=None)
        warning = f"Resume analysis failed ({type(exc).__name__}): {exc}"
        state.warnings.append(warning)
        return ToolResult(
            ok=False,
            tool_name=tool_name,
            error_type=type(exc).__name__,
            error=str(exc),
            warnings=[warning],
        )

    summary = _to_resume_summary(parsed)

    if parsed.extraction_status is ExtractionStatus.EMPTY:
        message = parsed.message or "PDF contains no extractable text."
        state.clear_candidate(resume_summary=summary)
        state.warnings.append(message)
        return ToolResult(
            ok=False,
            tool_name=tool_name,
            data={"resume_summary": summary.model_dump(), "candidate": None},
            error_type="EmptyPDF",
            error=message,
            warnings=[message],
        )

    if parsed.extraction_status is ExtractionStatus.SCANNED:
        message = (
            parsed.message
            or "PDF appears to be scanned or image-based. OCR is not implemented."
        )
        state.clear_candidate(resume_summary=summary)
        state.warnings.append(message)
        return ToolResult(
            ok=False,
            tool_name=tool_name,
            data={"resume_summary": summary.model_dump(), "candidate": None},
            error_type="ScannedPDF",
            error=message,
            warnings=[message],
        )

    warnings: list[str] = []
    if parsed.extraction_status is ExtractionStatus.PARTIAL:
        if parsed.message:
            warnings.append(parsed.message)
        if parsed.failed_pages:
            details = "; ".join(
                f"page {page_num}: {err}" for page_num, err in sorted(parsed.failed_pages.items())
            )
            warnings.append(f"Failed page details: {details}")

    profile = extract_candidate_info(parsed)
    state.set_candidate(profile, summary)
    state.warnings.extend(warnings)

    return ToolResult(
        ok=True,
        tool_name=tool_name,
        data={
            "resume_summary": summary.model_dump(),
            "candidate": profile.model_dump(),
        },
        warnings=warnings,
    )


def _handle_analyze_job_description(args: AnalyzeJobInput, state: AgentState) -> ToolResult:
    """Parse a plain-text job description and store it in AgentState."""
    tool_name = "analyze_job_description"
    job = parse_job_description(args.text)
    state.set_job(job)

    warnings: list[str] = []
    if not job.mandatory_skills and not job.preferred_skills:
        warnings.append(
            "No recognizable technical skills were extracted from the job description."
        )

    return ToolResult(
        ok=True,
        tool_name=tool_name,
        data={"job": job.model_dump()},
        warnings=warnings,
    )


def _handle_match_skills(_args: MatchSkillsInput, state: AgentState) -> ToolResult:
    """Match the currently loaded CandidateProfile against the loaded JobDescription."""
    tool_name = "match_skills"
    if state.candidate is None:
        return ToolResult(
            ok=False,
            tool_name=tool_name,
            error_type="MissingContextError",
            error="Cannot match skills: no candidate profile is loaded in state.",
        )

    if state.job is None:
        return ToolResult(
            ok=False,
            tool_name=tool_name,
            error_type="MissingContextError",
            error="Cannot match skills: no job description is loaded in state.",
        )

    result = match_candidate_to_job(state.candidate, state.job)
    state.set_matching_result(result)

    warnings: list[str] = []
    if result.overall_score is None:
        warnings.append(
            "Job description contains no recognizable skills; match scores are unavailable."
        )
    if state.resume_summary is not None and state.resume_summary.extraction_status == "partial":
        warnings.append(
            "Matching was computed from a partially extracted resume; "
            "evidence from unread or image-only pages may be missing."
        )

    return ToolResult(
        ok=True,
        tool_name=tool_name,
        data={"matching_result": result.model_dump()},
        warnings=warnings,
    )


@dataclass(frozen=True)
class _RegisteredTool:
    spec: ToolSpec
    input_model: type[BaseModel]
    handler: Callable[[Any, AgentState], ToolResult]


class ToolRegistry:
    """Lightweight registry that validates arguments and dispatches career tools."""

    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        handler: Callable[[Any, AgentState], ToolResult],
    ) -> None:
        """Register a tool under a unique name."""
        if name in self._tools:
            raise ValueError(f"Tool already registered: '{name}'")
        spec = ToolSpec(
            name=name,
            description=description,
            parameters_schema=input_model.model_json_schema(),
        )
        self._tools[name] = _RegisteredTool(
            spec=spec,
            input_model=input_model,
            handler=handler,
        )

    def list_specs(self) -> list[ToolSpec]:
        """Return schemas for all registered tools."""
        return [entry.spec for entry in self._tools.values()]

    def get_spec(self, name: str) -> ToolSpec | None:
        """Return the schema for a named tool, or ``None`` if unregistered."""
        entry = self._tools.get(name)
        return entry.spec if entry is not None else None

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        state: AgentState,
    ) -> ToolResult:
        """Validate arguments, invoke the tool handler, and record the audit entry.

        Expected tool and validation failures are returned as ``ToolResult(ok=False)``.
        Unexpected programming exceptions raised by handlers propagate unmodified.
        """
        raw_args = dict(arguments) if isinstance(arguments, Mapping) else {}
        entry = self._tools.get(tool_name)

        if entry is None:
            result = ToolResult(
                ok=False,
                tool_name=tool_name,
                error_type="UnknownToolError",
                error=f"Unknown tool: '{tool_name}'.",
            )
            self._record(state, raw_args, result)
            return result

        if arguments is not None and not isinstance(arguments, Mapping):
            result = ToolResult(
                ok=False,
                tool_name=tool_name,
                error_type="ValidationError",
                error="Tool arguments must be a mapping/object.",
            )
            self._record(state, raw_args, result)
            return result

        try:
            validated_args = entry.input_model.model_validate(raw_args)
        except ValidationError as exc:
            result = ToolResult(
                ok=False,
                tool_name=tool_name,
                error_type="ValidationError",
                error=str(exc),
            )
            self._record(state, raw_args, result)
            return result

        result = entry.handler(validated_args, state)
        self._record(state, raw_args, result)
        return result

    @staticmethod
    def _record(state: AgentState, arguments: dict[str, Any], result: ToolResult) -> None:
        state.tool_history.append(
            ToolExecutionRecord(
                tool_name=result.tool_name,
                arguments=arguments,
                ok=result.ok,
                error_type=result.error_type,
                error=result.error,
                warnings=list(result.warnings),
            )
        )


def create_default_tool_registry() -> ToolRegistry:
    """Create a ToolRegistry pre-populated with Proof-of-Skill's core tools."""
    registry = ToolRegistry()
    registry.register(
        name="analyze_resume",
        description=(
            "Parse a local PDF resume and extract a structured CandidateProfile "
            "with page provenance."
        ),
        input_model=AnalyzeResumeInput,
        handler=_handle_analyze_resume,
    )
    registry.register(
        name="analyze_job_description",
        description="Parse a plain-text job description into structured skill requirements.",
        input_model=AnalyzeJobInput,
        handler=_handle_analyze_job_description,
    )
    registry.register(
        name="match_skills",
        description=(
            "Deterministically match the loaded CandidateProfile against the loaded "
            "JobDescription and record evidence-backed skill coverage."
        ),
        input_model=MatchSkillsInput,
        handler=_handle_match_skills,
    )
    return registry
