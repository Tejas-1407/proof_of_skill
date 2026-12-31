"""Streamlit-free application workflows for the Proof-of-Skill UI."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agents.llm_provider import LLMConfigurationError, LLMProvider
from src.agents.orchestrator import CareerOrchestrator
from src.models.agent import AgentResponse, AgentState
from src.tools.career_tools import ToolRegistry, ToolResult, create_default_tool_registry

AGENT_STATE_KEY = "agent_state"
TOOL_REGISTRY_KEY = "tool_registry"
UPLOAD_FINGERPRINT_KEY = "upload_fingerprint"
PROCESSED_JOB_TEXT_KEY = "processed_job_text"


@dataclass(frozen=True)
class InputProcessingResult:
    """Results from applying changed resume and job-description inputs."""

    upload_fingerprint: str | None
    job_text: str
    inputs_changed: bool
    resume_result: ToolResult | None = None
    job_result: ToolResult | None = None
    matching_result: ToolResult | None = None


def initialize_session_state(session_state: MutableMapping[str, Any]) -> None:
    """Initialize the application-owned Streamlit session values once."""
    if AGENT_STATE_KEY not in session_state:
        session_state[AGENT_STATE_KEY] = AgentState()
    if TOOL_REGISTRY_KEY not in session_state:
        session_state[TOOL_REGISTRY_KEY] = create_default_tool_registry()
    if UPLOAD_FINGERPRINT_KEY not in session_state:
        session_state[UPLOAD_FINGERPRINT_KEY] = None
    if PROCESSED_JOB_TEXT_KEY not in session_state:
        session_state[PROCESSED_JOB_TEXT_KEY] = ""


def _safe_filename(filename: str | None) -> str:
    basename = Path(filename or "").name
    return basename or "resume.pdf"


def _upload_fingerprint(upload_bytes: bytes | None, filename: str | None) -> str | None:
    if upload_bytes is None:
        return None
    digest = hashlib.sha256()
    digest.update(_safe_filename(filename).encode("utf-8"))
    digest.update(b"\0")
    digest.update(upload_bytes)
    return digest.hexdigest()


def _clear_job(state: AgentState) -> None:
    if state.job is not None:
        state.job = None
        state.job_version += 1
    state.invalidate_match()


def _process_resume_upload(
    upload_bytes: bytes,
    state: AgentState,
    registry: ToolRegistry,
) -> ToolResult:
    temporary_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            temporary_file.write(upload_bytes)
            temporary_file.flush()
        return registry.execute(
            "analyze_resume",
            {"file_path": str(temporary_path)},
            state,
        )
    finally:
        temporary_path.unlink(missing_ok=True)


def process_application_inputs(
    *,
    upload_bytes: bytes | None,
    upload_filename: str | None,
    job_text: str,
    previous_upload_fingerprint: str | None,
    previous_job_text: str,
    state: AgentState,
    registry: ToolRegistry,
) -> InputProcessingResult:
    """Apply changed inputs and recompute only the deterministic results needed.

    Resume and job parsing, as well as skill matching, are dispatched through the
    existing ``ToolRegistry``. Input changes clear prior assistant messages and
    invalidate any result that could refer to an older resume or job.
    """
    if upload_bytes is not None and not isinstance(upload_bytes, bytes):
        raise TypeError("upload_bytes must be bytes or None.")
    if not isinstance(job_text, str):
        raise TypeError("job_text must be a string.")

    fingerprint = _upload_fingerprint(upload_bytes, upload_filename)
    resume_changed = fingerprint != previous_upload_fingerprint or (
        fingerprint is None and state.candidate is not None
    )
    job_changed = job_text != previous_job_text or (
        not job_text.strip() and state.job is not None
    )
    inputs_changed = resume_changed or job_changed

    if inputs_changed:
        state.messages.clear()
        state.warnings.clear()

    resume_result: ToolResult | None = None
    job_result: ToolResult | None = None
    matching_result: ToolResult | None = None

    if resume_changed:
        state.clear_candidate()
        if upload_bytes is not None:
            resume_result = _process_resume_upload(upload_bytes, state, registry)
            display_filename = _safe_filename(upload_filename)
            if state.resume_summary is not None:
                state.resume_summary = state.resume_summary.model_copy(
                    update={"filename": display_filename}
                )
            if state.candidate is not None:
                state.candidate = state.candidate.model_copy(
                    update={"source_filename": display_filename}
                )

    if job_changed:
        _clear_job(state)
        if job_text.strip():
            job_result = registry.execute(
                "analyze_job_description",
                {"text": job_text},
                state,
            )
            state.warnings.extend(job_result.warnings)
            if not job_result.ok and job_result.error:
                state.warnings.append(job_result.error)

    if state.candidate is not None and state.job is not None and not state.is_match_current:
        matching_result = registry.execute("match_skills", {}, state)
        state.warnings.extend(matching_result.warnings)
        if not matching_result.ok and matching_result.error:
            state.warnings.append(matching_result.error)

    return InputProcessingResult(
        upload_fingerprint=fingerprint,
        job_text=job_text,
        inputs_changed=inputs_changed,
        resume_result=resume_result,
        job_result=job_result,
        matching_result=matching_result,
    )


def generate_match_explanation(
    *,
    user_message: str,
    state: AgentState,
    registry: ToolRegistry,
    provider: LLMProvider | None = None,
) -> AgentResponse | None:
    """Generate an optional explanation, or return None if Gemini is unconfigured."""
    if provider is None:
        from dotenv import load_dotenv
        from src.agents.gemini_provider import GeminiProvider

        load_dotenv()
        try:
            provider = GeminiProvider()
        except LLMConfigurationError:
            return None
    orchestrator = CareerOrchestrator(
        provider,
        registry,
        allowed_tools=[],
    )
    return orchestrator.run_turn(user_message, state)
