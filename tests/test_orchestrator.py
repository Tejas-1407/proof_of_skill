"""Offline unit tests for CareerOrchestrator using MockLLMProvider."""

from __future__ import annotations

import json
import unittest
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.agents.gemini_provider import _build_contents_and_system_instruction
from src.agents.llm_provider import LLMAPIError, LLMConfigurationError
from src.agents.mock_provider import MockLLMProvider
from src.agents.orchestrator import (
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_TOOL_ROUNDS,
    MAX_ERROR_CHARS,
    MAX_OBSERVATION_CHARS,
    MAX_WARNING_CHARS,
    MAX_WARNINGS_COUNT,
    CareerOrchestrator,
)
from src.models.agent import (
    AgentState,
    ChatMessage,
    ResumeParseSummary,
    ToolExecutionRecord,
)
from src.models.candidate import CandidateProfile, ExperienceEntry, ProjectEntry
from src.models.job_description import JobDescription
from src.models.llm import LLMRequest, LLMResponse, LLMToolCall
from src.models.tool_call import ToolCall
from src.tools.career_tools import ToolRegistry, ToolResult, create_default_tool_registry


class _FailingProvider:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def generate(self, _request: LLMRequest) -> LLMResponse:
        raise self._exc


class _EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _sample_candidate() -> CandidateProfile:
    return CandidateProfile(
        source_filename="/private/home/user/maya_resume.pdf",
        name="Maya Lin",
        email="maya.lin@example.com",
        phone="+1-555-0199",
        linkedin="https://linkedin.com/in/maya-lin",
        github="https://github.com/mayalin",
        technical_skills=["Python", "SQL"],
        projects=[
            ProjectEntry(
                name="API Engine",
                technologies=["FastAPI"],
                description=["Built async services with FastAPI."],
                raw_text="API Engine\nBuilt async services with FastAPI.",
                source_pages=[2],
            )
        ],
        experience=[
            ExperienceEntry(
                role="Backend Engineer",
                company="Acme",
                highlights=["Deployed Docker containers in production."],
                raw_text="Deployed Docker containers in production.",
                source_pages=[1],
            )
        ],
        field_pages={"name": [1], "technical_skills": [1]},
    )


def _sample_job(skills: str = "Python, FastAPI, Rust") -> str:
    return f"Job Title: Backend Engineer\nCompany: Acme\nRequirements\n- {skills}\n"


def _mock_text(text: str | None) -> LLMResponse:
    return LLMResponse(text=text, provider="mock", model="mock-1", finish_reason="STOP")


def _mock_calls(
    calls: list[tuple[str, str, dict[str, Any]]],
    text: str | None = None,
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[
            LLMToolCall(call_id=call_id, name=name, arguments=args)
            for call_id, name, args in calls
        ],
        provider="mock",
        model="mock-1",
        finish_reason="STOP",
    )


class TestCareerOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = create_default_tool_registry()
        self.state = AgentState()

    @staticmethod
    def _registry_with_tool(
        name: str,
        handler: Any,
    ) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(
            name=name,
            description=f"Test tool {name}.",
            input_model=_EmptyArgs,
            handler=handler,
        )
        return registry

    def test_init_rejects_invalid_limits_and_application_only_tools(self) -> None:
        provider = MockLLMProvider()
        with self.assertRaises(ValueError):
            CareerOrchestrator(provider, self.registry, max_tool_rounds=0)
        with self.assertRaises(ValueError):
            CareerOrchestrator(provider, self.registry, max_tool_calls=0)
        with self.assertRaises(ValueError):
            CareerOrchestrator(
                provider,
                self.registry,
                allowed_tools=["analyze_resume", "match_skills"],
            )

    def test_blank_user_message_raises_value_error_without_mutating_state(self) -> None:
        orch = CareerOrchestrator(MockLLMProvider(), self.registry)
        for bad in ("", "   \n\t  "):
            with self.assertRaises(ValueError):
                orch.run_turn(bad, self.state)
        self.assertEqual(self.state.messages, [])

    def test_normal_text_response_and_tool_allowlist_and_privacy(self) -> None:
        self.state.set_candidate(
            _sample_candidate(),
            ResumeParseSummary(
                filename="/private/home/user/maya_resume.pdf",
                total_pages=2,
                extraction_status="success",
            ),
        )
        provider = MockLLMProvider([_mock_text("Upload a job description to run matching.")])
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("What should I do next?", self.state)

        self.assertTrue(response.used_llm)
        self.assertEqual(response.provider, "mock")
        self.assertEqual(response.answer, "Upload a job description to run matching.")
        self.assertEqual(response.citations, [])
        self.assertEqual(response.tool_calls, [])
        self.assertEqual([m.role for m in self.state.messages], ["user", "assistant"])

        sent = provider.requests[0]
        exposed_tools = [spec.name for spec in sent.tools]
        self.assertEqual(exposed_tools, ["analyze_job_description", "match_skills"])
        self.assertNotIn("analyze_resume", exposed_tools)

        # Ensure PII and private filesystem paths are omitted from system context.
        sys_prompt = sent.system_instruction or ""
        self.assertIn("do not repeat the full skill breakdown", sys_prompt)
        self.assertIn("Mention candidate projects only when relevant", sys_prompt)
        self.assertIn("brief natural greeting", sys_prompt)
        self.assertIn("relevant verified examples conversationally", sys_prompt)
        self.assertIn("Do not reveal internal state, JSON", sys_prompt)
        for secret in (
            "maya.lin@example.com",
            "+1-555-0199",
            "linkedin.com/in/maya-lin",
            "github.com/mayalin",
            "/private/home/user/maya_resume.pdf",
            "Maya Lin",
        ):
            self.assertNotIn(secret, sys_prompt)

    def test_single_and_multiple_tool_calls_with_exact_pairing_and_gemini_compat(self) -> None:
        self.state.set_candidate(
            _sample_candidate(),
            ResumeParseSummary(
                filename="maya.pdf",
                total_pages=2,
                extraction_status="success",
            ),
        )
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [("call_jd_1", "analyze_job_description", {"text": _sample_job()})],
                    text="Parsing the job description now.",
                ),
                _mock_calls([("call_match_1", "match_skills", {})]),
                _mock_text("You match Python and FastAPI; Rust is missing."),
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Analyze this job and match me.", self.state)

        self.assertTrue(response.used_llm)
        self.assertEqual(response.answer, "You match Python and FastAPI; Rust is missing.")
        self.assertEqual(len(response.tool_calls), 2)
        self.assertTrue(self.state.is_match_current)
        self.assertAlmostEqual(self.state.matching_result.overall_score, 66.67, places=2)
        self.assertTrue(response.citations)

        # Exact conversation history structure and pairing.
        self.assertEqual(
            [m.role for m in self.state.messages],
            ["user", "assistant", "tool", "assistant", "tool", "assistant"],
        )
        self.assertEqual(self.state.messages[1].content, "Parsing the job description now.")
        self.assertEqual(self.state.messages[1].tool_calls[0].call_id, "call_jd_1")
        self.assertEqual(self.state.messages[2].tool_call_id, "call_jd_1")
        self.assertEqual(self.state.messages[2].tool_name, "analyze_job_description")
        self.assertEqual(self.state.messages[3].tool_calls[0].call_id, "call_match_1")
        self.assertEqual(self.state.messages[4].tool_call_id, "call_match_1")
        self.assertEqual(self.state.messages[4].tool_name, "match_skills")

        # Tool observation for analyze_job_description omits raw_text.
        jd_obs = json.loads(self.state.messages[2].content)
        self.assertTrue(jd_obs["ok"])
        self.assertNotIn("raw_text", jd_obs["job"])

        # Tool observation for match_skills is compact and preserves evidence pages.
        match_obs = json.loads(self.state.messages[4].content)
        self.assertTrue(match_obs["ok"])
        self.assertEqual(match_obs["matching_result"]["missing_mandatory_skills"], ["Rust"])

        # Confirm Stage 2 Gemini history validator accepts the produced history cleanly.
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_multiple_parallel_calls_in_one_batch_pair_in_order(self) -> None:
        self.state.set_candidate(_sample_candidate())
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [
                        ("id_a", "analyze_job_description", {"text": _sample_job("Python")}),
                        ("id_b", "match_skills", {}),
                    ]
                ),
                _mock_text("100% coverage on Python."),
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Parse and match.", self.state)

        self.assertTrue(response.used_llm)
        self.assertEqual(len(response.tool_calls), 2)
        self.assertEqual([c.call_id for c in self.state.messages[1].tool_calls], ["id_a", "id_b"])
        self.assertEqual(self.state.messages[2].tool_call_id, "id_a")
        self.assertEqual(self.state.messages[3].tool_call_id, "id_b")
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_disallowed_unknown_and_invalid_tool_calls_return_paired_errors(self) -> None:
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [
                        ("c1", "analyze_resume", {"file_path": "/etc/secret.pdf"}),
                        ("c2", "ghost_tool", {"x": 1}),
                        ("c3", "analyze_job_description", {"text": "   "}),
                    ]
                ),
                _mock_text("I could not run those tools."),
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Run everything.", self.state)

        self.assertTrue(response.used_llm)
        self.assertIsNone(self.state.candidate)
        self.assertIsNone(self.state.job)

        obs_1 = json.loads(self.state.messages[2].content)
        obs_2 = json.loads(self.state.messages[3].content)
        obs_3 = json.loads(self.state.messages[4].content)
        self.assertEqual(obs_1["error_type"], "ToolNotAllowedError")
        self.assertNotIn("/etc/secret.pdf", self.state.messages[2].content)
        self.assertEqual(self.state.tool_history[0].arguments, {})
        self.assertEqual(obs_2["error_type"], "UnknownToolError")
        self.assertEqual(obs_3["error_type"], "ValidationError")

        # All calls stay strictly paired for Gemini replay.
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_over_limit_round_batch_is_rejected_without_unmatched_calls(self) -> None:
        provider = MockLLMProvider(
            [
                _mock_calls([(f"r{i}", "match_skills", {})])
                for i in range(1, DEFAULT_MAX_TOOL_ROUNDS + 2)
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Keep retrying.", self.state)

        self.assertFalse(response.used_llm)
        self.assertIn("Fallback", response.answer)
        self.assertIn("maximum of 4 tool-call rounds", " ".join(response.warnings))
        self.assertEqual(len(response.tool_calls), DEFAULT_MAX_TOOL_ROUNDS)
        # No dangling tool calls in history.
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_over_limit_total_calls_batch_is_rejected_atomically(self) -> None:
        batch_1 = [(f"a{i}", "match_skills", {}) for i in range(6)]
        batch_2 = [(f"b{i}", "match_skills", {}) for i in range(3)]  # 6 + 3 = 9 > 8
        provider = MockLLMProvider([_mock_calls(batch_1), _mock_calls(batch_2)])
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Batch limit test.", self.state)

        self.assertFalse(response.used_llm)
        self.assertEqual(len(response.tool_calls), 6)
        self.assertIn(f"maximum of {DEFAULT_MAX_TOOL_CALLS} total tool calls", " ".join(response.warnings))
        self.assertEqual(self.state.messages[-1].role, "assistant")
        self.assertEqual(self.state.messages[-1].tool_calls, [])
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_duplicate_call_ids_in_single_batch_are_rejected_atomically(self) -> None:
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [
                        ("dup_1", "match_skills", {}),
                        ("dup_1", "match_skills", {}),
                    ]
                )
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Duplicate IDs.", self.state)

        self.assertFalse(response.used_llm)
        self.assertEqual(response.tool_calls, [])
        self.assertIn("duplicate call_id", " ".join(response.warnings).casefold())
        self.assertEqual([m.role for m in self.state.messages], ["user", "assistant"])
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_blank_llm_response_falls_back_deterministically(self) -> None:
        self.state.set_candidate(_sample_candidate())
        self.state.set_job(
            JobDescription(
                job_title="Backend Engineer",
                mandatory_skills=["Python", "Rust"],
                raw_text="Requirements\n- Python, Rust",
            )
        )
        self.registry.execute("match_skills", {}, self.state)

        provider = MockLLMProvider([_mock_text("   ")])
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Explain my Python match.", self.state)

        self.assertFalse(response.used_llm)
        self.assertEqual(response.provider, "mock")
        self.assertIn("Fallback", response.answer)
        self.assertIn("50.0%", response.answer)
        self.assertIn("Python", response.answer)
        self.assertIn("Rust", response.answer)
        self.assertTrue(response.citations)
        self.assertIn("empty response", " ".join(response.warnings).casefold())

    def test_typed_provider_error_falls_back_and_preserves_citations(self) -> None:
        self.state.set_candidate(_sample_candidate())
        self.state.set_job(
            JobDescription(
                job_title="Backend Engineer",
                mandatory_skills=["Python", "FastAPI"],
                raw_text="Requirements\n- Python, FastAPI",
            )
        )
        self.registry.execute("match_skills", {}, self.state)

        provider_error_detail = "SENSITIVE_EXCEPTION_DETAIL"
        provider_error = LLMAPIError(
            provider_error_detail,
            status_code=429,
            is_transient=True,
        )
        provider_error.__cause__ = RuntimeError(provider_error_detail)
        provider = _FailingProvider(provider_error)
        orch = CareerOrchestrator(provider, self.registry)

        with self.assertLogs("src.agents.orchestrator", level="WARNING") as captured:
            response = orch.run_turn("How do I match Python?", self.state)

        self.assertFalse(response.used_llm)
        self.assertIsNone(response.provider)
        self.assertIn("Fallback", response.answer)
        self.assertIn("100.0%", response.answer)
        self.assertIn("not hiring probability", response.answer.casefold())
        self.assertTrue(response.citations)
        self.assertIn("LLMAPIError", " ".join(response.warnings))
        log_output = "\n".join(captured.output)
        self.assertIn("exception_type=LLMAPIError", log_output)
        self.assertIn("cause_type=RuntimeError", log_output)
        self.assertIn("status_code=429", log_output)
        self.assertIn("transient=True", log_output)
        self.assertNotIn(provider_error_detail, log_output)

    def test_mid_turn_provider_error_after_tool_execution_keeps_valid_history(self) -> None:
        self.state.set_candidate(_sample_candidate())
        self.state.set_job(
            JobDescription(
                job_title="Backend Engineer",
                mandatory_skills=["Python", "Rust"],
                raw_text="Requirements\n- Python, Rust",
            )
        )
        # Only one scripted response -> second round raises LLMResponseExhaustedError.
        provider = MockLLMProvider([_mock_calls([("c1", "match_skills", {})])])
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Match me on Python.", self.state)

        self.assertFalse(response.used_llm)
        self.assertTrue(self.state.is_match_current)
        self.assertEqual(len(response.tool_calls), 1)
        self.assertIn("50.0%", response.answer)
        self.assertTrue(response.citations)
        self.assertEqual([m.role for m in self.state.messages], ["user", "assistant", "tool", "assistant"])
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_citations_only_include_relevant_skills_and_deduplicate_shared_excerpt(self) -> None:
        self.state.set_candidate(
            CandidateProfile(
                technical_skills=["Python"],
                projects=[
                    ProjectEntry(
                        name="OCEAS — Online Code Evaluation and Assessment System",
                        technologies=["Python", "Django"],
                        description=["Built an assessment service using Python and FastAPI."],
                        raw_text="OCEAS",
                        source_pages=[2],
                    ),
                    ProjectEntry(
                        name="Ad Engagement Analysis",
                        technologies=["Pandas"],
                        description=["Analyzed campaign results with Pandas."],
                        raw_text="Ad Engagement Analysis",
                        source_pages=[3],
                    ),
                ],
            )
        )
        self.state.set_job(
            JobDescription(
                mandatory_skills=["Python", "FastAPI", "Django", "Pandas"],
                raw_text="",
            )
        )
        self.registry.execute("match_skills", {}, self.state)
        provider = MockLLMProvider(
            [_mock_text("OCEAS includes Python and FastAPI in the assessment service.")]
        )
        response = CareerOrchestrator(provider, self.registry).run_turn(
            "What evidence supports Python and FastAPI in OCEAS?",
            self.state,
        )

        self.assertEqual(
            {
                (citation.source, citation.project_name, citation.text)
                for citation in response.citations
            },
            {
                ("technical_skills", None, "Python"),
                (
                    "project_technology",
                    "OCEAS — Online Code Evaluation and Assessment System",
                    "Python",
                ),
                (
                    "project_description",
                    "OCEAS — Online Code Evaluation and Assessment System",
                    "Built an assessment service using Python and FastAPI.",
                ),
            },
        )
        self.assertEqual(
            sum(citation.source == "project_description" for citation in response.citations),
            1,
        )

    def test_stale_match_is_never_cited_in_prompt_or_fallback(self) -> None:
        self.state.set_candidate(_sample_candidate())
        self.state.set_job(
            JobDescription(
                job_title="Backend Engineer",
                mandatory_skills=["Python"],
                raw_text="Requirements\n- Python",
            )
        )
        self.registry.execute("match_skills", {}, self.state)
        self.assertTrue(self.state.is_match_current)

        # Simulate stale match where candidate version drifted without clearing match.
        self.state.candidate_version += 1
        self.assertFalse(self.state.is_match_current)

        provider = MockLLMProvider([_mock_text("Please re-run matching.")])
        orch = CareerOrchestrator(provider, self.registry)
        res_llm = orch.run_turn("What is my score?", self.state)
        self.assertEqual(res_llm.citations, [])
        sent_sys = provider.requests[0].system_instruction or ""
        self.assertIn('"stale_match_present":true', sent_sys)
        self.assertNotIn('"overall_score":100.0', sent_sys)

        orch_fail = CareerOrchestrator(_FailingProvider(LLMConfigurationError("no key")), self.registry)
        res_fb = orch_fail.run_turn("Score again?", self.state)
        self.assertFalse(res_fb.used_llm)
        self.assertEqual(res_fb.citations, [])
        self.assertIn("stale", res_fb.answer.casefold())
        self.assertNotIn("100.0%", res_fb.answer)

    def test_fallback_handles_missing_and_scanned_resume_context(self) -> None:
        self.state.clear_candidate(
            ResumeParseSummary(
                filename="scan.pdf",
                total_pages=2,
                extraction_status="scanned",
                message="PDF appears to be scanned. OCR is not implemented.",
            )
        )
        orch = CareerOrchestrator(_FailingProvider(LLMConfigurationError("missing key")), self.registry)

        response = orch.run_turn("Check my resume.", self.state)

        self.assertFalse(response.used_llm)
        self.assertIn("SCANNED", response.answer)
        self.assertIn("OCR is not implemented", response.answer)
        self.assertIn("No active candidate profile", response.answer)
        self.assertIn("No job description", response.answer)

    def test_unexpected_provider_and_tool_exceptions_propagate(self) -> None:
        orch_provider_bug = CareerOrchestrator(
            _FailingProvider(RuntimeError("provider bug")),
            self.registry,
        )
        with self.assertRaisesRegex(RuntimeError, "provider bug"):
            orch_provider_bug.run_turn("Hello", AgentState())

        class EmptyInput(BaseModel):
            model_config = ConfigDict(extra="forbid")

        buggy_registry = ToolRegistry()
        buggy_registry.register(
            name="buggy_tool",
            description="Raises unexpected error.",
            input_model=EmptyInput,
            handler=lambda _a, _s: (_ for _ in ()).throw(TypeError("tool bug")),
        )
        orch_tool_bug = CareerOrchestrator(
            MockLLMProvider([_mock_calls([("c1", "buggy_tool", {})])]),
            buggy_registry,
            allowed_tools=["buggy_tool"],
        )
        with self.assertRaisesRegex(TypeError, "tool bug"):
            orch_tool_bug.run_turn("Run buggy", AgentState())

    def test_tool_batch_exception_restores_all_state_in_place(self) -> None:
        self.state.set_candidate(_sample_candidate())
        self.state.set_job(
            JobDescription(
                job_title="Backend Engineer",
                mandatory_skills=["Python", "Rust"],
                raw_text="Requirements\n- Python, Rust",
            )
        )
        self.registry.execute("match_skills", {}, self.state)
        self.state.warnings.append("pre-existing warning")
        self.state.messages.append(ChatMessage(role="user", content="Earlier turn."))
        self.state.tool_history.append(
            ToolExecutionRecord(tool_name="prior_tool", arguments={}, ok=True)
        )
        before = self.state.model_copy(deep=True)
        state_identity = self.state
        failure = RuntimeError("second tool failed")

        def first_handler(_args: BaseModel, state: AgentState) -> ToolResult:
            state.set_candidate(CandidateProfile(name="Changed Candidate"))
            state.warnings.append("first tool mutation")
            return ToolResult(ok=True, tool_name="first_tool", data={"ok": True})

        def second_handler(_args: BaseModel, state: AgentState) -> ToolResult:
            state.set_job(JobDescription(job_title="Changed Job", raw_text=""))
            state.warnings.append("second tool mutation")
            raise failure

        registry = ToolRegistry()
        registry.register("first_tool", "First.", _EmptyArgs, first_handler)
        registry.register("second_tool", "Second.", _EmptyArgs, second_handler)
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [
                        ("atomic_1", "first_tool", {}),
                        ("atomic_2", "second_tool", {}),
                    ]
                )
            ]
        )
        orch = CareerOrchestrator(
            provider,
            registry,
            allowed_tools=["first_tool", "second_tool"],
        )

        with self.assertRaises(RuntimeError) as raised:
            orch.run_turn("Run both.", self.state)

        self.assertIs(raised.exception, failure)
        self.assertIs(self.state, state_identity)
        self.assertEqual(self.state.candidate, before.candidate)
        self.assertEqual(self.state.job, before.job)
        self.assertEqual(self.state.matching_result, before.matching_result)
        self.assertEqual(self.state.candidate_version, before.candidate_version)
        self.assertEqual(self.state.job_version, before.job_version)
        self.assertEqual(self.state.matched_candidate_version, before.matched_candidate_version)
        self.assertEqual(self.state.matched_job_version, before.matched_job_version)
        self.assertEqual(self.state.tool_history, before.tool_history)
        self.assertEqual(self.state.warnings, before.warnings)
        self.assertEqual(self.state.messages[:-1], before.messages)
        self.assertEqual(self.state.messages[-1].role, "user")
        self.assertEqual(self.state.messages[-1].content, "Run both.")
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_single_tool_exception_rolls_back_without_dangling_assistant_call(self) -> None:
        failure = TypeError("single tool failed")

        def fail(_args: BaseModel, _state: AgentState) -> ToolResult:
            raise failure

        registry = self._registry_with_tool("failing_tool", fail)
        orch = CareerOrchestrator(
            MockLLMProvider([_mock_calls([("single_fail", "failing_tool", {})])]),
            registry,
            allowed_tools=["failing_tool"],
        )

        with self.assertRaises(TypeError) as raised:
            orch.run_turn("Fail once.", self.state)

        self.assertIs(raised.exception, failure)
        self.assertEqual(
            [(message.role, message.content) for message in self.state.messages],
            [("user", "Fail once.")],
        )
        self.assertEqual(self.state.tool_history, [])
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_non_json_observation_failure_rolls_back_batch(self) -> None:
        registry = self._registry_with_tool(
            "custom_tool",
            lambda _args, _state: ToolResult(
                ok=True,
                tool_name="custom_tool",
                data={"safe": "value"},
            ),
        )
        orch = CareerOrchestrator(
            MockLLMProvider([_mock_calls([("json_fail", "custom_tool", {})])]),
            registry,
            allowed_tools=["custom_tool"],
            observation_serializers={
                "custom_tool": lambda _result, _state: {"bad": object()},
            },
        )

        with self.assertRaises(TypeError):
            orch.run_turn("Serialize this.", self.state)

        self.assertEqual(
            [(message.role, message.content) for message in self.state.messages],
            [("user", "Serialize this.")],
        )
        self.assertEqual(self.state.tool_history, [])
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_nan_and_infinity_observations_are_rejected_with_rollback(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                state = AgentState()
                registry = self._registry_with_tool(
                    "numeric_tool",
                    lambda _args, _state: ToolResult(
                        ok=True,
                        tool_name="numeric_tool",
                        data={},
                    ),
                )
                orch = CareerOrchestrator(
                    MockLLMProvider([_mock_calls([("nonfinite", "numeric_tool", {})])]),
                    registry,
                    allowed_tools=["numeric_tool"],
                    observation_serializers={
                        "numeric_tool": lambda _result, _state, v=value: {"value": v},
                    },
                )

                with self.assertRaises(ValueError):
                    orch.run_turn("Reject non-finite JSON.", state)

                self.assertEqual([(m.role, m.content) for m in state.messages], [
                    ("user", "Reject non-finite JSON.")
                ])
                self.assertEqual(state.tool_history, [])
                contents, _ = _build_contents_and_system_instruction(state.messages, "sys")
                self.assertTrue(contents)

    def test_custom_tool_data_is_not_forwarded_without_safe_projection(self) -> None:
        secret = "TOP-SECRET-CUSTOM-DATA"
        def custom_handler(_args: BaseModel, _state: AgentState) -> ToolResult:
            return ToolResult(
                ok=True,
                tool_name="custom_tool",
                data={"secret": secret, "private_blob": "private", "public": "safe"},
            )

        registry = self._registry_with_tool("custom_tool", custom_handler)
        provider = MockLLMProvider(
            [
                _mock_calls([("custom_call", "custom_tool", {})]),
                _mock_text("Done."),
            ]
        )
        orch = CareerOrchestrator(provider, registry, allowed_tools=["custom_tool"])

        orch.run_turn("Run custom tool.", self.state)

        observation = self.state.messages[2].content
        parsed = json.loads(observation)
        self.assertNotIn(secret, observation)
        self.assertNotIn("private", observation)
        self.assertNotIn("data", parsed)
        self.assertEqual(parsed["summary"], "Tool completed successfully.")
        self.assertNotIn(secret, provider.requests[1].messages[-1].content)

        projected_state = AgentState()
        projected_provider = MockLLMProvider(
            [
                _mock_calls([("projected_call", "custom_tool", {})]),
                _mock_text("Done."),
            ]
        )
        projected_orch = CareerOrchestrator(
            projected_provider,
            registry,
            allowed_tools=["custom_tool"],
            observation_serializers={
                "custom_tool": lambda result, _state: {"public": result.data["public"]},
            },
        )
        projected_orch.run_turn("Run with projection.", projected_state)
        projected_observation = projected_state.messages[2].content
        self.assertIn('"public":"safe"', projected_observation)
        self.assertNotIn(secret, projected_observation)
        self.assertNotIn("private_blob", projected_observation)

    def test_oversized_observations_and_warnings_are_bounded_valid_json(self) -> None:
        long_warnings = [f"warning-{index}-" + ("w" * 500) for index in range(MAX_WARNINGS_COUNT + 3)]
        registry = self._registry_with_tool(
            "large_tool",
            lambda _args, _state: ToolResult(
                ok=True,
                tool_name="large_tool",
                data={},
                warnings=long_warnings,
            ),
        )
        provider = MockLLMProvider(
            [
                _mock_calls([("large_call", "large_tool", {})]),
                _mock_text("Finished."),
            ]
        )
        orch = CareerOrchestrator(
            provider,
            registry,
            allowed_tools=["large_tool"],
            observation_serializers={
                "large_tool": lambda _result, _state: {"large": "x" * (MAX_OBSERVATION_CHARS * 2)},
            },
        )

        response = orch.run_turn("Return a large result.", self.state)

        observation = self.state.messages[2].content
        parsed = json.loads(observation)
        self.assertLessEqual(len(observation), MAX_OBSERVATION_CHARS)
        self.assertTrue(parsed["truncated"])
        self.assertEqual(len(parsed["warnings"]), MAX_WARNINGS_COUNT + 1)
        self.assertTrue(all(len(warning) <= MAX_WARNING_CHARS for warning in parsed["warnings"]))
        self.assertLessEqual(len(response.warnings), MAX_WARNINGS_COUNT + 1)
        self.assertTrue(all(len(warning) <= MAX_WARNING_CHARS for warning in response.warnings))

    def test_error_observation_message_is_bounded(self) -> None:
        registry = self._registry_with_tool(
            "error_tool",
            lambda _args, _state: ToolResult(
                ok=False,
                tool_name="error_tool",
                error_type="CustomFailure",
                error="failure-" * 2_000,
                warnings=["warning-" * 1_000],
            ),
        )
        provider = MockLLMProvider(
            [
                _mock_calls([("error_call", "error_tool", {})]),
                _mock_text("The tool reported a failure."),
            ]
        )
        orch = CareerOrchestrator(provider, registry, allowed_tools=["error_tool"])

        orch.run_turn("Call the failing tool.", self.state)

        observation = self.state.messages[2].content
        parsed = json.loads(observation)
        self.assertLessEqual(len(observation), MAX_OBSERVATION_CHARS)
        self.assertLessEqual(len(parsed["error"]), MAX_ERROR_CHARS)
        self.assertLessEqual(len(parsed["warnings"][0]), MAX_WARNING_CHARS)
        self.assertLessEqual(len(self.state.tool_history[0].error or ""), MAX_ERROR_CHARS)

    def test_oversized_tool_metadata_still_respects_observation_limit(self) -> None:
        long_name = "tool-" + ("n" * MAX_OBSERVATION_CHARS)
        registry = ToolRegistry()
        registry.register(
            name=long_name,
            description="Large metadata test.",
            input_model=_EmptyArgs,
            handler=lambda _args, _state: ToolResult(
                ok=False,
                tool_name=long_name,
                error_type="type-" + ("e" * MAX_OBSERVATION_CHARS),
                error="error-" * 2_000,
            ),
        )
        provider = MockLLMProvider(
            [
                _mock_calls([("large_metadata", long_name, {})]),
                _mock_text("The tool response was bounded."),
            ]
        )
        orch = CareerOrchestrator(
            provider,
            registry,
            allowed_tools=[long_name],
        )

        orch.run_turn("Bound metadata too.", self.state)

        observation = self.state.messages[2].content
        parsed = json.loads(observation)
        self.assertLessEqual(len(observation), MAX_OBSERVATION_CHARS)
        self.assertTrue(parsed["truncated"])
        self.assertLessEqual(len(parsed["tool_name"]), MAX_WARNING_CHARS)
        self.assertLessEqual(len(parsed["error_type"]), MAX_WARNING_CHARS)

    def test_validation_observation_does_not_echo_raw_input_value(self) -> None:
        secret = "RAW-INPUT-DO-NOT-ECHO"
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [("invalid_jd", "analyze_job_description", {"text": [secret]})]
                ),
                _mock_text("The input was invalid."),
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        orch.run_turn("Parse this job.", self.state)

        observation = self.state.messages[2].content
        parsed = json.loads(observation)
        self.assertEqual(parsed["error_type"], "ValidationError")
        self.assertNotIn(secret, observation)
        self.assertNotIn("input_value=", parsed["error"])
        self.assertLessEqual(len(parsed["error"]), MAX_ERROR_CHARS)
        self.assertNotIn(secret, self.state.tool_history[0].error or "")
        self.assertNotIn("input_value=", self.state.tool_history[0].error or "")

    def test_cross_round_call_id_collision_rejects_entire_batch(self) -> None:
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [("reused_id", "analyze_job_description", {"text": _sample_job("Python")})]
                ),
                _mock_calls(
                    [
                        ("new_id", "match_skills", {}),
                        ("reused_id", "match_skills", {}),
                    ]
                ),
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Reuse a call ID.", self.state)

        self.assertFalse(response.used_llm)
        self.assertEqual(len(response.tool_calls), 1)
        self.assertIsNone(self.state.matching_result)
        self.assertEqual(
            [record.tool_name for record in self.state.tool_history],
            ["analyze_job_description"],
        )
        self.assertIn("already used in conversation history", " ".join(response.warnings))
        self.assertEqual(self.state.messages[-1].role, "assistant")
        self.assertEqual(self.state.messages[-1].tool_calls, [])
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)

    def test_cross_turn_call_id_collision_rejects_entire_batch(self) -> None:
        self.state.messages.extend(
            [
                ChatMessage(role="user", content="Previous turn."),
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(
                            call_id="old_id",
                            name="match_skills",
                            arguments={},
                        )
                    ],
                ),
                ChatMessage(
                    role="tool",
                    content='{"ok": false}',
                    tool_name="match_skills",
                    tool_call_id="old_id",
                ),
            ]
        )
        provider = MockLLMProvider(
            [
                _mock_calls(
                    [
                        ("new_id", "analyze_job_description", {"text": _sample_job()}),
                        ("old_id", "match_skills", {}),
                    ]
                )
            ]
        )
        orch = CareerOrchestrator(provider, self.registry)

        response = orch.run_turn("Try a previous ID.", self.state)

        self.assertFalse(response.used_llm)
        self.assertEqual(response.tool_calls, [])
        self.assertIsNone(self.state.job)
        self.assertEqual(self.state.tool_history, [])
        self.assertIn("already used in conversation history", " ".join(response.warnings))
        contents, _ = _build_contents_and_system_instruction(self.state.messages, "sys")
        self.assertTrue(contents)


if __name__ == "__main__":
    unittest.main()
