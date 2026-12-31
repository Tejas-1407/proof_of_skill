"""Unit tests for Proof-of-Skill agent state and response Pydantic models."""

from __future__ import annotations

import json
import unittest
from datetime import timezone

from pydantic import ValidationError

from src.models.agent import (
    AgentResponse,
    AgentState,
    ChatMessage,
    ResumeParseSummary,
    ToolExecutionRecord,
)
from src.models.candidate import CandidateProfile
from src.models.job_description import JobDescription
from src.models.matching import MatchingResult, SkillEvidence
from src.models.tool_call import ToolCall


class TestAgentModels(unittest.TestCase):
    def _sample_candidate(self, name: str = "Maya Lin") -> CandidateProfile:
        return CandidateProfile(
            source_filename="maya.pdf",
            name=name,
            technical_skills=["Python", "SQL"],
            field_pages={"name": [1], "technical_skills": [1]},
        )

    def _sample_job(self, title: str = "Backend Engineer") -> JobDescription:
        return JobDescription(
            job_title=title,
            mandatory_skills=["Python", "SQL"],
            raw_text=f"{title}\nRequirements\n- Python, SQL",
        )

    def _sample_summary(self) -> ResumeParseSummary:
        return ResumeParseSummary(
            filename="maya.pdf",
            total_pages=2,
            extraction_status="partial",
            message="Page 2 failed to extract.",
            failed_pages={2: "FzErrorSyntax: bad stream"},
        )

    def _sample_match(self, score: float = 100.0) -> MatchingResult:
        return MatchingResult(
            mandatory_coverage=score,
            overall_score=score,
        )

    def test_resume_parse_summary_defaults_and_validation(self) -> None:
        summary = ResumeParseSummary(
            filename="resume.pdf",
            total_pages=1,
            extraction_status="success",
        )
        self.assertIsNone(summary.message)
        self.assertEqual(summary.failed_pages, {})

        with self.assertRaises(ValidationError):
            ResumeParseSummary(
                filename="resume.pdf",
                total_pages=-1,
                extraction_status="success",
            )

        with self.assertRaises(ValidationError):
            ResumeParseSummary(
                filename="resume.pdf",
                total_pages=1,
                extraction_status="unknown",  # type: ignore[arg-type]
            )

    def test_chat_message_defaults_and_validation(self) -> None:
        msg = ChatMessage(role="user", content="  How well do I match?  ")
        self.assertEqual(msg.content, "How well do I match?")
        self.assertEqual(msg.tool_calls, [])
        self.assertIsNone(msg.tool_name)
        self.assertIsNone(msg.tool_call_id)
        self.assertEqual(msg.timestamp.tzinfo, timezone.utc)

        with self.assertRaises(ValidationError):
            ChatMessage(role="invalid", content="hi")  # type: ignore[arg-type]

    def test_assistant_message_round_trips_multiple_tool_calls(self) -> None:
        message = ChatMessage(
            role="assistant",
            content="I will inspect the profile and job.",
            tool_calls=[
                ToolCall(
                    call_id="call_resume",
                    name="analyze_resume",
                    arguments={"file_path": "resume.pdf"},
                ),
                ToolCall(
                    call_id="call_job",
                    name="analyze_job_description",
                    arguments={"text": "Requirements: Python"},
                ),
            ],
        )

        restored = ChatMessage.model_validate_json(message.model_dump_json())

        self.assertEqual(restored, message)
        self.assertEqual(
            [call.call_id for call in restored.tool_calls],
            ["call_resume", "call_job"],
        )
        self.assertEqual(restored.tool_calls[1].arguments, {"text": "Requirements: Python"})

    def test_chat_message_tool_call_arguments_require_json_values(self) -> None:
        with self.assertRaises(ValidationError):
            ToolCall(
                call_id="call_invalid",
                name="match_skills",
                arguments={"unsupported": object()},
            )

    def test_tool_response_metadata_remains_compatible(self) -> None:
        message = ChatMessage(
            role="tool",
            content='{"ok": true}',
            tool_name="match_skills",
            tool_call_id="call_match",
        )

        self.assertEqual(message.tool_calls, [])
        self.assertEqual(message.tool_name, "match_skills")
        self.assertEqual(message.tool_call_id, "call_match")

    def test_tool_execution_record_defaults(self) -> None:
        ok_record = ToolExecutionRecord(
            tool_name="match_skills",
            arguments={"strict": True},
            ok=True,
        )
        self.assertIsNone(ok_record.error_type)
        self.assertIsNone(ok_record.error)
        self.assertEqual(ok_record.warnings, [])

        err_record = ToolExecutionRecord(
            tool_name="analyze_resume",
            arguments={"file_path": "missing.pdf"},
            ok=False,
            error_type="FileNotFoundError",
            error="PDF file not found: missing.pdf",
            warnings=["No candidate extracted."],
        )
        self.assertFalse(err_record.ok)
        self.assertEqual(err_record.error_type, "FileNotFoundError")

    def test_is_match_current_lifecycle(self) -> None:
        state = AgentState()
        self.assertFalse(state.is_match_current)

        # Cannot record a match before both candidate and job are loaded.
        with self.assertRaises(ValueError):
            state.set_matching_result(self._sample_match())

        # Orphan matching_result without candidate/job is never current.
        orphan = AgentState(
            matching_result=self._sample_match(),
            matched_candidate_version=0,
            matched_job_version=0,
        )
        self.assertFalse(orphan.is_match_current)

        state.set_candidate(self._sample_candidate(), self._sample_summary())
        self.assertEqual(state.candidate_version, 1)
        self.assertFalse(state.is_match_current)

        with self.assertRaises(ValueError):
            state.set_matching_result(self._sample_match())

        state.set_job(self._sample_job())
        self.assertEqual(state.job_version, 1)
        self.assertFalse(state.is_match_current)

        state.set_matching_result(self._sample_match(100.0))
        self.assertTrue(state.is_match_current)
        self.assertEqual(state.matched_candidate_version, 1)
        self.assertEqual(state.matched_job_version, 1)

    def test_match_invalidation_on_candidate_and_job_updates(self) -> None:
        state = AgentState()
        summary = self._sample_summary()
        state.set_candidate(self._sample_candidate("Maya Lin"), summary)
        state.set_job(self._sample_job("Backend Engineer"))
        state.set_matching_result(self._sample_match(100.0))
        self.assertTrue(state.is_match_current)

        # Updating candidate bumps version and clears matching metadata.
        state.set_candidate(self._sample_candidate("Alex Smith"))
        self.assertEqual(state.candidate_version, 2)
        self.assertEqual(state.job_version, 1)
        self.assertEqual(state.resume_summary, summary)
        self.assertIsNone(state.matching_result)
        self.assertIsNone(state.matched_candidate_version)
        self.assertIsNone(state.matched_job_version)
        self.assertFalse(state.is_match_current)

        # Re-match binds to (candidate_version=2, job_version=1).
        state.set_matching_result(self._sample_match(75.0))
        self.assertTrue(state.is_match_current)
        self.assertEqual(state.matched_candidate_version, 2)
        self.assertEqual(state.matched_job_version, 1)

        # Updating job bumps job version and clears matching metadata.
        state.set_job(self._sample_job("Data Engineer"))
        self.assertEqual(state.candidate_version, 2)
        self.assertEqual(state.job_version, 2)
        self.assertIsNone(state.matching_result)
        self.assertIsNone(state.matched_candidate_version)
        self.assertIsNone(state.matched_job_version)
        self.assertFalse(state.is_match_current)

        # Direct version drift also makes is_match_current return False.
        state.set_matching_result(self._sample_match(50.0))
        self.assertTrue(state.is_match_current)
        state.candidate_version += 1
        self.assertFalse(state.is_match_current)
        state.matched_candidate_version = state.candidate_version
        self.assertTrue(state.is_match_current)
        state.job_version += 1
        self.assertFalse(state.is_match_current)

    def test_clear_candidate_deactivates_profile_and_invalidates_match(self) -> None:
        state = AgentState()
        state.set_candidate(self._sample_candidate("Maya Lin"), self._sample_summary())
        state.set_job(self._sample_job("Backend Engineer"))
        state.set_matching_result(self._sample_match(100.0))
        self.assertTrue(state.is_match_current)

        scanned_summary = ResumeParseSummary(
            filename="scanned.pdf",
            total_pages=1,
            extraction_status="scanned",
            message="PDF appears to be scanned. OCR is not implemented.",
        )
        state.clear_candidate(resume_summary=scanned_summary)

        self.assertIsNone(state.candidate)
        self.assertEqual(state.resume_summary, scanned_summary)
        self.assertEqual(state.candidate_version, 2)
        self.assertEqual(state.job_version, 1)
        self.assertIsNone(state.matching_result)
        self.assertIsNone(state.matched_candidate_version)
        self.assertIsNone(state.matched_job_version)
        self.assertFalse(state.is_match_current)

        with self.assertRaises(ValueError):
            state.set_matching_result(self._sample_match(50.0))

    def test_agent_state_and_response_json_round_trip(self) -> None:
        state = AgentState(
            messages=[
                ChatMessage(role="user", content="Evaluate my resume against this role."),
                ChatMessage(
                    role="tool",
                    content='{"ok": true}',
                    tool_name="match_skills",
                    tool_call_id="call_1",
                ),
            ],
            tool_history=[
                ToolExecutionRecord(
                    tool_name="analyze_resume",
                    arguments={"file_path": "maya.pdf"},
                    ok=True,
                    warnings=["Page 2 failed to extract."],
                )
            ],
            warnings=["Partial resume extraction."],
        )
        state.set_candidate(self._sample_candidate(), self._sample_summary())
        state.set_job(self._sample_job())
        state.set_matching_result(self._sample_match(100.0))

        state_json = state.model_dump_json()
        parsed_raw = json.loads(state_json)
        self.assertEqual(parsed_raw["resume_summary"]["filename"], "maya.pdf")
        self.assertEqual(parsed_raw["matching_result"]["overall_score"], 100.0)

        restored_state = AgentState.model_validate_json(state_json)
        self.assertEqual(restored_state, state)
        self.assertTrue(restored_state.is_match_current)
        # JSON string key "2" converts back to int key 2 in ResumeParseSummary.
        self.assertIn(2, restored_state.resume_summary.failed_pages)  # type: ignore[union-attr]

        citation = SkillEvidence(
            source="technical_skills",
            text="Python",
            source_pages=[1],
        )
        response = AgentResponse(
            answer="You match Python and SQL (100% deterministic skill coverage).",
            used_llm=False,
            provider=None,
            citations=[citation],
            warnings=["Partial resume extraction."],
            tool_calls=state.tool_history,
            state=state,
        )

        response_json = response.model_dump_json()
        restored_response = AgentResponse.model_validate_json(response_json)
        self.assertEqual(restored_response, response)
        self.assertEqual(restored_response.citations[0].source_pages, [1])
        self.assertFalse(restored_response.used_llm)
        self.assertTrue(restored_response.state.is_match_current)


if __name__ == "__main__":
    unittest.main()
