"""Offline tests for the Streamlit application workflow helpers."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf
from streamlit.testing.v1 import AppTest

from src.agents.mock_provider import MockLLMProvider
from src.models.agent import AgentState, ChatMessage
from src.models.candidate import CandidateProfile
from src.models.job_description import JobDescription
from src.models.llm import LLMResponse
from src.services.app_helpers import (
    generate_match_explanation,
    initialize_session_state,
    process_application_inputs,
)
from src.services.skill_matcher import match_candidate_to_job
from src.tools.career_tools import create_default_tool_registry


class TestApplicationHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.registry = create_default_tool_registry()
        self.state = AgentState()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _text_pdf(self, name: str, text: str) -> bytes:
        path = self.root / name
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 72), text)
            document.save(path)
        return path.read_bytes()

    def _scanned_pdf(self, name: str) -> bytes:
        path = self.root / name
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pixmap.clear_with(200)
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
            document.save(path)
        return path.read_bytes()

    def _partial_pdf(self, name: str) -> bytes:
        path = self.root / name
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pixmap.clear_with(200)
        with pymupdf.open() as document:
            first = document.new_page()
            first.insert_text((72, 72), "Maya Lin\nSKILLS\nPython, SQL\n")
            second = document.new_page()
            second.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
            document.save(path)
        return path.read_bytes()

    def _process(
        self,
        upload_bytes: bytes | None,
        filename: str | None,
        job_text: str,
        *,
        old_fingerprint: str | None = None,
        old_job_text: str = "",
    ):
        return process_application_inputs(
            upload_bytes=upload_bytes,
            upload_filename=filename,
            job_text=job_text,
            previous_upload_fingerprint=old_fingerprint,
            previous_job_text=old_job_text,
            state=self.state,
            registry=self.registry,
        )

    @staticmethod
    def _job_text(skills: str) -> str:
        return f"Backend Engineer\nRequirements\n- {skills}\n"

    def test_initializes_session_state_once(self) -> None:
        session_state: dict[str, object] = {}
        initialize_session_state(session_state)
        original_agent_state = session_state["agent_state"]
        original_registry = session_state["tool_registry"]

        initialize_session_state(session_state)

        self.assertIs(session_state["agent_state"], original_agent_state)
        self.assertIs(session_state["tool_registry"], original_registry)
        self.assertIsNone(session_state["upload_fingerprint"])
        self.assertEqual(session_state["processed_job_text"], "")

    def test_resume_processing_uses_temporary_pdf_and_always_cleans_it(self) -> None:
        upload = self._text_pdf("resume.pdf", "Maya Lin\nSKILLS\nPython, SQL\n")
        real_execute = self.registry.execute
        temporary_paths: list[Path] = []

        def recording_execute(tool_name, arguments, state):
            if tool_name == "analyze_resume":
                path = Path(arguments["file_path"])
                temporary_paths.append(path)
                self.assertEqual(path.suffix, ".pdf")
                self.assertTrue(path.exists())
                self.assertEqual(path.read_bytes(), upload)
            return real_execute(tool_name, arguments, state)

        with mock.patch.object(self.registry, "execute", side_effect=recording_execute):
            update = self._process(upload, "maya_resume.pdf", self._job_text("Python"))

        self.assertTrue(update.resume_result.ok)
        self.assertEqual(self.state.candidate.name, "Maya Lin")
        self.assertEqual(self.state.candidate.source_filename, "maya_resume.pdf")
        self.assertEqual(self.state.resume_summary.filename, "maya_resume.pdf")
        self.assertEqual(len(temporary_paths), 1)
        self.assertFalse(temporary_paths[0].exists())

    def test_temporary_pdf_is_removed_when_registry_raises(self) -> None:
        upload = self._text_pdf("resume.pdf", "Maya Lin\nSKILLS\nPython\n")
        temporary_paths: list[Path] = []

        def fail_after_capturing_path(_tool_name, arguments, _state):
            temporary_paths.append(Path(arguments["file_path"]))
            raise RuntimeError("simulated registry failure")

        with mock.patch.object(self.registry, "execute", side_effect=fail_after_capturing_path):
            with self.assertRaisesRegex(RuntimeError, "simulated registry failure"):
                self._process(upload, "maya.pdf", self._job_text("Python"))

        self.assertEqual(len(temporary_paths), 1)
        self.assertFalse(temporary_paths[0].exists())
        self.assertIsNone(self.state.candidate)
        self.assertIsNone(self.state.matching_result)

    def test_resume_replacement_recomputes_match_and_clears_old_messages(self) -> None:
        job_text = self._job_text("Python")
        resume_a = self._text_pdf("a.pdf", "Maya Lin\nSKILLS\nPython\n")
        first = self._process(resume_a, "a.pdf", job_text)
        self.assertTrue(self.state.is_match_current)
        self.assertEqual(self.state.matching_result.overall_score, 100.0)
        self.state.messages.append(ChatMessage(role="assistant", content="Old resume answer"))

        resume_b = self._text_pdf("b.pdf", "Alex Smith\nSKILLS\nSQL\n")
        second = self._process(
            resume_b,
            "b.pdf",
            job_text,
            old_fingerprint=first.upload_fingerprint,
            old_job_text=job_text,
        )

        self.assertNotEqual(first.upload_fingerprint, second.upload_fingerprint)
        self.assertEqual(self.state.candidate.name, "Alex Smith")
        self.assertEqual(self.state.candidate.technical_skills, ["SQL"])
        self.assertEqual(self.state.matching_result.overall_score, 0.0)
        self.assertTrue(self.state.is_match_current)
        self.assertEqual(self.state.messages, [])

    def test_upload_removal_clears_candidate_and_match_but_keeps_job(self) -> None:
        job_text = self._job_text("Python")
        initial = self._process(
            self._text_pdf("a.pdf", "Maya Lin\nSKILLS\nPython\n"),
            "a.pdf",
            job_text,
        )
        self.assertTrue(self.state.is_match_current)

        removed = self._process(
            None,
            None,
            job_text,
            old_fingerprint=initial.upload_fingerprint,
            old_job_text=job_text,
        )

        self.assertIsNone(removed.upload_fingerprint)
        self.assertIsNone(self.state.candidate)
        self.assertIsNone(self.state.resume_summary)
        self.assertIsNone(self.state.matching_result)
        self.assertIsNotNone(self.state.job)
        self.assertFalse(self.state.is_match_current)

    def test_job_edit_reparses_and_invalidates_then_recomputes_match(self) -> None:
        resume = self._text_pdf("a.pdf", "Maya Lin\nSKILLS\nPython\n")
        old_job = self._job_text("Python")
        initial = self._process(resume, "a.pdf", old_job)
        old_job_version = self.state.job_version
        self.assertEqual(self.state.matching_result.overall_score, 100.0)

        new_job = self._job_text("SQL")
        update = self._process(
            resume,
            "a.pdf",
            new_job,
            old_fingerprint=initial.upload_fingerprint,
            old_job_text=old_job,
        )

        self.assertIsNone(update.resume_result)
        self.assertTrue(update.job_result.ok)
        self.assertGreater(self.state.job_version, old_job_version)
        self.assertEqual(self.state.job.mandatory_skills, ["SQL"])
        self.assertEqual(self.state.matching_result.overall_score, 0.0)
        self.assertEqual(
            [item.skill for item in self.state.matching_result.missing_mandatory_skills],
            ["SQL"],
        )
        self.assertTrue(self.state.is_match_current)

    def test_clearing_job_text_clears_job_and_match(self) -> None:
        job_text = self._job_text("Python")
        initial = self._process(
            self._text_pdf("a.pdf", "Maya Lin\nSKILLS\nPython\n"),
            "a.pdf",
            job_text,
        )
        self.assertTrue(self.state.is_match_current)

        self._process(
            self._text_pdf("a.pdf", "Maya Lin\nSKILLS\nPython\n"),
            "a.pdf",
            "",
            old_fingerprint=initial.upload_fingerprint,
            old_job_text=job_text,
        )

        self.assertIsNotNone(self.state.candidate)
        self.assertIsNone(self.state.job)
        self.assertIsNone(self.state.matching_result)
        self.assertFalse(self.state.is_match_current)

    def test_empty_and_scanned_resumes_never_retain_a_candidate_or_match(self) -> None:
        job_text = self._job_text("Python")
        first = self._process(
            self._text_pdf("valid.pdf", "Maya Lin\nSKILLS\nPython\n"),
            "valid.pdf",
            job_text,
        )
        self.assertTrue(self.state.is_match_current)

        empty = self._process(
            b"",
            "empty.pdf",
            job_text,
            old_fingerprint=first.upload_fingerprint,
            old_job_text=job_text,
        )
        self.assertFalse(empty.resume_result.ok)
        self.assertEqual(self.state.resume_summary.extraction_status, "empty")
        self.assertIsNone(self.state.candidate)
        self.assertIsNone(self.state.matching_result)

        scanned = self._process(
            self._scanned_pdf("scanned.pdf"),
            "scanned.pdf",
            job_text,
            old_fingerprint=empty.upload_fingerprint,
            old_job_text=job_text,
        )
        self.assertFalse(scanned.resume_result.ok)
        self.assertEqual(self.state.resume_summary.extraction_status, "scanned")
        self.assertIsNone(self.state.candidate)
        self.assertIsNone(self.state.matching_result)
        self.assertTrue(any("OCR is not implemented" in item for item in self.state.warnings))

    def test_partial_resume_keeps_available_data_and_warns_about_omissions(self) -> None:
        job_text = self._job_text("Python")
        update = self._process(self._partial_pdf("partial.pdf"), "partial.pdf", job_text)

        self.assertTrue(update.resume_result.ok)
        self.assertEqual(self.state.resume_summary.extraction_status, "partial")
        self.assertEqual(self.state.candidate.technical_skills, ["Python", "SQL"])
        self.assertTrue(self.state.is_match_current)
        self.assertTrue(
            any("partially extracted" in warning.casefold() for warning in self.state.warnings)
        )

    def test_deterministic_analysis_does_not_construct_gemini_without_credentials(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("dotenv.load_dotenv") as load_dotenv,
            mock.patch("src.agents.gemini_provider.GeminiProvider") as gemini,
        ):
            update = self._process(
                self._text_pdf("resume.pdf", "Maya Lin\nSKILLS\nPython\n"),
                "resume.pdf",
                self._job_text("Python"),
            )

        self.assertTrue(update.matching_result.ok)
        self.assertTrue(self.state.is_match_current)
        gemini.assert_not_called()
        load_dotenv.assert_not_called()

    def test_missing_gemini_credentials_return_no_explanation(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("dotenv.load_dotenv"),
        ):
            response = generate_match_explanation(
                user_message="Explain the match.",
                state=self.state,
                registry=self.registry,
            )

        self.assertIsNone(response)

    def test_dotenv_loads_before_lazy_gemini_construction(self) -> None:
        events: list[str] = []
        provider = MockLLMProvider(
            [LLMResponse(text="Grounded explanation.", provider="mock", model="test")]
        )

        def load_environment() -> None:
            events.append("load_dotenv")

        def construct_provider():
            events.append("GeminiProvider")
            return provider

        with (
            mock.patch("dotenv.load_dotenv", side_effect=load_environment) as load_dotenv,
            mock.patch(
                "src.agents.gemini_provider.GeminiProvider",
                side_effect=construct_provider,
            ) as gemini,
        ):
            response = generate_match_explanation(
                user_message="Explain the match.",
                state=self.state,
                registry=self.registry,
            )

        self.assertEqual(events, ["load_dotenv", "GeminiProvider"])
        load_dotenv.assert_called_once_with()
        gemini.assert_called_once_with()
        self.assertIsNotNone(response)
        self.assertEqual(response.answer, "Grounded explanation.")

    def test_optional_explanation_uses_mock_provider_and_no_llm_tools(self) -> None:
        state = AgentState()
        candidate = CandidateProfile(
            source_filename="/private/resume.pdf",
            email="private@example.com",
            technical_skills=["Python"],
            field_pages={"technical_skills": [2]},
        )
        job = JobDescription(
            job_title="Backend Engineer",
            company="Example Co",
            mandatory_skills=["Python"],
            raw_text="Requirements: Python",
        )
        state.set_candidate(candidate)
        state.set_job(job)
        state.set_matching_result(match_candidate_to_job(candidate, job))
        provider = MockLLMProvider(
            [LLMResponse(text="Python is supported by the candidate.", provider="mock", model="test")]
        )

        response = generate_match_explanation(
            user_message="Explain the match.",
            state=state,
            registry=self.registry,
            provider=provider,
        )

        self.assertTrue(response.used_llm)
        self.assertEqual(response.answer, "Python is supported by the candidate.")
        self.assertEqual(response.citations[0].source_pages, [2])
        self.assertEqual(provider.requests[0].tools, [])
        context = provider.requests[0].system_instruction or ""
        self.assertNotIn("private@example.com", context)
        self.assertNotIn("/private/resume.pdf", context)
        self.assertIn("Python", context)


class TestStreamlitApplication(unittest.TestCase):
    def test_app_starts_on_dashboard_without_gemini_credentials(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with mock.patch.dict(os.environ, {}, clear=True):
            app = AppTest.from_file(str(app_path)).run()

        self.assertEqual(app.exception, [])
        self.assertEqual(app.title[0].value, "Dashboard")
