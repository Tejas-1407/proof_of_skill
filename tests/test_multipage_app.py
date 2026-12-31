"""Offline tests for the native multipage Streamlit application."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pymupdf
from streamlit.testing.v1 import AppTest

from app_pages.assistant_context import _request_preview
from app_pages.state import (
    ASSISTANT_CONSENT_KEY,
    ASSISTANT_CONSENT_WIDGET_KEY,
    ASSISTANT_QUESTION_DRAFT_KEY,
    ASSISTANT_QUESTION_WIDGET_KEY,
    JOB_TEXT_KEY,
    JOB_TEXT_WIDGET_KEY,
    RESET_UPLOAD_WIDGET_KEY,
    RESUME_BYTES_KEY,
    RESUME_FILENAME_KEY,
    RESUME_UPLOAD_WIDGET_KEY,
    RESUME_WIDGET_HAS_FILE_KEY,
    capture_dashboard_drafts,
    initialize_page_state,
    reset_assistant_consent,
)
from src.agents.mock_provider import MockLLMProvider
from src.agents.orchestrator import (
    CareerOrchestrator,
    DEFAULT_SYSTEM_INSTRUCTION,
    _build_state_context,
    build_llm_system_instruction,
)
from src.models.agent import AgentResponse, AgentState, ChatMessage, ResumeParseSummary
from src.models.candidate import CandidateProfile, ProjectEntry
from src.models.job_description import JobDescription
from src.models.llm import LLMResponse
from src.models.matching import SkillEvidence
from src.services.app_helpers import (
    AGENT_STATE_KEY,
    PROCESSED_JOB_TEXT_KEY,
    UPLOAD_FINGERPRINT_KEY,
)
from src.services.skill_matcher import match_candidate_to_job
from src.tools.career_tools import create_default_tool_registry

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _matched_state(
    *,
    extraction_status: str = "success",
) -> AgentState:
    state = AgentState()
    candidate = CandidateProfile(
        name="Maya Lin",
        email="maya@example.test",
        source_filename="resume.pdf",
        technical_skills=["Python"],
        field_pages={"name": [1], "technical_skills": [1]},
        projects=[
            ProjectEntry(
                name="API platform",
                technologies=["FastAPI"],
                description=["Built a service."],
                raw_text="API platform using FastAPI",
                source_pages=[2],
            )
        ],
    )
    state.set_candidate(
        candidate,
        ResumeParseSummary(
            filename="resume.pdf",
            total_pages=2,
            extraction_status=extraction_status,  # type: ignore[arg-type]
            message="Some pages could not be read." if extraction_status == "partial" else None,
        ),
    )
    state.set_job(
        JobDescription(
            job_title="Backend Engineer",
            company="Example Co",
            mandatory_skills=["Python", "FastAPI", "Kubernetes"],
            preferred_skills=["SQL"],
            responsibilities=["Build services."],
            qualifications=["Experience with APIs."],
            raw_text="Backend Engineer\nRequirements\nPython, FastAPI, Kubernetes, SQL",
        )
    )
    state.set_matching_result(match_candidate_to_job(state.candidate, state.job))
    return state


def _resume_pdf(text: str) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        return document.tobytes()


class TestMultipageState(unittest.TestCase):
    def test_dashboard_drafts_survive_page_widget_cleanup(self) -> None:
        session_state: dict[str, object] = {}
        initialize_page_state(session_state)
        upload = SimpleNamespace(name="maya.pdf", getvalue=lambda: b"%PDF bytes")
        session_state[RESUME_UPLOAD_WIDGET_KEY] = upload
        session_state[JOB_TEXT_WIDGET_KEY] = "Backend Engineer"
        session_state[ASSISTANT_QUESTION_WIDGET_KEY] = "Explain FastAPI."

        capture_dashboard_drafts(session_state)

        self.assertEqual(session_state[RESUME_BYTES_KEY], b"%PDF bytes")
        self.assertEqual(session_state[RESUME_FILENAME_KEY], "maya.pdf")
        self.assertEqual(session_state[JOB_TEXT_KEY], "Backend Engineer")
        self.assertEqual(
            session_state[ASSISTANT_QUESTION_DRAFT_KEY],
            "Explain FastAPI.",
        )

    def test_removed_upload_widget_is_not_recaptured_and_consent_resets(self) -> None:
        session_state: dict[str, object] = {
            RESUME_BYTES_KEY: None,
            RESET_UPLOAD_WIDGET_KEY: True,
            RESUME_UPLOAD_WIDGET_KEY: SimpleNamespace(
                name="old.pdf",
                getvalue=lambda: b"old upload",
            ),
            ASSISTANT_CONSENT_KEY: True,
            ASSISTANT_CONSENT_WIDGET_KEY: True,
        }

        capture_dashboard_drafts(session_state)
        reset_assistant_consent(session_state)

        self.assertNotIn(RESUME_UPLOAD_WIDGET_KEY, session_state)
        self.assertIsNone(session_state[RESUME_BYTES_KEY])
        self.assertFalse(session_state[ASSISTANT_CONSENT_KEY])
        self.assertNotIn(ASSISTANT_CONSENT_WIDGET_KEY, session_state)

    def test_native_uploader_clear_clears_persisted_upload(self) -> None:
        session_state: dict[str, object] = {
            RESUME_BYTES_KEY: b"old pdf",
            RESUME_FILENAME_KEY: "old.pdf",
            RESUME_WIDGET_HAS_FILE_KEY: True,
            RESUME_UPLOAD_WIDGET_KEY: None,
        }

        capture_dashboard_drafts(session_state)

        self.assertIsNone(session_state[RESUME_BYTES_KEY])
        self.assertIsNone(session_state[RESUME_FILENAME_KEY])
        self.assertFalse(session_state[RESUME_WIDGET_HAS_FILE_KEY])


class TestMultipageApplication(unittest.TestCase):
    def _app(self) -> AppTest:
        return AppTest.from_file(str(APP_PATH)).run()

    def test_native_navigation_renders_all_six_pages(self) -> None:
        app = self._app()
        self.assertEqual(app.exception, [])
        self.assertEqual([title.value for title in app.title], ["Dashboard"])

        pages = (
            ("app_pages/resume_analysis.py", "Resume Analysis"),
            ("app_pages/job_analysis.py", "Job Analysis"),
            ("app_pages/skill_intelligence.py", "Skill Intelligence"),
            ("app_pages/assistant.py", "AI Career Assistant"),
            ("app_pages/roadmap.py", "Preparation Roadmap"),
            ("app_pages/dashboard.py", "Dashboard"),
        )
        for page_path, title in pages:
            app.switch_page(page_path).run()
            self.assertEqual(app.exception, [], page_path)
            self.assertEqual(app.title[0].value, title)

    def test_dashboard_renders_components_and_native_coverage_chart(self) -> None:
        app = self._app()

        self.assertEqual(app.exception, [])
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(len(app.echarts_chart), 1)
        self.assertIn("mandatory and preferred", app.echarts_chart[0].alt)
        self.assertGreaterEqual(
            sum("badge[" in item.value for item in app.markdown),
            3,
        )
        self.assertTrue(any("Analysis needed" in item.value for item in app.info))

    def test_dashboard_inputs_persist_invalidate_match_and_revoke_consent(self) -> None:
        app = self._app()
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "resume.pdf"
            with pymupdf.open() as document:
                page = document.new_page()
                page.insert_text((72, 72), "Maya Lin\nSKILLS\nPython\n")
                document.save(pdf_path)
            pdf_bytes = pdf_path.read_bytes()

        app.session_state[RESUME_BYTES_KEY] = pdf_bytes
        app.session_state[RESUME_FILENAME_KEY] = "maya.pdf"
        app.session_state[JOB_TEXT_KEY] = (
            "Backend Engineer\nRequirements\n- Python\n"
        )
        app.session_state[JOB_TEXT_WIDGET_KEY] = app.session_state[JOB_TEXT_KEY]
        app.run()

        state = app.session_state[AGENT_STATE_KEY]
        self.assertTrue(state.is_match_current)
        first_fingerprint = app.session_state[UPLOAD_FINGERPRINT_KEY]
        self.assertIsNotNone(first_fingerprint)

        app.session_state[ASSISTANT_CONSENT_KEY] = True
        app.session_state[ASSISTANT_CONSENT_WIDGET_KEY] = True
        app.session_state[JOB_TEXT_WIDGET_KEY] = (
            "Backend Engineer\nRequirements\n- SQL\n"
        )
        app.run()

        self.assertTrue(state.is_match_current)
        self.assertEqual(state.job.mandatory_skills, ["SQL"])
        self.assertEqual(
            [item.skill for item in state.matching_result.missing_mandatory_skills],
            ["SQL"],
        )
        self.assertEqual(app.session_state[UPLOAD_FINGERPRINT_KEY], first_fingerprint)
        self.assertFalse(app.session_state[ASSISTANT_CONSENT_KEY])
        self.assertNotIn(ASSISTANT_CONSENT_WIDGET_KEY, app.session_state)

        with mock.patch(
            "src.services.app_helpers.process_application_inputs"
        ) as process_inputs:
            app.switch_page("app_pages/resume_analysis.py").run()
        process_inputs.assert_not_called()
        self.assertEqual(app.session_state[RESUME_BYTES_KEY], pdf_bytes)
        self.assertEqual(
            app.session_state[JOB_TEXT_KEY],
            "Backend Engineer\nRequirements\n- SQL\n",
        )
        app.switch_page("app_pages/dashboard.py").run()
        self.assertEqual(
            app.text_area[0].value,
            "Backend Engineer\nRequirements\n- SQL\n",
        )

    def test_remove_current_resume_clears_match_but_preserves_job(self) -> None:
        app = self._app()
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "resume.pdf"
            with pymupdf.open() as document:
                page = document.new_page()
                page.insert_text((72, 72), "Maya Lin\nSKILLS\nPython\n")
                document.save(pdf_path)

            app.session_state[RESUME_BYTES_KEY] = pdf_path.read_bytes()
        app.session_state[RESUME_FILENAME_KEY] = "maya.pdf"
        app.session_state[JOB_TEXT_KEY] = (
            "Backend Engineer\nRequirements\n- Python\n"
        )
        app.session_state[JOB_TEXT_WIDGET_KEY] = app.session_state[JOB_TEXT_KEY]
        app.run()
        self.assertTrue(app.session_state[AGENT_STATE_KEY].is_match_current)
        app.session_state[ASSISTANT_CONSENT_KEY] = True

        app.button[0].click().run()

        state = app.session_state[AGENT_STATE_KEY]
        self.assertIsNone(state.candidate)
        self.assertIsNone(state.matching_result)
        self.assertIsNotNone(state.job)
        self.assertIsNone(app.session_state[RESUME_BYTES_KEY])
        self.assertIsNone(app.session_state[UPLOAD_FINGERPRINT_KEY])
        self.assertFalse(app.session_state[ASSISTANT_CONSENT_KEY])

    def test_native_uploader_clear_invalidates_resume_match_and_consent(self) -> None:
        app = self._app()
        pdf_bytes = _resume_pdf("Maya Lin\nSKILLS\nPython\n")
        app.file_uploader[0].set_value(("maya.pdf", pdf_bytes, "application/pdf")).run()
        app.text_area[0].set_value(
            "Backend Engineer\nRequirements\n- Python\n"
        ).run()

        state = app.session_state[AGENT_STATE_KEY]
        self.assertTrue(state.is_match_current)
        self.assertEqual(app.session_state[RESUME_BYTES_KEY], pdf_bytes)
        app.session_state[ASSISTANT_CONSENT_KEY] = True
        app.session_state[ASSISTANT_CONSENT_WIDGET_KEY] = True

        app.file_uploader[0].set_value(None).run()

        self.assertIsNone(app.session_state[RESUME_BYTES_KEY])
        self.assertIsNone(app.session_state[RESUME_FILENAME_KEY])
        self.assertIsNone(state.candidate)
        self.assertIsNone(state.matching_result)
        self.assertIsNotNone(state.job)
        self.assertFalse(app.session_state[ASSISTANT_CONSENT_KEY])
        self.assertNotIn(ASSISTANT_CONSENT_WIDGET_KEY, app.session_state)
        self.assertIsNone(app.session_state[UPLOAD_FINGERPRINT_KEY])

    def test_replacing_resume_processes_new_file_and_revokes_consent(self) -> None:
        app = self._app()
        first_pdf = _resume_pdf("Maya Lin\nSKILLS\nPython\n")
        second_pdf = _resume_pdf("Jordan Reed\nSKILLS\nJava\n")
        app.file_uploader[0].set_value(("maya.pdf", first_pdf, "application/pdf")).run()
        app.text_area[0].set_value(
            "Backend Engineer\nRequirements\n- Python\n- Java\n"
        ).run()

        state = app.session_state[AGENT_STATE_KEY]
        first_fingerprint = app.session_state[UPLOAD_FINGERPRINT_KEY]
        self.assertTrue(state.is_match_current)
        state.messages.append(ChatMessage(role="assistant", content="Old resume context"))
        app.session_state[ASSISTANT_CONSENT_KEY] = True

        app.file_uploader[0].set_value(
            ("jordan.pdf", second_pdf, "application/pdf")
        ).run()

        self.assertEqual(app.session_state[RESUME_BYTES_KEY], second_pdf)
        self.assertEqual(app.session_state[RESUME_FILENAME_KEY], "jordan.pdf")
        self.assertNotEqual(app.session_state[UPLOAD_FINGERPRINT_KEY], first_fingerprint)
        self.assertIn("Java", state.candidate.technical_skills)
        self.assertNotIn("Python", state.candidate.technical_skills)
        self.assertTrue(state.is_match_current)
        self.assertEqual(state.messages, [])
        self.assertFalse(app.session_state[ASSISTANT_CONSENT_KEY])

    def test_corrupted_pdf_shows_failed_status_and_error(self) -> None:
        app = self._app()
        app.session_state[RESUME_BYTES_KEY] = b"not a PDF"
        app.session_state[RESUME_FILENAME_KEY] = "corrupt.pdf"

        app.run()

        self.assertTrue(any("Resume: Failed" in item.value for item in app.markdown))
        self.assertTrue(
            any("Resume analysis failed" in item.value for item in app.warning)
        )

    def test_resume_page_displays_complete_profile_and_provenance(self) -> None:
        app = self._app()
        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/resume_analysis.py").run()

        self.assertEqual(app.exception, [])
        displayed_text = "\n".join(item.value for item in app.text)
        self.assertIn("Maya Lin", displayed_text)
        self.assertIn("API platform", displayed_text)
        self.assertIn("Built a service.", displayed_text)
        self.assertIn("FastAPI", displayed_text)
        self.assertTrue(any(item.label == "All field page provenance" for item in app.expander))

    def test_job_page_displays_metadata_sections_and_raw_jd(self) -> None:
        app = self._app()
        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/job_analysis.py").run()

        self.assertEqual(app.exception, [])
        displayed_text = "\n".join(item.value for item in app.text)
        self.assertIn("Backend Engineer", displayed_text)
        self.assertIn("Example Co", displayed_text)
        self.assertTrue(any(item.label == "Raw job description" for item in app.expander))
        self.assertTrue(any("Kubernetes" in item.value for item in app.markdown))

    def test_resume_page_handles_partial_empty_scanned_and_corrupt_states(self) -> None:
        app = self._app()
        for status in ("partial", "empty", "scanned"):
            state = AgentState(
                resume_summary=ResumeParseSummary(
                    filename="resume.pdf",
                    total_pages=2,
                    extraction_status=status,  # type: ignore[arg-type]
                    message="Some pages could not be read." if status == "partial" else None,
                )
            )
            app.session_state[AGENT_STATE_KEY] = state
            app.switch_page("app_pages/resume_analysis.py").run()

            self.assertEqual(app.exception, [])
            self.assertTrue(
                any(
                    f"Resume: {status.title()}" in item.value
                    for item in app.markdown
                )
            )
            self.assertTrue(
                any("Candidate profile unavailable" in item.value for item in app.info)
            )
        corrupt_state = AgentState(warnings=["The uploaded PDF could not be opened."])
        app.session_state[AGENT_STATE_KEY] = corrupt_state
        app.switch_page("app_pages/resume_analysis.py").run()
        self.assertTrue(
            any("could not be opened" in item.value for item in app.warning)
        )

    def test_skill_intelligence_integrates_native_charts_and_evidence(self) -> None:
        app = self._app()
        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/skill_intelligence.py").run()

        self.assertEqual(app.exception, [])
        self.assertEqual(len(app.echarts_chart), 2)
        self.assertIn("matched", app.echarts_chart[0].alt)
        self.assertIn("evidence source", app.echarts_chart[1].alt.casefold())
        self.assertTrue(
            any("source page(s): 2" in item.value.casefold() for item in app.caption)
        )
        self.assertTrue(
            any("Project-Derived" in item.value for item in app.markdown)
        )
        self.assertTrue(
            any(
                "Missing resume evidence does not necessarily mean missing ability."
                in item.value
                for item in app.info
            )
        )

    def test_empty_skill_intelligence_and_job_analysis_states_render(self) -> None:
        app = self._app()
        app.switch_page("app_pages/skill_intelligence.py").run()
        self.assertTrue(
            any("Current match unavailable" in item.value for item in app.info)
        )

        app.switch_page("app_pages/job_analysis.py").run()
        self.assertTrue(
            any("No job description analyzed" in item.value for item in app.info)
        )

    def test_dashboard_gap_button_opens_assistant_for_selected_skill(self) -> None:
        app = self._app()
        app.file_uploader[0].set_value(
            (
                "maya.pdf",
                _resume_pdf("Maya Lin\nSKILLS\nPython\n"),
                "application/pdf",
            )
        ).run()
        app.text_area[0].set_value(
            "Backend Engineer\nRequirements\n- Python\n- Kubernetes\n"
        ).run()

        gap_button = next(
            button
            for button in app.button
            if button.label == "Discuss Kubernetes with the assistant"
        )
        gap_button.click().run()

        self.assertEqual(app.title[0].value, "AI Career Assistant")
        self.assertEqual(
            app.text_area[0].value,
            "How can I improve the evidence for Kubernetes?",
        )

    def test_roadmap_prioritizes_mandatory_gaps_and_opens_assistant_focus(self) -> None:
        app = self._app()
        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/roadmap.py").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(
            any("Personalized learning plans" in item.value for item in app.info)
        )
        discuss_buttons = [
            button for button in app.button if button.label.startswith("Discuss ")
        ]
        self.assertTrue(discuss_buttons[0].label.endswith("Kubernetes with the assistant"))
        discuss_buttons[0].click().run()

        self.assertEqual(app.title[0].value, "AI Career Assistant")
        self.assertEqual(
            app.text_area[0].value,
            "How can I improve the evidence for Kubernetes?",
        )

    def test_assistant_requires_consent_and_labels_fallback(self) -> None:
        app = self._app()
        state = _matched_state()
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/assistant.py").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(app.button[0].disabled)
        self.assertTrue(any("Exact request data" in item.label for item in app.expander))

        app.checkbox[0].check().run()
        self.assertFalse(app.button[0].disabled)
        self.assertTrue(app.session_state[ASSISTANT_CONSENT_KEY])
        response = AgentResponse(
            answer="Fallback summary: Python has direct evidence.",
            used_llm=False,
            provider="gemini",
            citations=[
                SkillEvidence(
                    source="technical_skills",
                    text="Python",
                    source_pages=[1],
                )
            ],
            warnings=["Provider unavailable."],
            state=state,
        )
        with mock.patch(
            "src.services.app_helpers.generate_match_explanation",
            return_value=response,
        ) as generate:
            app.button[0].click().run()

        generate.assert_called_once()
        self.assertTrue(
            any("Deterministic fallback" in warning.value for warning in app.warning)
        )
        self.assertTrue(any("Fallback summary" in item.value for item in app.markdown))
        self.assertTrue(
            any(
                "Explain my skill coverage and the most important gaps."
                in item.value
                for item in app.markdown
            )
        )
        self.assertTrue(any("Source page(s): 1" in item.value for item in app.caption))

    def test_assistant_gemini_response_and_multi_turn_history_render(self) -> None:
        app = self._app()
        state = _matched_state()
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/assistant.py").run()
        app.text_area[0].set_value("First question").run()
        app.checkbox[0].check().run()

        answers = iter(("First grounded answer.", "Second grounded answer."))

        def mock_turn(*, user_message: str, state: AgentState, registry: object):
            answer = next(answers)
            state.messages.extend(
                [
                    ChatMessage(role="user", content=user_message.strip()),
                    ChatMessage(role="assistant", content=answer),
                ]
            )
            return AgentResponse(
                answer=answer,
                used_llm=True,
                provider="gemini",
                state=state,
            )

        with mock.patch(
            "src.services.app_helpers.generate_match_explanation",
            side_effect=mock_turn,
        ) as generate:
            app.button[0].click().run()
            self.assertTrue(any("Gemini response" in item.value for item in app.success))
            self.assertTrue(any("First question" in item.value for item in app.markdown))
            self.assertTrue(
                any("First grounded answer." in item.value for item in app.markdown)
            )
            self.assertEqual(len(state.messages), 2)

            app.text_area[0].set_value("Second question").run()
            self.assertTrue(any("First question" in item.value for item in app.markdown))
            self.assertTrue(
                any("First grounded answer." in item.value for item in app.markdown)
            )
            app.button[0].click().run()

        self.assertEqual(generate.call_count, 2)
        self.assertEqual(len(state.messages), 4)
        self.assertEqual(state.messages[-2].content, "Second question")
        self.assertTrue(any("Second question" in item.value for item in app.markdown))
        self.assertTrue(
            any("Second grounded answer." in item.value for item in app.markdown)
        )

    def test_assistant_missing_configuration_is_graceful_and_request_preview_is_minimized(
        self,
    ) -> None:
        state = _matched_state()
        state.candidate.phone = "+1 555 010 1234"
        state.candidate.linkedin = "https://linkedin.example/private"
        state.candidate.github = "https://github.example/private"
        state.candidate.projects[0].raw_text = "PRIVATE RAW RESUME BODY"
        state.job.raw_text = "PRIVATE RAW JOB DESCRIPTION"
        state.messages.append(ChatMessage(role="user", content="Earlier question"))
        preview = _request_preview(state, "How do I improve this gap?")
        preview_text = json.dumps(preview)

        self.assertIn("How do I improve this gap?", preview_text)
        self.assertIn("source_pages", preview_text)
        self.assertNotIn("maya@example.test", preview_text)
        self.assertNotIn("Maya Lin", preview_text)
        self.assertNotIn("+1 555 010 1234", preview_text)
        self.assertNotIn("linkedin.example/private", preview_text)
        self.assertNotIn("github.example/private", preview_text)
        self.assertNotIn("resume.pdf", preview_text)
        self.assertNotIn("PRIVATE RAW RESUME BODY", preview_text)
        self.assertNotIn("PRIVATE RAW JOB DESCRIPTION", preview_text)
        self.assertNotIn("Backend Engineer\nRequirements", preview_text)
        self.assertEqual(preview["tools"], [])
        self.assertEqual(
            preview["system_instruction"],
            build_llm_system_instruction(state),
        )
        self.assertEqual(
            preview["system_instruction"],
            f"{DEFAULT_SYSTEM_INSTRUCTION}\n\n{_build_state_context(state)}",
        )

        provider = MockLLMProvider(
            [
                LLMResponse(
                    text="Grounded explanation.",
                    provider="mock",
                    model="mock",
                )
            ]
        )
        CareerOrchestrator(
            provider,
            create_default_tool_registry(),
            allowed_tools=[],
        ).run_turn("How do I improve this gap?", state)
        sent_request = provider.requests[0]
        self.assertEqual(
            sent_request.system_instruction,
            preview["system_instruction"],
        )
        self.assertEqual(
            [message.content for message in sent_request.messages],
            ["Earlier question", "How do I improve this gap?"],
        )
        self.assertEqual(sent_request.tools, [])

        app = self._app()
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/assistant.py").run()
        app.checkbox[0].check().run()
        with mock.patch(
            "src.services.app_helpers.generate_match_explanation",
            return_value=None,
        ):
            app.button[0].click().run()

        self.assertTrue(
            any("Gemini is not configured" in warning.value for warning in app.warning)
        )


if __name__ == "__main__":
    unittest.main()
