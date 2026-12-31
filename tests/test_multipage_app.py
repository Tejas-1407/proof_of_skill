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
    ASSISTANT_CITATIONS_KEY,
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
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.echarts_chart), 0)
        self.assertTrue(any("Ready when you are" in item.value for item in app.info))
        self.assertEqual(len(app.toggle), 1)

    def test_dashboard_shows_compact_insights_after_analysis(self) -> None:
        app = self._app()
        app.file_uploader[0].set_value(
            (
                "maya.pdf",
                _resume_pdf("Maya Lin\nSKILLS\nPython\n"),
                "application/pdf",
            )
        ).run()
        app.text_area[0].set_value(
            "Backend Engineer\nRequirements\n- Python, Kubernetes, FastAPI\n"
        ).run()

        self.assertEqual(app.exception, [])
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(len(app.echarts_chart), 1)
        self.assertIn("mandatory and preferred", app.echarts_chart[0].alt)
        self.assertTrue(
            any(
                page_link.label == "Explore skill evidence"
                for page_link in app.page_link
            )
        )
        self.assertTrue(
            any(
                page_link.label == "Open preparation roadmap"
                for page_link in app.page_link
            )
        )

    def test_sidebar_context_and_journey_highlight(self) -> None:
        app = self._app()
        self.assertTrue(
            any("Resume: Not loaded" in item.value for item in app.caption)
        )
        self.assertTrue(
            any("Match: Not available" in item.value for item in app.caption)
        )
        self.assertTrue(
            any("**Resume** → Job → Evidence → Prepare" in item.value for item in app.markdown)
        )

        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/job_analysis.py").run()
        self.assertTrue(any("Resume: Loaded" in item.value for item in app.caption))
        self.assertTrue(any("Match: Current" in item.value for item in app.caption))
        self.assertTrue(
            any("Resume → **Job** → Evidence → Prepare" in item.value for item in app.markdown)
        )
        self.assertTrue(any(item.value == "Backend Engineer" for item in app.subheader))

        app.switch_page("app_pages/assistant.py").run()
        self.assertTrue(
            any("Resume → Job → Evidence → **Prepare**" in item.value for item in app.markdown)
        )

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
        self.assertEqual(app.toggle[0].value, False)
        app.toggle[0].set_value(True).run()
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

        app.button(key="remove_resume").click().run()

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
        self.assertEqual(len(app.metric), 4)
        self.assertTrue(any("Resume: Loaded" in item.value for item in app.caption))
        self.assertTrue(any("Match: Current" in item.value for item in app.caption))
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
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.echarts_chart), 0)
        self.assertTrue(any("Resume: Not loaded" in item.value for item in app.caption))
        self.assertTrue(any("Match: Not available" in item.value for item in app.caption))
        self.assertTrue(any("Ready when you are" in item.value for item in app.info))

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
        self.assertEqual(len(app.metric), 4)
        self.assertTrue(any("Resume: Loaded" in item.value for item in app.caption))
        self.assertTrue(any("Match: Current" in item.value for item in app.caption))
        self.assertTrue(any("Python" in item.value for item in app.markdown))
        self.assertEqual(state.messages, [])
        self.assertFalse(app.session_state[ASSISTANT_CONSENT_KEY])

    def test_invalid_resume_replacement_does_not_keep_previous_dashboard_results(self) -> None:
        app = self._app()
        app.file_uploader[0].set_value(
            (
                "valid.pdf",
                _resume_pdf("Maya Lin\nSKILLS\nPython\n"),
                "application/pdf",
            )
        ).run()
        app.text_area[0].set_value(
            "Backend Engineer\nRequirements\n- Python\n"
        ).run()
        self.assertTrue(app.session_state[AGENT_STATE_KEY].is_match_current)

        app.file_uploader[0].set_value(
            ("corrupt.pdf", b"not a PDF", "application/pdf")
        ).run()

        state = app.session_state[AGENT_STATE_KEY]
        self.assertIsNone(state.candidate)
        self.assertIsNone(state.matching_result)
        self.assertFalse(state.is_match_current)
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.echarts_chart), 0)
        self.assertTrue(any("Resume: Failed" in item.value for item in app.markdown))
        self.assertTrue(any("Resume: Not loaded" in item.value for item in app.caption))
        self.assertTrue(any("Match: Not available" in item.value for item in app.caption))
        self.assertTrue(any("Resume analysis failed" in item.value for item in app.warning))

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
        candidate = CandidateProfile(
            name="Maya Lin",
            projects=[
                ProjectEntry(
                    name="OCEAS",
                    category="Software Engineering Course Project",
                    project_type="Team Project",
                    technologies=["React", "TypeScript", "Node.js"],
                    description=[
                        "Primary OCEAS summary.",
                        "Additional OCEAS detail.",
                        "Primary OCEAS summary.",
                    ],
                    raw_text=(
                        "RAW_PROJECT_BLOCK\nOCEAS\nReact, TypeScript, Node.js\n"
                        "Software Engineering Course Project\nGitHub\n"
                        "Primary OCEAS summary.\nAdditional OCEAS detail."
                    ),
                    source_pages=[1],
                ),
                ProjectEntry(
                    name="Instagram Ad Engagement Analysis",
                    category="Machine Learning Course Project",
                    technologies=["Python", "Scikit-learn", "XGBoost"],
                    description=["Primary Instagram project summary."],
                    raw_text="RAW_PROJECT_BLOCK\nGitHub\nPrimary Instagram project summary.",
                    source_pages=[1],
                ),
                ProjectEntry(
                    name="Simple Task Manager",
                    category="Personal Full-Stack Project",
                    status="In Progress",
                    technologies=["Flask", "Python", "SQLite"],
                    description=["Primary task manager summary."],
                    raw_text="RAW_PROJECT_BLOCK\nGitHub\nPrimary task manager summary.",
                    source_pages=[1],
                ),
            ],
        )
        state = AgentState()
        state.set_candidate(
            candidate,
            ResumeParseSummary(
                filename="resume.pdf",
                total_pages=1,
                extraction_status="success",
            ),
        )
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/resume_analysis.py").run()

        self.assertEqual(app.exception, [])
        displayed_text = "\n".join(
            [item.value for item in app.text]
            + [item.value for item in app.subheader]
            + [item.value for item in app.markdown]
            + [item.value for item in app.caption]
        )
        self.assertIn("Maya Lin", displayed_text)
        self.assertIn("OCEAS", displayed_text)
        self.assertIn("Instagram Ad Engagement Analysis", displayed_text)
        self.assertIn("Simple Task Manager", displayed_text)
        self.assertIn("Software Engineering Course Project · Team Project", displayed_text)
        self.assertIn("Personal Full-Stack Project · In Progress", displayed_text)
        self.assertEqual(displayed_text.count("Primary OCEAS summary."), 1)
        self.assertEqual(displayed_text.count("Additional OCEAS detail."), 1)
        self.assertNotIn("RAW_PROJECT_BLOCK", displayed_text)
        self.assertNotIn("GitHub", displayed_text)
        self.assertTrue(
            any(
                item.label == "Resume source details and page references"
                for item in app.expander
            )
        )
        self.assertEqual(
            sum(
                item.label == "Full description and source details"
                for item in app.expander
            ),
            3,
        )
        self.assertTrue(
            any("Source page(s): 1" in item.value for item in app.caption)
        )

    def test_job_page_displays_metadata_sections_and_raw_jd(self) -> None:
        app = self._app()
        state = _matched_state()
        state.job.job_title = "**Backend Engineer**"
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/job_analysis.py").run()

        self.assertEqual(app.exception, [])
        displayed_text = "\n".join(
            [item.value for item in app.text]
            + [item.value for item in app.subheader]
            + [item.value for item in app.markdown]
            + [item.value for item in app.caption]
        )
        self.assertIn("Backend Engineer", displayed_text)
        self.assertNotIn("**Backend Engineer**", displayed_text)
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
                    f"Extraction: {status.title()}" in item.value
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

    def test_skill_intelligence_shows_compact_evidence_and_filters(self) -> None:
        app = self._app()
        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/skill_intelligence.py").run()

        self.assertEqual(app.exception, [])
        self.assertEqual(len(app.echarts_chart), 0)
        self.assertEqual(len(app.metric), 3)
        self.assertTrue(
            any("Listed under project technologies" in item.value for item in app.caption)
        )
        self.assertTrue(
            any(
                "Missing resume evidence does not necessarily mean missing ability."
                in item.value
                for item in app.info
            )
        )

        app.segmented_control(key="skill_filter_priority").set_value("Preferred").run()
        preferred_skills = "\n".join(item.value for item in app.markdown)
        self.assertIn("SQL", preferred_skills)
        self.assertNotIn("Python", preferred_skills)
        app.segmented_control(key="skill_filter_priority").set_value("All").run()

        app.segmented_control(key="skill_filter_status").set_value("Matched").run()
        self.assertEqual(app.exception, [])
        self.assertTrue(
            any(item.value == "Skills mentioned in the resume" for item in app.subheader)
        )
        self.assertFalse(
            any(item.value == "Skills without matching evidence" for item in app.subheader)
        )

        app.checkbox(key="skill_filter_listed_only").check().run()
        self.assertEqual(app.exception, [])
        shown_skill_text = "\n".join(item.value for item in app.markdown)
        self.assertIn("Python", shown_skill_text)
        self.assertNotIn("FastAPI", shown_skill_text)

    def test_assistant_prompt_starter_uses_current_gaps(self) -> None:
        app = self._app()
        app.session_state[AGENT_STATE_KEY] = _matched_state()
        app.switch_page("app_pages/assistant.py").run()

        starter = next(
            button
            for button in app.button
            if button.key == "assistant_prompt_starter_0"
        )
        self.assertIn("Kubernetes", starter.label)
        starter.click().run()

        self.assertIn("Kubernetes", app.chat_input[0].value)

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

        state = AgentState()
        state.set_job(
            JobDescription(raw_text="A job description with unrecognized metadata.")
        )
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/job_analysis.py").run()
        self.assertTrue(
            any(
                "Company: Not identified from the provided text" in item.value
                for item in app.caption
            )
        )
        self.assertTrue(
            any("No responsibilities were extracted" in item.value for item in app.caption)
        )

    def test_empty_roadmap_shows_no_empty_tier_sections(self) -> None:
        app = self._app()
        app.switch_page("app_pages/roadmap.py").run()

        self.assertTrue(any("No current skill gaps" in item.value for item in app.info))
        self.assertFalse(
            any(item.value.startswith("Tier ") for item in app.subheader)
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
            if button.key == "dashboard_gap_mandatory_Kubernetes"
        )
        gap_button.click().run()

        self.assertEqual(app.title[0].value, "AI Career Assistant")
        self.assertEqual(
            app.chat_input[0].value,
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
        roadmap_text = "\n".join(
            [item.value for item in app.markdown]
            + [item.value for item in app.caption]
            + [item.value for item in app.text]
        )
        self.assertIn("Start with required skills", roadmap_text)
        self.assertIn("listed in the resume", roadmap_text)
        self.assertIn("Consider preferred skills", roadmap_text)
        self.assertTrue(
            any(
                item.value == "Tier 1 · Missing mandatory requirements"
                for item in app.subheader
            )
        )
        self.assertTrue(
            any(
                item.value == "Tier 2 · Listed skills without examples"
                for item in app.subheader
            )
        )
        self.assertTrue(
            any(
                item.value == "Tier 3 · Missing preferred requirements"
                for item in app.subheader
            )
        )
        self.assertTrue(any("Python" in item.value for item in app.markdown))
        discuss_buttons = [
            button for button in app.button if button.label.startswith("Discuss ")
        ]
        self.assertTrue(discuss_buttons[0].label.endswith("Kubernetes with the assistant"))
        discuss_buttons[0].click().run()

        self.assertEqual(app.title[0].value, "AI Career Assistant")
        self.assertEqual(
            app.chat_input[0].value,
            "How can I improve the evidence for Kubernetes?",
        )

    def test_assistant_requires_consent_and_labels_fallback(self) -> None:
        app = self._app()
        state = _matched_state()
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/assistant.py").run()

        self.assertEqual(app.exception, [])
        self.assertTrue(app.chat_input[0].disabled)
        self.assertTrue(
            any("Sent to Gemini after consent" in item.value for item in app.markdown)
        )
        self.assertTrue(any("Never sent" in item.value for item in app.markdown))
        self.assertEqual(len(app.json), 0)

        app.checkbox[0].check().run()
        self.assertFalse(app.chat_input[0].disabled)
        self.assertTrue(app.session_state[ASSISTANT_CONSENT_KEY])
        self.assertEqual(len(app.checkbox), 0)
        fastapi_match = next(
            match
            for match in state.matching_result.mandatory_matches
            if match.required_skill == "FastAPI"
        )
        response = AgentResponse(
            answer=(
                "[Fallback — deterministic summary] "
                "LLM provider unavailable (AuthenticationError): PRIVATE_PROVIDER_DETAIL"
            ),
            used_llm=False,
            provider="gemini",
            citations=fastapi_match.evidence,
            warnings=["Provider unavailable."],
            state=state,
        )
        def mock_fallback(*, user_message: str, state: AgentState, registry: object):
            state.messages.extend(
                [
                    ChatMessage(role="user", content=user_message.strip()),
                    ChatMessage(role="assistant", content=response.answer),
                ]
            )
            return response

        with mock.patch(
            "src.services.app_helpers.generate_match_explanation",
            side_effect=mock_fallback,
        ) as generate:
            app.chat_input[0].set_value(
                "Explain my skill coverage and the most important gaps."
            ).run()

        generate.assert_called_once()
        self.assertTrue(
            any("Deterministic fallback" in item.value for item in app.caption)
        )
        self.assertTrue(
            any(
                "deterministic coverage and evidence are still available"
                in item.value
                for item in app.markdown
            )
        )
        self.assertFalse(
            any("PRIVATE_PROVIDER_DETAIL" in item.value for item in app.markdown)
        )
        self.assertNotIn("PRIVATE_PROVIDER_DETAIL", state.messages[-1].content)
        self.assertTrue(
            any(
                "Explain my skill coverage and the most important gaps."
                in item.value
                for item in app.markdown
            )
        )
        self.assertFalse(any(item.label == "View evidence" for item in app.expander))
        self.assertEqual(
            app.session_state[ASSISTANT_CITATIONS_KEY][
                state.messages[-1].timestamp.isoformat()
            ],
            fastapi_match.evidence,
        )
        app.run()
        self.assertFalse(
            any("PRIVATE_PROVIDER_DETAIL" in item.value for item in app.markdown)
        )
        self.assertFalse(
            any("PRIVATE_PROVIDER_DETAIL" in item.value for item in app.warning)
        )

    def test_assistant_greeting_is_short_and_skips_unneeded_analysis(self) -> None:
        app = self._app()
        state = _matched_state()
        app.session_state[AGENT_STATE_KEY] = state
        app.session_state[ASSISTANT_CONSENT_KEY] = True
        app.switch_page("app_pages/assistant.py").run()

        with mock.patch(
            "src.services.app_helpers.generate_match_explanation"
        ) as generate:
            app.chat_input[0].set_value("hello").run()

        generate.assert_not_called()
        self.assertEqual(len(state.messages), 2)
        self.assertEqual(state.messages[0].content, "hello")
        self.assertIn("Hi!", state.messages[1].content)
        self.assertLess(len(state.messages[1].content), 100)
        self.assertTrue(any("Assistant reply" in item.value for item in app.caption))
        self.assertFalse(any(item.label == "View evidence" for item in app.expander))

    def test_assistant_gemini_response_and_multi_turn_history_render(self) -> None:
        app = self._app()
        state = _matched_state()
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/assistant.py").run()
        app.checkbox[0].check().run()
        self.assertTrue(app.session_state[ASSISTANT_CONSENT_KEY])
        self.assertEqual(len(app.checkbox), 0)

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
            app.chat_input[0].set_value("First question").run()
            self.assertTrue(any("Gemini response" in item.value for item in app.caption))
            self.assertTrue(any("First question" in item.value for item in app.markdown))
            self.assertTrue(
                any("First grounded answer." in item.value for item in app.markdown)
            )
            self.assertEqual(len(state.messages), 2)
            self.assertTrue(app.session_state[ASSISTANT_CONSENT_KEY])
            self.assertEqual(len(app.checkbox), 0)

            app.chat_input[0].set_value("Second question").run()
            self.assertTrue(any("First question" in item.value for item in app.markdown))
            self.assertTrue(
                any("First grounded answer." in item.value for item in app.markdown)
            )

        self.assertEqual(generate.call_count, 2)
        self.assertEqual(len(state.messages), 4)
        self.assertTrue(app.session_state[ASSISTANT_CONSENT_KEY])
        self.assertEqual(len(app.checkbox), 0)
        self.assertEqual(state.messages[-2].content, "Second question")
        self.assertTrue(any("Second question" in item.value for item in app.markdown))
        self.assertTrue(
            any("Second grounded answer." in item.value for item in app.markdown)
        )
        rendered_messages = [item.value for item in app.markdown]
        expected_order = [
            rendered_messages.index("First question"),
            rendered_messages.index("First grounded answer."),
            rendered_messages.index("Second question"),
            rendered_messages.index("Second grounded answer."),
        ]
        self.assertEqual(expected_order, sorted(expected_order))
        self.assertEqual(rendered_messages.count("First question"), 1)
        self.assertEqual(rendered_messages.count("First grounded answer."), 1)
        self.assertEqual(rendered_messages.count("Second question"), 1)
        self.assertEqual(rendered_messages.count("Second grounded answer."), 1)
        self.assertEqual(len(app.chat_message), 4)

    def test_assistant_revoke_consent_clears_history_and_blocks_requests(self) -> None:
        app = self._app()
        state = _matched_state()
        state.messages.extend(
            [
                ChatMessage(role="user", content="Earlier question"),
                ChatMessage(role="assistant", content="Earlier answer"),
            ]
        )
        app.session_state[AGENT_STATE_KEY] = state
        app.switch_page("app_pages/assistant.py").run()
        app.checkbox[0].check().run()

        def mock_turn(*, user_message: str, state: AgentState, registry: object):
            state.messages.extend(
                [
                    ChatMessage(role="user", content=user_message.strip()),
                    ChatMessage(role="assistant", content="Grounded answer."),
                ]
            )
            return AgentResponse(
                answer="Grounded answer.",
                used_llm=True,
                provider="gemini",
                state=state,
            )

        with mock.patch(
            "src.services.app_helpers.generate_match_explanation",
            side_effect=mock_turn,
        ) as generate:
            app.chat_input[0].set_value("First question").run()
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(len(state.messages), 4)

            app.button(key="assistant_revoke_consent").click().run()
            self.assertFalse(app.session_state[ASSISTANT_CONSENT_KEY])
            self.assertEqual(state.messages, [])
            self.assertTrue(app.chat_input[0].disabled)
            generate.assert_called_once()

            app.checkbox[0].check().run()
            app.chat_input[0].set_value("Follow-up after consent").run()
            self.assertEqual(generate.call_count, 2)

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
            app.chat_input[0].set_value("Explain this match.").run()

        self.assertTrue(
            any("Gemini is not configured" in warning.value for warning in app.warning)
        )
        self.assertFalse(
            any("GEMINI_API_KEY" in warning.value for warning in app.warning)
        )


if __name__ == "__main__":
    unittest.main()
