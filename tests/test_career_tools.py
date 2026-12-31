"""Unit tests for Proof-of-Skill tool wrappers and ToolRegistry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf
from pydantic import BaseModel, ConfigDict

from src.models.agent import AgentState
from src.parsers.resume_parser import ExtractionStatus, PageContent, ParsedResume
from src.tools.career_tools import (
    ToolRegistry,
    ToolResult,
    create_default_tool_registry,
)


class TestCareerTools(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temp_dir.name)
        self.registry = create_default_tool_registry()
        self.state = AgentState()

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def _create_text_pdf(self, name: str, text: str) -> Path:
        pdf_path = self.tmp_path / name
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), text)
            doc.save(pdf_path)
        return pdf_path

    def _create_scanned_pdf(self, name: str) -> Path:
        pdf_path = self.tmp_path / name
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pixmap.clear_with(200)
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
            doc.save(pdf_path)
        return pdf_path

    def _create_mixed_pdf(self, name: str, text: str) -> Path:
        pdf_path = self.tmp_path / name
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pixmap.clear_with(200)
        with pymupdf.open() as doc:
            p1 = doc.new_page()
            p1.insert_text((72, 72), text)
            p2 = doc.new_page()
            p2.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
            doc.save(pdf_path)
        return pdf_path

    def test_registry_specs_and_duplicate_registration(self) -> None:
        specs = self.registry.list_specs()
        self.assertEqual(
            [spec.name for spec in specs],
            ["analyze_resume", "analyze_job_description", "match_skills"],
        )
        self.assertIsNotNone(self.registry.get_spec("analyze_resume"))
        self.assertIsNone(self.registry.get_spec("nonexistent"))

        class DummyInput(BaseModel):
            model_config = ConfigDict(extra="forbid")

        with self.assertRaises(ValueError):
            self.registry.register(
                name="match_skills",
                description="Duplicate",
                input_model=DummyInput,
                handler=lambda _a, _s: ToolResult(ok=True, tool_name="match_skills"),
            )

    def test_unknown_tool_and_non_mapping_arguments(self) -> None:
        unknown = self.registry.execute("does_not_exist", {}, self.state)
        self.assertFalse(unknown.ok)
        self.assertEqual(unknown.error_type, "UnknownToolError")
        self.assertEqual(len(self.state.tool_history), 1)
        self.assertFalse(self.state.tool_history[0].ok)

        bad_args = self.registry.execute("analyze_job_description", ["not", "a", "dict"], self.state)  # type: ignore[arg-type]
        self.assertFalse(bad_args.ok)
        self.assertEqual(bad_args.error_type, "ValidationError")
        self.assertEqual(len(self.state.tool_history), 2)

    def test_unexpected_handler_exception_propagates(self) -> None:
        class DummyInput(BaseModel):
            model_config = ConfigDict(extra="forbid")

        registry = ToolRegistry()
        registry.register(
            name="boom",
            description="Raises an unexpected error.",
            input_model=DummyInput,
            handler=lambda _a, _s: (_ for _ in ()).throw(RuntimeError("bug in handler")),
        )

        with self.assertRaisesRegex(RuntimeError, "bug in handler"):
            registry.execute("boom", {}, self.state)

    def test_analyze_resume_success(self) -> None:
        pdf_path = self._create_text_pdf(
            "maya.pdf",
            "Maya Lin\nmaya@example.com\nSKILLS\nPython, SQL, Docker\n",
        )

        result = self.registry.execute(
            "analyze_resume",
            {"file_path": str(pdf_path)},
            self.state,
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.warnings, [])
        self.assertIsNotNone(result.data)
        self.assertEqual(result.data["resume_summary"]["extraction_status"], "success")
        self.assertEqual(result.data["candidate"]["name"], "Maya Lin")
        self.assertEqual(self.state.candidate_version, 1)
        self.assertIsNotNone(self.state.candidate)
        self.assertEqual(self.state.candidate.technical_skills, ["Python", "SQL", "Docker"])

    def test_analyze_resume_partial_preserves_data_and_reports_failed_pages(self) -> None:
        mocked_parsed = ParsedResume(
            filename="partial.pdf",
            total_pages=2,
            extracted_text="--- Page 1 ---\nJane Doe\nSKILLS\nPython, Pandas\n\n--- Page 2 ---",
            pages=[
                PageContent(page_number=1, text="Jane Doe\nSKILLS\nPython, Pandas"),
                PageContent(page_number=2, text="", error="FzErrorSyntax: bad stream"),
            ],
            extraction_status=ExtractionStatus.PARTIAL,
            message="Extraction failed on page(s) 2.",
            failed_pages={2: "FzErrorSyntax: bad stream"},
        )

        with mock.patch("src.tools.career_tools.parse_resume", return_value=mocked_parsed):
            result = self.registry.execute(
                "analyze_resume",
                {"file_path": "partial.pdf"},
                self.state,
            )

        self.assertTrue(result.ok)
        self.assertEqual(self.state.candidate_version, 1)
        self.assertEqual(self.state.candidate.name, "Jane Doe")
        self.assertEqual(self.state.resume_summary.failed_pages, {2: "FzErrorSyntax: bad stream"})
        joined_warnings = " ".join(result.warnings)
        self.assertIn("page 2", joined_warnings.casefold())
        self.assertIn("FzErrorSyntax", joined_warnings)

    def test_analyze_resume_partial_with_mixed_scanned_pdf(self) -> None:
        pdf_path = self._create_mixed_pdf(
            "mixed.pdf",
            "Alex Smith\nSKILLS\nPython, FastAPI\n",
        )

        result = self.registry.execute(
            "analyze_resume",
            {"file_path": str(pdf_path)},
            self.state,
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.data["resume_summary"]["extraction_status"], "partial")
        self.assertEqual(self.state.candidate.name, "Alex Smith")
        self.assertIn("OCR is not implemented", " ".join(result.warnings))

    def test_analyze_resume_empty_and_scanned_do_not_fabricate_candidate(self) -> None:
        empty_pdf = self.tmp_path / "empty.pdf"
        empty_pdf.write_bytes(b"")
        scanned_pdf = self._create_scanned_pdf("scanned.pdf")

        empty_res = self.registry.execute(
            "analyze_resume",
            {"file_path": str(empty_pdf)},
            self.state,
        )
        self.assertFalse(empty_res.ok)
        self.assertEqual(empty_res.error_type, "EmptyPDF")
        self.assertIsNone(empty_res.data["candidate"])
        self.assertEqual(empty_res.data["resume_summary"]["extraction_status"], "empty")
        self.assertIsNone(self.state.candidate)
        self.assertEqual(self.state.candidate_version, 0)

        scanned_res = self.registry.execute(
            "analyze_resume",
            {"file_path": str(scanned_pdf)},
            self.state,
        )
        self.assertFalse(scanned_res.ok)
        self.assertEqual(scanned_res.error_type, "ScannedPDF")
        self.assertIsNone(scanned_res.data["candidate"])
        self.assertEqual(scanned_res.data["resume_summary"]["extraction_status"], "scanned")
        self.assertIn("OCR is not implemented", " ".join(scanned_res.warnings))
        self.assertIsNone(self.state.candidate)
        self.assertEqual(self.state.candidate_version, 0)

    def test_empty_resume_after_valid_resume_clears_candidate_and_invalidates_match(self) -> None:
        valid_pdf = self._create_text_pdf("resume_a.pdf", "Maya Lin\nSKILLS\nPython, SQL\n")
        empty_pdf = self.tmp_path / "resume_b_empty.pdf"
        empty_pdf.write_bytes(b"")

        self.assertTrue(
            self.registry.execute("analyze_resume", {"file_path": str(valid_pdf)}, self.state).ok
        )
        self.assertTrue(
            self.registry.execute(
                "analyze_job_description",
                {"text": "Requirements\n- Python, SQL"},
                self.state,
            ).ok
        )
        match_a = self.registry.execute("match_skills", {}, self.state)
        self.assertTrue(match_a.ok)
        self.assertTrue(self.state.is_match_current)

        empty_res = self.registry.execute(
            "analyze_resume",
            {"file_path": str(empty_pdf)},
            self.state,
        )
        self.assertFalse(empty_res.ok)
        self.assertEqual(empty_res.error_type, "EmptyPDF")
        self.assertIsNone(empty_res.data["candidate"])
        self.assertIsNone(self.state.candidate)
        self.assertEqual(self.state.candidate_version, 2)
        self.assertEqual(self.state.resume_summary.filename, "resume_b_empty.pdf")
        self.assertEqual(self.state.resume_summary.extraction_status, "empty")
        self.assertIsNotNone(self.state.resume_summary.message)
        self.assertTrue(self.state.warnings)
        self.assertIsNone(self.state.matching_result)
        self.assertIsNone(self.state.matched_candidate_version)
        self.assertIsNone(self.state.matched_job_version)
        self.assertFalse(self.state.is_match_current)

        # Matching after failure must not reuse Resume A.
        blocked_match = self.registry.execute("match_skills", {}, self.state)
        self.assertFalse(blocked_match.ok)
        self.assertEqual(blocked_match.error_type, "MissingContextError")
        self.assertIsNone(self.state.matching_result)

    def test_scanned_resume_after_valid_resume_clears_candidate_and_allows_recovery(self) -> None:
        valid_pdf = self._create_text_pdf("resume_a.pdf", "Maya Lin\nSKILLS\nPython, SQL\n")
        scanned_pdf = self._create_scanned_pdf("resume_b_scanned.pdf")
        replacement_pdf = self._create_text_pdf("resume_c.pdf", "Alex Smith\nSKILLS\nPython\n")

        self.assertTrue(
            self.registry.execute("analyze_resume", {"file_path": str(valid_pdf)}, self.state).ok
        )
        self.assertTrue(
            self.registry.execute(
                "analyze_job_description",
                {"text": "Requirements\n- Python, SQL"},
                self.state,
            ).ok
        )
        self.assertTrue(self.registry.execute("match_skills", {}, self.state).ok)
        self.assertTrue(self.state.is_match_current)

        scanned_res = self.registry.execute(
            "analyze_resume",
            {"file_path": str(scanned_pdf)},
            self.state,
        )
        self.assertFalse(scanned_res.ok)
        self.assertEqual(scanned_res.error_type, "ScannedPDF")
        self.assertIsNone(scanned_res.data["candidate"])
        self.assertIsNone(self.state.candidate)
        self.assertEqual(self.state.candidate_version, 2)
        self.assertEqual(self.state.resume_summary.filename, "resume_b_scanned.pdf")
        self.assertEqual(self.state.resume_summary.extraction_status, "scanned")
        self.assertIn("OCR is not implemented", " ".join(scanned_res.warnings))
        self.assertIn("OCR is not implemented", " ".join(self.state.warnings))
        self.assertIsNone(self.state.matching_result)
        self.assertFalse(self.state.is_match_current)

        # Matching after scanned failure must not reuse Resume A.
        blocked_match = self.registry.execute("match_skills", {}, self.state)
        self.assertFalse(blocked_match.ok)
        self.assertEqual(blocked_match.error_type, "MissingContextError")

        # Subsequent valid upload establishes a new active candidate.
        recovered = self.registry.execute(
            "analyze_resume",
            {"file_path": str(replacement_pdf)},
            self.state,
        )
        self.assertTrue(recovered.ok)
        self.assertEqual(self.state.candidate_version, 3)
        self.assertEqual(self.state.candidate.name, "Alex Smith")
        self.assertEqual(self.state.resume_summary.filename, "resume_c.pdf")
        self.assertEqual(self.state.resume_summary.extraction_status, "success")
        self.assertFalse(self.state.is_match_current)

        match_c = self.registry.execute("match_skills", {}, self.state)
        self.assertTrue(match_c.ok)
        self.assertTrue(self.state.is_match_current)
        self.assertEqual(match_c.data["matching_result"]["overall_score"], 50.0)
        self.assertEqual(self.state.matched_candidate_version, 3)
        self.assertEqual(self.state.matched_job_version, 1)

    def test_corrupted_resume_after_valid_resume_clears_candidate_and_invalidates_match(self) -> None:
        valid_pdf = self._create_text_pdf("resume_a.pdf", "Maya Lin\nSKILLS\nPython\n")
        corrupt_pdf = self.tmp_path / "resume_b_corrupt.pdf"
        corrupt_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf data")

        self.assertTrue(
            self.registry.execute("analyze_resume", {"file_path": str(valid_pdf)}, self.state).ok
        )
        self.assertTrue(
            self.registry.execute(
                "analyze_job_description",
                {"text": "Requirements\n- Python"},
                self.state,
            ).ok
        )
        self.assertTrue(self.registry.execute("match_skills", {}, self.state).ok)
        self.assertTrue(self.state.is_match_current)

        failed = self.registry.execute("analyze_resume", {"file_path": str(corrupt_pdf)}, self.state)
        self.assertFalse(failed.ok)
        self.assertEqual(failed.error_type, "CorruptedPDFError")
        self.assertIsNone(self.state.candidate)
        self.assertIsNone(self.state.resume_summary)
        self.assertEqual(self.state.candidate_version, 2)
        self.assertIsNone(self.state.matching_result)
        self.assertFalse(self.state.is_match_current)
        self.assertTrue(self.state.warnings)

        blocked_match = self.registry.execute("match_skills", {}, self.state)
        self.assertFalse(blocked_match.ok)
        self.assertEqual(blocked_match.error_type, "MissingContextError")

    def test_analyze_resume_file_and_input_errors(self) -> None:
        missing = self.registry.execute(
            "analyze_resume",
            {"file_path": str(self.tmp_path / "missing.pdf")},
            self.state,
        )
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error_type, "FileNotFoundError")

        corrupt_pdf = self.tmp_path / "corrupt.pdf"
        corrupt_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf data")
        corrupt = self.registry.execute(
            "analyze_resume",
            {"file_path": str(corrupt_pdf)},
            self.state,
        )
        self.assertFalse(corrupt.ok)
        self.assertEqual(corrupt.error_type, "CorruptedPDFError")

        txt_file = self.tmp_path / "notes.txt"
        txt_file.write_text("hello", encoding="utf-8")
        wrong_ext = self.registry.execute(
            "analyze_resume",
            {"file_path": str(txt_file)},
            self.state,
        )
        self.assertFalse(wrong_ext.ok)
        self.assertEqual(wrong_ext.error_type, "ValueError")

        blank_path = self.registry.execute("analyze_resume", {"file_path": "   "}, self.state)
        self.assertFalse(blank_path.ok)
        self.assertEqual(blank_path.error_type, "ValidationError")

        non_str_path = self.registry.execute("analyze_resume", {"file_path": 123}, self.state)
        self.assertFalse(non_str_path.ok)
        self.assertEqual(non_str_path.error_type, "ValidationError")

        extra_field = self.registry.execute(
            "analyze_resume",
            {"file_path": "resume.pdf", "candidate": {"name": "Injected"}},
            self.state,
        )
        self.assertFalse(extra_field.ok)
        self.assertEqual(extra_field.error_type, "ValidationError")

    def test_analyze_job_description_validation_and_warnings(self) -> None:
        for bad_text in (None, 42, ["Python"], "", "   \n  "):
            res = self.registry.execute(
                "analyze_job_description",
                {"text": bad_text},
                self.state,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.error_type, "ValidationError")
            self.assertIsNone(self.state.job)

        extra_res = self.registry.execute(
            "analyze_job_description",
            {"text": "Requirements\n- Python", "mandatory_skills": ["Rust"]},
            self.state,
        )
        self.assertFalse(extra_res.ok)
        self.assertEqual(extra_res.error_type, "ValidationError")

        no_skills = self.registry.execute(
            "analyze_job_description",
            {"text": "General role with great teamwork."},
            self.state,
        )
        self.assertTrue(no_skills.ok)
        self.assertEqual(self.state.job_version, 1)
        self.assertTrue(no_skills.warnings)

        valid = self.registry.execute(
            "analyze_job_description",
            {"text": "Job Title: Backend Engineer\nRequirements\n- Python, SQL\nPreferred\n- Docker"},
            self.state,
        )
        self.assertTrue(valid.ok)
        self.assertEqual(self.state.job_version, 2)
        self.assertEqual(self.state.job.mandatory_skills, ["Python", "SQL"])
        self.assertEqual(self.state.job.preferred_skills, ["Docker"])

    def test_match_skills_requires_context_and_forbids_override_args(self) -> None:
        no_cand = self.registry.execute("match_skills", {}, self.state)
        self.assertFalse(no_cand.ok)
        self.assertEqual(no_cand.error_type, "MissingContextError")

        pdf_path = self._create_text_pdf("cand.pdf", "Maya Lin\nSKILLS\nPython\n")
        self.registry.execute("analyze_resume", {"file_path": str(pdf_path)}, self.state)

        no_job = self.registry.execute("match_skills", {}, self.state)
        self.assertFalse(no_job.ok)
        self.assertEqual(no_job.error_type, "MissingContextError")

        self.registry.execute(
            "analyze_job_description",
            {"text": "Requirements\n- Python, Rust"},
            self.state,
        )

        injected = self.registry.execute(
            "match_skills",
            {"overall_score": 100.0},
            self.state,
        )
        self.assertFalse(injected.ok)
        self.assertEqual(injected.error_type, "ValidationError")

    def test_end_to_end_matching_and_state_invalidation(self) -> None:
        pdf_1 = self._create_text_pdf("v1.pdf", "Maya Lin\nSKILLS\nPython, SQL\n")
        pdf_2 = self._create_text_pdf("v2.pdf", "Maya Lin\nSKILLS\nPython\n")

        self.assertTrue(
            self.registry.execute("analyze_resume", {"file_path": str(pdf_1)}, self.state).ok
        )
        self.assertTrue(
            self.registry.execute(
                "analyze_job_description",
                {"text": "Requirements\n- Python, SQL"},
                self.state,
            ).ok
        )

        match_1 = self.registry.execute("match_skills", None, self.state)
        self.assertTrue(match_1.ok)
        self.assertTrue(self.state.is_match_current)
        self.assertEqual(match_1.data["matching_result"]["overall_score"], 100.0)
        self.assertEqual(self.state.matched_candidate_version, 1)
        self.assertEqual(self.state.matched_job_version, 1)

        # Updating the job invalidates the old match.
        self.registry.execute(
            "analyze_job_description",
            {"text": "Requirements\n- Python, SQL, Rust"},
            self.state,
        )
        self.assertFalse(self.state.is_match_current)
        self.assertIsNone(self.state.matching_result)

        match_2 = self.registry.execute("match_skills", {}, self.state)
        self.assertTrue(match_2.ok)
        self.assertTrue(self.state.is_match_current)
        self.assertAlmostEqual(match_2.data["matching_result"]["overall_score"], 66.67, places=2)

        # Updating the candidate invalidates the old match.
        self.registry.execute("analyze_resume", {"file_path": str(pdf_2)}, self.state)
        self.assertFalse(self.state.is_match_current)
        self.assertIsNone(self.state.matching_result)
        self.assertEqual(self.state.candidate_version, 2)
        self.assertEqual(self.state.job_version, 2)

        match_3 = self.registry.execute("match_skills", {}, self.state)
        self.assertTrue(match_3.ok)
        self.assertTrue(self.state.is_match_current)
        self.assertAlmostEqual(match_3.data["matching_result"]["overall_score"], 33.33, places=2)

    def test_match_skills_warns_for_partial_resume_and_skillless_job(self) -> None:
        mocked_parsed = ParsedResume(
            filename="partial.pdf",
            total_pages=2,
            extracted_text="--- Page 1 ---\nJane Doe\nSKILLS\nPython\n\n--- Page 2 ---",
            pages=[
                PageContent(page_number=1, text="Jane Doe\nSKILLS\nPython"),
                PageContent(page_number=2, text="", error="FzErrorSyntax: bad stream"),
            ],
            extraction_status=ExtractionStatus.PARTIAL,
            message="Extraction failed on page(s) 2.",
            failed_pages={2: "FzErrorSyntax: bad stream"},
        )
        with mock.patch("src.tools.career_tools.parse_resume", return_value=mocked_parsed):
            self.registry.execute("analyze_resume", {"file_path": "partial.pdf"}, self.state)

        self.registry.execute(
            "analyze_job_description",
            {"text": "General role description without listed tools."},
            self.state,
        )
        result = self.registry.execute("match_skills", {}, self.state)

        self.assertTrue(result.ok)
        self.assertIsNone(result.data["matching_result"]["overall_score"])
        joined = " ".join(result.warnings).casefold()
        self.assertIn("no recognizable skills", joined)
        self.assertIn("partially extracted resume", joined)


if __name__ == "__main__":
    unittest.main()
