"""Unit tests for the PDF resume parser."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from src.parsers.resume_parser import (
    CorruptedPDFError,
    EncryptedPDFError,
    ExtractionStatus,
    ParsedResume,
    parse_resume,
)


def _create_image_pixmap(width: int = 20, height: int = 20) -> pymupdf.Pixmap:
    """Create a small solid RGB pixmap in memory using PyMuPDF."""
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(200)
    return pixmap


class TestResumeParser(unittest.TestCase):
    """Test suite covering valid, empty, scanned, corrupted, and invalid PDFs."""

    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temp_dir.name)

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def _create_pdf(self, name: str, pages_text: list[str | None]) -> Path:
        """Create a text PDF with one page per entry (None creates a blank page)."""
        pdf_path = self.tmp_path / name
        with pymupdf.open() as doc:
            for text in pages_text:
                page = doc.new_page()
                if text is not None:
                    page.insert_text((72, 72), text)
            doc.save(pdf_path)
        return pdf_path

    def _create_scanned_pdf(self, name: str, page_count: int = 1) -> Path:
        """Create a PDF containing embedded images and no selectable text."""
        pdf_path = self.tmp_path / name
        pixmap = _create_image_pixmap()
        with pymupdf.open() as doc:
            for _ in range(page_count):
                page = doc.new_page()
                page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
            doc.save(pdf_path)
        return pdf_path

    def _create_form_xobject_image_pdf(self, name: str) -> Path:
        """Create a PDF whose image lives inside nested Form XObjects."""
        pdf_path = self.tmp_path / name
        with pymupdf.open() as doc:
            page = doc.new_page(width=200, height=200)
            parent_ref = doc.xref_get_key(page.xref, "Parent")[1]

            img_xref = doc.get_new_xref()
            doc.update_object(
                img_xref,
                "<< /Type /XObject /Subtype /Image /Width 2 /Height 2 "
                "/ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
            )
            doc.update_stream(img_xref, b"\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\x00")

            inner_form_xref = doc.get_new_xref()
            doc.update_object(
                inner_form_xref,
                "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] "
                f"/Resources << /XObject << /Im1 {img_xref} 0 R >> >> >>",
            )
            doc.update_stream(inner_form_xref, b"q 100 0 0 100 0 0 cm /Im1 Do Q")

            outer_form_xref = doc.get_new_xref()
            doc.update_object(
                outer_form_xref,
                "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] "
                f"/Resources << /XObject << /FmInner {inner_form_xref} 0 R >> >> >>",
            )
            doc.update_stream(outer_form_xref, b"/FmInner Do")

            content_xref = doc.get_new_xref()
            doc.update_object(content_xref, "<<>>")
            doc.update_stream(content_xref, b"q 1 0 0 1 20 20 cm /FmOuter Do Q")

            doc.update_object(
                page.xref,
                f"<< /Type /Page /Parent {parent_ref} /MediaBox [0 0 200 200] "
                f"/Resources << /XObject << /FmOuter {outer_form_xref} 0 R >> >> "
                f"/Contents {content_xref} 0 R >>",
            )
            doc.save(pdf_path)
        return pdf_path

    def _create_inline_image_pdf(self, name: str) -> Path:
        """Create a PDF containing an inline image (BI/ID/EI) with no XObject."""
        pdf_path = self.tmp_path / name
        with pymupdf.open() as doc:
            page = doc.new_page(width=200, height=200)
            parent_ref = doc.xref_get_key(page.xref, "Parent")[1]
            content_xref = doc.get_new_xref()
            doc.update_object(content_xref, "<<>>")
            doc.update_stream(
                content_xref,
                b"q 100 0 0 100 20 20 cm "
                b"BI /W 2 /H 2 /CS /RGB /BPC 8 ID "
                b"\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\x00 "
                b"EI Q\n",
            )
            doc.update_object(
                page.xref,
                f"<< /Type /Page /Parent {parent_ref} /MediaBox [0 0 200 200] "
                f"/Contents {content_xref} 0 R >>",
            )
            doc.save(pdf_path)
        return pdf_path

    def test_extracts_multipage_resume_preserving_boundaries(self) -> None:
        pdf_path = self._create_pdf(
            "jane_doe.pdf",
            [
                "Jane Doe\nSenior Python Engineer",
                "Experience\nBuilt ETL pipelines with Pandas",
            ],
        )

        result = parse_resume(pdf_path)

        self.assertIsInstance(result, ParsedResume)
        self.assertEqual(result.filename, "jane_doe.pdf")
        self.assertEqual(result.total_pages, 2)
        self.assertEqual(result.extraction_status, ExtractionStatus.SUCCESS)
        self.assertIsNone(result.message)

        self.assertEqual(len(result.pages), 2)
        self.assertEqual(result.pages[0].page_number, 1)
        self.assertIn("Jane Doe", result.pages[0].text)
        self.assertFalse(result.pages[0].has_images)

        self.assertEqual(result.pages[1].page_number, 2)
        self.assertIn("Built ETL pipelines", result.pages[1].text)
        self.assertFalse(result.pages[1].has_images)

        expected_page_1 = "--- Page 1 ---\n" + result.pages[0].text
        expected_page_2 = "--- Page 2 ---\n" + result.pages[1].text
        self.assertEqual(result.extracted_text, f"{expected_page_1}\n\n{expected_page_2}")

        as_dict = result.to_dict()
        self.assertEqual(as_dict["filename"], "jane_doe.pdf")
        self.assertEqual(as_dict["total_pages"], 2)
        self.assertEqual(as_dict["extraction_status"], "success")
        self.assertEqual(as_dict["failed_pages"], {})
        self.assertEqual(len(as_dict["pages"]), 2)
        self.assertIsNone(as_dict["pages"][0]["error"])

    def test_accepts_string_path_and_uppercase_extension(self) -> None:
        pdf_path = self._create_pdf("RESUME.PDF", ["Alex Smith\nData Scientist"])

        result = parse_resume(str(pdf_path))

        self.assertEqual(result.filename, "RESUME.PDF")
        self.assertEqual(result.extraction_status, ExtractionStatus.SUCCESS)
        self.assertIn("Alex Smith", result.extracted_text)

    def test_preserves_page_number_when_earlier_page_is_blank(self) -> None:
        pdf_path = self._create_pdf("blank_first.pdf", [None, "Skills: Python, SQL"])

        result = parse_resume(pdf_path)

        self.assertEqual(result.total_pages, 2)
        self.assertEqual(result.extraction_status, ExtractionStatus.SUCCESS)
        self.assertEqual(result.pages[0].page_number, 1)
        self.assertEqual(result.pages[0].text, "")
        self.assertEqual(result.pages[1].page_number, 2)
        self.assertIn("Skills: Python, SQL", result.pages[1].text)
        expected = f"--- Page 1 ---\n\n--- Page 2 ---\n{result.pages[1].text}"
        self.assertEqual(result.extracted_text, expected)

    def test_zero_byte_pdf_returns_empty_status(self) -> None:
        pdf_path = self.tmp_path / "empty_bytes.pdf"
        pdf_path.write_bytes(b"")

        result = parse_resume(pdf_path)

        self.assertEqual(result.filename, "empty_bytes.pdf")
        self.assertEqual(result.total_pages, 0)
        self.assertEqual(result.extracted_text, "")
        self.assertEqual(result.pages, [])
        self.assertEqual(result.extraction_status, ExtractionStatus.EMPTY)
        self.assertIsNotNone(result.message)

    def test_blank_pages_pdf_returns_empty_status(self) -> None:
        pdf_path = self._create_pdf("blank_pages.pdf", [None, "   "])

        result = parse_resume(pdf_path)

        self.assertEqual(result.filename, "blank_pages.pdf")
        self.assertEqual(result.total_pages, 2)
        self.assertEqual(result.extracted_text, "--- Page 1 ---\n\n--- Page 2 ---")
        self.assertEqual(len(result.pages), 2)
        self.assertEqual(result.extraction_status, ExtractionStatus.EMPTY)
        self.assertIsNotNone(result.message)

    def test_scanned_pdf_reports_scanned_without_faking_ocr(self) -> None:
        pdf_path = self._create_scanned_pdf("scanned.pdf", page_count=2)

        result = parse_resume(pdf_path)

        self.assertEqual(result.filename, "scanned.pdf")
        self.assertEqual(result.total_pages, 2)
        self.assertEqual(result.extracted_text, "--- Page 1 ---\n\n--- Page 2 ---")
        self.assertEqual(result.extraction_status, ExtractionStatus.SCANNED)
        self.assertTrue(all(page.has_images for page in result.pages))
        self.assertIsNotNone(result.message)
        self.assertIn("OCR is not implemented", result.message)

    def test_mixed_text_and_scanned_page_reports_partial_status(self) -> None:
        pdf_path = self.tmp_path / "mixed.pdf"
        pixmap = _create_image_pixmap()
        with pymupdf.open() as doc:
            page1 = doc.new_page()
            page1.insert_text((72, 72), "Page 1 readable text")
            page2 = doc.new_page()
            page2.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
            doc.save(pdf_path)

        result = parse_resume(pdf_path)

        self.assertEqual(result.total_pages, 2)
        self.assertEqual(result.extraction_status, ExtractionStatus.PARTIAL)
        self.assertIn("Page 1 readable text", result.extracted_text)
        self.assertIn("--- Page 1 ---", result.extracted_text)
        self.assertIn("--- Page 2 ---", result.extracted_text)
        self.assertEqual(result.extracted_text.split("\n\n")[-1], "--- Page 2 ---")
        self.assertFalse(result.pages[0].has_images)
        self.assertTrue(result.pages[1].has_images)
        self.assertIsNotNone(result.message)
        self.assertIn("2", result.message)
        self.assertIn("OCR is not implemented", result.message)

    def test_corrupted_pdf_raises_corrupted_pdf_error(self) -> None:
        pdf_path = self.tmp_path / "corrupted.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\nthis is corrupted garbage data")

        with self.assertRaises(CorruptedPDFError):
            parse_resume(pdf_path)

    def test_non_pdf_content_with_pdf_extension_raises_corrupted_pdf_error(self) -> None:
        pdf_path = self.tmp_path / "disguised.pdf"
        pdf_path.write_text("Just plain text pretending to be a PDF.", encoding="utf-8")

        with self.assertRaises(CorruptedPDFError):
            parse_resume(pdf_path)

    def test_password_protected_pdf_raises_encrypted_pdf_error(self) -> None:
        pdf_path = self.tmp_path / "locked.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "Confidential resume")
            doc.save(
                pdf_path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="owner-secret",
                user_pw="user-secret",
            )

        with self.assertRaises(EncryptedPDFError):
            parse_resume(pdf_path)

    def test_missing_file_raises_file_not_found_error(self) -> None:
        missing_path = self.tmp_path / "does_not_exist.pdf"

        with self.assertRaises(FileNotFoundError):
            parse_resume(missing_path)

    def test_directory_path_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_resume(self.tmp_path)

    def test_non_pdf_extension_raises_value_error(self) -> None:
        txt_path = self.tmp_path / "resume.txt"
        txt_path.write_text("Not a PDF", encoding="utf-8")

        with self.assertRaises(ValueError):
            parse_resume(txt_path)

    def test_detects_images_inside_nested_form_xobjects(self) -> None:
        pdf_path = self._create_form_xobject_image_pdf("form_xobject.pdf")

        result = parse_resume(pdf_path)

        self.assertEqual(result.total_pages, 1)
        self.assertEqual(result.extraction_status, ExtractionStatus.SCANNED)
        self.assertTrue(result.pages[0].has_images)
        self.assertEqual(result.pages[0].text, "")
        self.assertEqual(result.extracted_text, "--- Page 1 ---")
        self.assertIn("OCR is not implemented", result.message)

    def test_detects_inline_images_via_get_image_info(self) -> None:
        pdf_path = self._create_inline_image_pdf("inline_image.pdf")

        # Confirm PyMuPDF's get_images() misses inline images on its own.
        with pymupdf.open(pdf_path) as doc:
            self.assertEqual(doc[0].get_images(full=True), [])
            self.assertTrue(doc[0].get_image_info())

        result = parse_resume(pdf_path)

        self.assertEqual(result.total_pages, 1)
        self.assertEqual(result.extraction_status, ExtractionStatus.SCANNED)
        self.assertTrue(result.pages[0].has_images)
        self.assertEqual(result.pages[0].text, "")
        self.assertEqual(result.extracted_text, "--- Page 1 ---")
        self.assertIn("OCR is not implemented", result.message)

    def test_unexpected_open_exception_is_not_masked_as_corrupted_pdf(self) -> None:
        pdf_path = self._create_pdf("valid.pdf", ["Hello"])

        with mock.patch("src.parsers.resume_parser.pymupdf.open", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                parse_resume(pdf_path)

    def test_unexpected_page_exception_is_not_masked_as_corrupted_pdf(self) -> None:
        pdf_path = self._create_pdf("valid.pdf", ["Hello"])

        with mock.patch.object(pymupdf.Page, "get_text", side_effect=TypeError("bad call")):
            with self.assertRaisesRegex(TypeError, "bad call"):
                parse_resume(pdf_path)

    def test_partial_recovery_when_single_page_fails_pdf_extraction(self) -> None:
        pdf_path = self._create_pdf(
            "partial_fail.pdf",
            ["Page 1 content", "Page 2 content", "Page 3 content"],
        )
        original_get_text = pymupdf.Page.get_text

        def flaky_get_text(self_page: pymupdf.Page, *args: object, **kwargs: object) -> str:
            if self_page.number == 1:
                raise pymupdf.mupdf.FzErrorSyntax("bad content stream")
            return original_get_text(self_page, *args, **kwargs)

        with mock.patch.object(pymupdf.Page, "get_text", new=flaky_get_text):
            result = parse_resume(pdf_path)

        self.assertEqual(result.total_pages, 3)
        self.assertEqual(result.extraction_status, ExtractionStatus.PARTIAL)
        self.assertEqual(result.pages[0].text, "Page 1 content")
        self.assertIsNone(result.pages[0].error)
        self.assertEqual(result.pages[1].text, "")
        self.assertIn("FzErrorSyntax", result.pages[1].error or "")
        self.assertEqual(result.pages[2].text, "Page 3 content")
        self.assertIsNone(result.pages[2].error)

        self.assertEqual(list(result.failed_pages.keys()), [2])
        self.assertIn("FzErrorSyntax", result.failed_pages[2])
        self.assertIn("page(s) 2", result.message or "")
        self.assertEqual(
            result.extracted_text,
            "--- Page 1 ---\nPage 1 content\n\n--- Page 2 ---\n\n--- Page 3 ---\nPage 3 content",
        )

        as_dict = result.to_dict()
        self.assertEqual(as_dict["failed_pages"], result.failed_pages)
        self.assertEqual(as_dict["pages"][1]["error"], result.failed_pages[2])

    def test_partial_recovery_preserves_text_when_image_detection_fails(self) -> None:
        pdf_path = self._create_pdf("img_err.pdf", ["Keep this text", "Second page"])
        original_get_image_info = pymupdf.Page.get_image_info

        def flaky_image_info(self_page: pymupdf.Page, *args: object, **kwargs: object) -> list:
            if self_page.number == 0:
                raise pymupdf.mupdf.FzErrorSyntax("bad image operator")
            return original_get_image_info(self_page, *args, **kwargs)

        with mock.patch.object(pymupdf.Page, "get_image_info", new=flaky_image_info):
            result = parse_resume(pdf_path)

        self.assertEqual(result.extraction_status, ExtractionStatus.PARTIAL)
        self.assertEqual(result.pages[0].text, "Keep this text")
        self.assertIn("Image detection failed", result.pages[0].error or "")
        self.assertEqual(list(result.failed_pages.keys()), [1])
        self.assertEqual(result.pages[1].text, "Second page")
        self.assertIsNone(result.pages[1].error)

    def test_all_pages_failing_raises_corrupted_pdf_error(self) -> None:
        pdf_path = self._create_pdf("all_fail.pdf", ["Page 1", "Page 2"])

        with mock.patch.object(
            pymupdf.Page,
            "get_text",
            side_effect=pymupdf.mupdf.FzErrorSyntax("unreadable stream"),
        ):
            with self.assertRaises(CorruptedPDFError):
                parse_resume(pdf_path)

    @unittest.skipIf(os.geteuid() == 0, "Root ignores file permission bits")
    def test_unreadable_pdf_raises_permission_error(self) -> None:
        pdf_path = self._create_pdf("unreadable.pdf", ["Hidden text"])
        pdf_path.chmod(0o000)
        self.addCleanup(lambda: pdf_path.chmod(0o644) if pdf_path.exists() else None)

        with self.assertRaises(PermissionError):
            parse_resume(pdf_path)


if __name__ == "__main__":
    unittest.main()
