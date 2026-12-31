"""PDF resume parser built on PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
from pathlib import Path
from typing import Any

import pymupdf

PAGE_BOUNDARY_TEMPLATE = "--- Page {page_number} ---"
logger = logging.getLogger(__name__)
_PDF_PARSE_ERRORS: tuple[type[Exception], ...] = (
    pymupdf.FileDataError,
    pymupdf.mupdf.FzErrorBase,
)


class ResumeParserError(Exception):
    """Base exception for resume parsing errors."""


class InvalidPDFError(ResumeParserError):
    """Raised when the input file is not a valid PDF."""


class CorruptedPDFError(InvalidPDFError):
    """Raised when a PDF file is corrupted or cannot be parsed."""


class EncryptedPDFError(ResumeParserError):
    """Raised when a PDF file is encrypted and requires a password."""


class ExtractionStatus(str, Enum):
    """Status values describing the outcome of PDF text extraction."""

    SUCCESS = "success"
    PARTIAL = "partial"
    EMPTY = "empty"
    SCANNED = "scanned"


@dataclass(frozen=True)
class PageTable:
    """Table cells detected on a PDF page for structure-aware extraction."""

    bbox: tuple[float, float, float, float]
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class PageContent:
    """Extracted text and metadata for a single PDF page.

    Attributes:
        page_number: One-indexed page number within the PDF document.
        text: Stripped text extracted from the page.
        has_images: Whether the page contains one or more embedded images.
        error: Optional error message if extraction failed on this page.
    """

    page_number: int
    text: str
    has_images: bool = False
    error: str | None = None
    tables: tuple[PageTable, ...] = field(default_factory=tuple, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this page entry to a plain dictionary."""
        return {
            "page_number": self.page_number,
            "text": self.text,
            "has_images": self.has_images,
            "error": self.error,
        }


@dataclass(frozen=True)
class ParsedResume:
    """Structured output returned by :func:`parse_resume`.

    Attributes:
        filename: Base name of the parsed PDF file.
        total_pages: Total number of pages reported by the PDF document.
        extracted_text: Combined document text with page boundary headers.
        pages: Ordered list of per-page extraction results.
        extraction_status: High-level extraction outcome classification.
        message: Optional human-readable note (for example, OCR caveat).
        failed_pages: Mapping of 1-indexed failed page numbers to error details.
    """

    filename: str
    total_pages: int
    extracted_text: str
    pages: list[PageContent]
    extraction_status: ExtractionStatus
    message: str | None = None
    failed_pages: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parsed resume to a plain dictionary."""
        return {
            "filename": self.filename,
            "total_pages": self.total_pages,
            "extracted_text": self.extracted_text,
            "pages": [page.to_dict() for page in self.pages],
            "extraction_status": self.extraction_status.value,
            "message": self.message,
            "failed_pages": dict(self.failed_pages),
        }


def _validate_pdf_path(file_path: str | Path) -> Path:
    """Validate that ``file_path`` points to an existing, readable PDF file.

    Args:
        file_path: Path to the candidate PDF file.

    Returns:
        Normalized :class:`pathlib.Path` instance.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path is not a regular file or lacks a ``.pdf`` suffix.
        PermissionError: If the file cannot be read due to permissions.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got '{path.suffix or '(no extension)'}': {path}")

    # Verify actual read access before handing the path to PyMuPDF.
    try:
        with path.open("rb"):
            pass
    except PermissionError as exc:
        raise PermissionError(f"PDF file is not readable: {path}") from exc
    except OSError as exc:
        raise ResumeParserError(f"Unable to access PDF file '{path}': {exc}") from exc

    return path


def _page_has_images(page: pymupdf.Page) -> bool:
    """Return True if the page contains resource, Form XObject, or inline images.

    ``get_images(full=True)`` checks PDF resource dictionaries (including images
    referenced inside Form XObjects), while ``get_image_info()`` inspects the
    rendered display list and catches inline images omitted from resources.
    """
    return bool(page.get_images(full=True) or page.get_image_info())


def _extract_page(page: pymupdf.Page, page_number: int) -> PageContent:
    """Extract text and image presence for a single page, capturing PDF errors."""
    try:
        cleaned_text = page.get_text("text").strip()
    except _PDF_PARSE_ERRORS as exc:
        return PageContent(
            page_number=page_number,
            text="",
            has_images=False,
            error=f"{type(exc).__name__}: {exc}",
        )

    try:
        has_images = _page_has_images(page)
    except _PDF_PARSE_ERRORS as exc:
        return PageContent(
            page_number=page_number,
            text=cleaned_text,
            has_images=False,
            error=f"Image detection failed ({type(exc).__name__}: {exc})",
        )

    tables: tuple[PageTable, ...] = ()
    if any(term in cleaned_text.casefold() for term in ("education", "degree/", "institute/")):
        try:
            tables = tuple(
                PageTable(
                    bbox=tuple(float(value) for value in table.bbox),
                    rows=tuple(
                        tuple(" ".join((cell or "").split()) for cell in row)
                        for row in table.extract()
                    ),
                )
                for table in page.find_tables().tables
            )
        except _PDF_PARSE_ERRORS as exc:
            logger.warning(
                "PDF table extraction failed on page %d: exception_type=%s",
                page_number,
                type(exc).__name__,
            )

    return PageContent(
        page_number=page_number,
        text=cleaned_text,
        has_images=has_images,
        tables=tables,
    )


def _build_extracted_text(pages: list[PageContent]) -> str:
    """Join all pages with 1-indexed page boundary headers.

    Boundaries are preserved for every page, including blank, image-only, and
    failed pages.
    """
    sections: list[str] = []
    for page in pages:
        header = PAGE_BOUNDARY_TEMPLATE.format(page_number=page.page_number)
        if page.text:
            sections.append(f"{header}\n{page.text}")
        else:
            sections.append(header)
    return "\n\n".join(sections)


def _classify_extraction(pages: list[PageContent]) -> tuple[ExtractionStatus, str | None]:
    """Determine extraction status and any diagnostic message for the parsed pages."""
    if not pages:
        return ExtractionStatus.EMPTY, "PDF contains no pages."

    failed_pages = [page for page in pages if page.error is not None]
    text_pages = [page for page in pages if page.text]
    image_only_pages = [
        page for page in pages if not page.text and page.has_images and page.error is None
    ]

    notes: list[str] = []
    if failed_pages:
        failed_list = ", ".join(str(page.page_number) for page in failed_pages)
        notes.append(f"Extraction failed on page(s) {failed_list}.")

    if image_only_pages:
        page_list = ", ".join(str(page.page_number) for page in image_only_pages)
        notes.append(
            f"Page(s) {page_list} contain images without selectable text. "
            "OCR is not implemented."
        )

    if failed_pages:
        return ExtractionStatus.PARTIAL, " ".join(notes)

    if not text_pages:
        if image_only_pages:
            return (
                ExtractionStatus.SCANNED,
                "PDF appears to be scanned or image-based; no selectable text was found. "
                "OCR is not implemented.",
            )
        return ExtractionStatus.EMPTY, "PDF contains no extractable text."

    if image_only_pages:
        return ExtractionStatus.PARTIAL, f"Text extracted, but {' '.join(notes)}"

    return ExtractionStatus.SUCCESS, None


def parse_resume(file_path: str | Path) -> ParsedResume:
    """Extract page-wise and combined text from a PDF resume.

    This parser uses PyMuPDF to read selectable text only. It does not perform
    OCR on scanned or image-only PDFs; those are reported via
    :attr:`ExtractionStatus.SCANNED` or :attr:`ExtractionStatus.PARTIAL`.

    Args:
        file_path: Path to the PDF resume file.

    Returns:
        A :class:`ParsedResume` containing filename, total page count, combined
        text with page boundaries, per-page text entries, extraction status, and
        an optional diagnostic message.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If ``file_path`` is not a file or does not end with ``.pdf``.
        PermissionError: If the file is not readable.
        EncryptedPDFError: If the PDF is password-protected/encrypted.
        CorruptedPDFError: If the file is malformed, corrupted, or not a real PDF.
        ResumeParserError: For other unexpected PDF reading failures.
    """
    path = _validate_pdf_path(file_path)

    if path.stat().st_size == 0:
        return ParsedResume(
            filename=path.name,
            total_pages=0,
            extracted_text="",
            pages=[],
            extraction_status=ExtractionStatus.EMPTY,
            message="PDF file is empty (0 bytes).",
        )

    try:
        document = pymupdf.open(path)
    except pymupdf.EmptyFileError:
        return ParsedResume(
            filename=path.name,
            total_pages=0,
            extracted_text="",
            pages=[],
            extraction_status=ExtractionStatus.EMPTY,
            message="PDF file is empty.",
        )
    except pymupdf.FileNotFoundError as exc:
        raise FileNotFoundError(f"PDF file not found: {path}") from exc
    except _PDF_PARSE_ERRORS as exc:
        raise CorruptedPDFError(f"PDF file appears corrupted or unreadable: {path}") from exc
    except PermissionError as exc:
        raise PermissionError(f"PDF file is not readable: {path}") from exc

    with document:
        if not document.is_pdf:
            raise CorruptedPDFError(f"File content is not a valid PDF document: {path}")

        if document.needs_pass:
            raise EncryptedPDFError(
                f"PDF file is encrypted/password-protected and cannot be parsed: {path}"
            )

        pages = [
            _extract_page(page, index)
            for index, page in enumerate(document, start=1)
        ]

    failed_pages = {page.page_number: page.error for page in pages if page.error is not None}
    if pages and len(failed_pages) == len(pages):
        failed_list = ", ".join(str(num) for num in failed_pages)
        first_error = next(iter(failed_pages.values()))
        raise CorruptedPDFError(
            f"Failed to extract text from all page(s) ({failed_list}) of '{path}': {first_error}"
        )

    status, message = _classify_extraction(pages)
    extracted_text = _build_extracted_text(pages)

    return ParsedResume(
        filename=path.name,
        total_pages=len(pages),
        extracted_text=extracted_text,
        pages=pages,
        extraction_status=status,
        message=message,
        failed_pages=failed_pages,
    )
