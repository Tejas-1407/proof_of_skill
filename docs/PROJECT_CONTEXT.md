# Project Context

## Purpose

Proof-of-Skill is an application for converting resume PDFs into structured candidate information. The current repository implements a local, deterministic parsing pipeline:

1. Validate and open a PDF.
2. Extract selectable text by page.
3. Identify extraction status and scanned/image-only pages.
4. Use section headings and regular expressions to build a structured candidate profile.

The implementation does not evaluate skills, rank candidates, match resumes to jobs, or run an AI agent.

## Implemented

- PDF file validation and PyMuPDF document parsing.
- Per-page text extraction, page numbering, and combined text with page headers.
- Extraction statuses for success, partial text, empty documents, and scanned PDFs.
- Structured extraction of:
  - Name, email, phone, LinkedIn, and GitHub
  - Technical skills
  - Education
  - Experience
  - Projects
  - Certifications
- Pydantic v2 models with page provenance and JSON serialization.
- 28 passing `unittest` tests.

## Current limitations

- OCR is not implemented.
- Encrypted PDFs cannot be parsed.
- Extraction depends on selectable text and deterministic regex/section rules.
- Two-column layouts and unusual heading formats may produce incomplete or incorrect sections.
- Skill and project parsing can contain false positives or merge/split entries incorrectly.
- Blank-page markers are not included in the combined text produced by the PDF parser.
- No PDF is persisted or processed outside the local Python process.

## Planned but not implemented

Not implemented in this repository:

- OCR
- LLM or Gemini API integration
- Agentic workflows
- Streamlit or other UI
- Deployment
- Machine-learning-based matching or scoring
- Job descriptions or skill-gap analysis
- Authentication, storage, or APIs
