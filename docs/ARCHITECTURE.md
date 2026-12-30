# Architecture

## Data flow

```mermaid
flowchart LR
    A["PDF file"] --> B["PDF Resume Parser"]
    B --> C["ParsedResume"]
    C --> D["Resume Information Extractor"]
    D --> E["CandidateProfile"]
    E --> F["Pydantic model / JSON"]
```

## PDF Resume Parser

`src/parsers/resume_parser.py` exposes `parse_resume()`.

- Validates the path, file type, readability, and nonzero size.
- Opens the document with PyMuPDF.
- Rejects encrypted PDFs and reports corrupted or unsupported content as parser errors.
- Extracts text and embedded-image metadata for each page.
- Builds `PageContent` entries and a combined text representation with `--- Page N ---` headers.
- Classifies the result as `SUCCESS`, `PARTIAL`, `EMPTY`, or `SCANNED`.

`ParsedResume` is the parser output consumed by the information extractor.

## Resume Information Extractor

`src/parsers/information_extractor.py` exposes `extract_candidate_info()`.

- Flattens page text into normalized line/page pairs.
- Splits content into header and named section groups.
- Uses regular expressions for contact data, dates, headings, bullets, education, and experience.
- Segments education, experience, project, and certification lines into structured entries.
- Adds sorted source page numbers to fields and nested entries.

The extractor is deterministic and does not call an external model or service.

## Data models

`src/models/candidate.py` defines Pydantic v2 models:

- `CandidateProfile`
- `EducationEntry`
- `ExperienceEntry`
- `ProjectEntry`
- `CertificationEntry`

Each nested entry contains raw text and source page numbers. Scalar values remain `None` and collections remain empty when no data is found. `CandidateProfile.model_dump_json()` provides JSON serialization.

## Directory structure

```text
src/
  parsers/
    resume_parser.py
    information_extractor.py
  models/
    candidate.py
  agents/
  services/
  tools/
tests/
  test_resume_parser.py
  test_information_extractor.py
docs/
  PROJECT_CONTEXT.md
  ARCHITECTURE.md
  TECH_STACK.md
  EVALUATION.md
  DEVELOPMENT_LOG.md
```

The `agents`, `services`, and `tools` directories are package placeholders and contain no implemented application workflow.
