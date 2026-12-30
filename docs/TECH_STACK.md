# Technology Stack

## Implemented technologies

### Python

Python is the implementation language for the parsers, Pydantic models, and test suite. The project uses modern type annotations, dataclasses, and the standard-library `unittest` framework.

### PyMuPDF

PyMuPDF opens and reads PDF documents. It provides:

- File validation and document opening
- Page iteration
- Selectable-text extraction
- Embedded-image detection
- PDF document closure

PyMuPDF does not perform OCR in this project.

### Pydantic v2

Pydantic v2 defines validated, serializable candidate data structures. It provides:

- Nested candidate/education/experience/project/certification models
- Default empty collections and `None` values
- Whitespace trimming
- Dictionary and JSON serialization

### Regex

The standard-library `re` module implements deterministic resume field extraction:

- Email, phone, LinkedIn, GitHub, URLs, dates, and section headings
- Bullet and numbered-line recognition
- Education and experience parsing
- Project header, technology, and URL parsing

Regex extraction is intentionally local and does not use a language model.

### unittest

`unittest` is used for the parser and extractor tests. Tests create temporary PDFs with PyMuPDF and verify dataclass/model output, page provenance, error types, and serialization.
