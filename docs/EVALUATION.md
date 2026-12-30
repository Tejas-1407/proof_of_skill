# Evaluation

## Current test status

The repository has **28 passing unit tests**:

- PDF parsing, validation, page boundaries, scanned PDFs, and error handling
- Candidate information extraction, field provenance, section parsing, and serialization
- Direct integration of `parse_resume()` with `extract_candidate_info()`

Run the suite with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

This is a functional test count, not a benchmark or quality metric.

## Coverage areas

- Multipage text extraction
- Blank and scanned documents
- Mixed text/image pages
- Corrupted, disguised, and encrypted PDFs
- File path and extension validation
- Contact details
- Name extraction
- Skills
- Education
- Experience
- Projects
- Certifications
- Page references
- Pydantic JSON serialization

## Evaluation limitations

No benchmark corpus, labeled ground-truth dataset, precision/recall measurements, OCR accuracy, or skill matching metrics are implemented. Synthetic tests validate known formatting patterns but do not establish production-level extraction accuracy.
