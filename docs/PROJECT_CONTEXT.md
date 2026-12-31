# Project Context

## Objective

Proof-of-Skill is intended to help a candidate understand how their resume evidence relates to a job description and support career preparation. The current implementation provides deterministic resume/JD parsing and skill coverage, plus state, career-tool, and LLM-provider foundations. It is not yet an end-to-end career assistant.

## Implemented scope

- **PDF resume parsing:** validates local PDFs, extracts selectable text and image metadata page by page, preserves page-boundary markers, and reports success, partial, empty, or scanned status.
- **Resume information extraction:** extracts contact fields, skills, education, experience, projects, certifications, and page references using deterministic regexes and section heuristics.
- **Job description analysis:** extracts title/company, mandatory and preferred skills, responsibilities, qualifications, and original text using heading aliases and a finite technology vocabulary.
- **Skill matching:** compares mandatory and preferred skills separately, reports missing skills, calculates coverage, and records matching evidence from candidate skill lists, projects, and experience.
- **Agent foundations:** Pydantic state/conversation models, validated deterministic career tools, an LLM provider protocol, an offline mock, and a Gemini adapter. The adapter serializes structured assistant calls and matching tool responses while preserving IDs and rejecting malformed pairings.

## Not implemented

- Conversational orchestration, prompts, evidence-grounded response generation, and automated tool execution
- OCR, Streamlit UI, deployment, persistence, authentication, or machine-learning/semantic matching
- Hiring-probability prediction

## Limitations

Parsing and segmentation are heuristic; unusual layouts and headings can cause omissions or false positives. Job skill recognition uses a finite vocabulary. Matching is exact/canonicalized with limited aliases, not semantic similarity. Skill-page provenance is field-level rather than per-skill. No labeled evaluation dataset is present.
