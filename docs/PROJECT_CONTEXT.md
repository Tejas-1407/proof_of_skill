# Project Context

## Objective

Proof-of-Skill is intended to help a candidate understand how resume evidence relates to a job description and support career preparation. The repository now includes deterministic resume/JD parsing and skill coverage, agent state and tools, Gemini history conversion, and a bounded plain-Python conversational orchestrator. It does not yet have a user-facing application.

## Implemented scope

- **PDF resume parsing:** validates local PDFs, extracts selectable text and image metadata page by page, preserves page-boundary markers, and reports success, partial, empty, or scanned status.
- **Resume information extraction:** extracts contact fields, skills, education, experience, projects, certifications, and page references using deterministic regexes and section heuristics.
- **Job description analysis:** extracts title/company, mandatory and preferred skills, responsibilities, qualifications, and original text using heading aliases and a finite technology vocabulary.
- **Skill matching:** compares mandatory and preferred skills separately, reports missing skills, calculates coverage, and records matching evidence from candidate skill lists, projects, and experience.
- **Agent orchestration:** `CareerOrchestrator` uses an injected `LLMProvider` and `ToolRegistry`, enforces per-turn tool-call limits, pairs call/observation messages, and returns evidence citations only from the current matching result. Default LLM tools analyze job-description text and run matching; resume parsing is application-controlled.

## Not implemented

- User-facing UI/startup flow, persistence, and authentication
- Dedicated structured preparation-roadmap and interview-question features
- OCR, deployment, and machine-learning/semantic matching
- Hiring-probability prediction

## Limitations

Parsing and segmentation are heuristic; unusual layouts and headings can cause omissions or false positives. Job skill recognition uses a finite vocabulary. Matching is exact/canonicalized with limited aliases, not semantic similarity. Skill-page provenance is field-level rather than per-skill. LLM output is prompted to stay grounded but is not independently claim-validated. No labeled evaluation dataset is present.
