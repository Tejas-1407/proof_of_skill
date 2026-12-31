# Project Context

## Objective

Proof-of-Skill helps a candidate understand how resume evidence relates to a job description and supports career preparation. The repository includes deterministic resume/JD parsing and skill coverage, agent state and tools, Gemini history conversion, a bounded plain-Python conversational orchestrator, and a native six-page Streamlit application.

## Implemented scope

- **PDF resume parsing:** validates local PDFs, extracts selectable text and image metadata page by page, preserves page-boundary markers, and reports success, partial, empty, or scanned status.
- **Resume information extraction:** extracts contact fields, skills, education, experience, projects, certifications, and page references using deterministic regexes and section heuristics.
- **Job description analysis:** extracts title/company, mandatory and preferred skills, responsibilities, qualifications, and original text using heading aliases and a finite technology vocabulary.
- **Skill matching:** compares mandatory and preferred skills separately, reports missing skills, calculates coverage, and records matching evidence from candidate skill lists, projects, and experience.
- **Agent orchestration:** `CareerOrchestrator` uses an injected `LLMProvider` and `ToolRegistry`, enforces per-turn tool-call limits, pairs call/observation messages, and returns evidence citations only from the current matching result. Default LLM tools analyze job-description text and run matching; resume parsing is application-controlled.
- **Application integration:** Streamlit keeps per-session `AgentState`, registry, and upload fingerprint; delegates PDF/JD analysis and matching to existing registry tools; clears stale matches on changed inputs; and offers consent-gated Gemini explanations with no tool execution.
- **Candidate-first interface:** native six-page navigation provides a compact Dashboard, structured resume/job views, filterable skill evidence, a deterministic three-tier preparation queue, and assistant prompt starters based on current gaps. The UI does not claim proficiency, confidence, years of experience, or verified ability from evidence matching.

## Not implemented

- Persistent storage and authentication
- Personalized learning plans, progress tracking, and interview-question generation
- OCR and deployment
- Machine-learning/semantic matching
- Hiring-probability prediction

## Limitations

Parsing and segmentation are heuristic; unusual layouts and headings can cause omissions or false positives. Job skill recognition uses a finite vocabulary. Matching is exact/canonicalized with limited aliases, not semantic similarity. Skill-page provenance is field-level rather than per-skill. LLM output is prompted to stay grounded but is not independently claim-validated. No labeled evaluation dataset is present.
