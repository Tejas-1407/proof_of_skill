# Project Context

## Objective

Proof-of-Skill is a candidate-first career intelligence application. It compares
structured resume evidence with a target job description, presents skill
coverage and gaps transparently, and helps candidates decide what evidence to
strengthen. It is not recruiter software and does not predict hiring outcomes.

## Current implementation

- **Six-page Streamlit application:** Dashboard, Resume Analysis, Job Analysis,
  Skill Intelligence, AI Career Assistant, and Preparation Roadmap, using
  `st.navigation`/`st.Page`.
- **Resume parsing:** `src/parsers/resume_parser.py` uses PyMuPDF to validate
  PDFs, extract selectable text by page, retain page boundaries, detect image
  presence, and report success, partial, empty, or scanned outcomes.
- **Candidate extraction:** `src/parsers/information_extractor.py` uses
  deterministic section/line heuristics to populate Pydantic candidate,
  education, experience, project, and certification models with source pages.
- **Job analysis:** `src/parsers/job_description_parser.py` parses plain text
  into title/company, mandatory and preferred skills, responsibilities,
  qualifications, and source text.
- **Evidence matching:** `src/services/skill_matcher.py` compares normalized
  complete skill terms, applies a limited alias map, computes coverage, and
  attaches evidence records from technical-skill lists, project technologies
  and descriptions, and experience highlights.
- **Agent stack:** `AgentState`, validated career tools, provider-neutral LLM
  models/protocol, an offline mock, `GeminiProvider`, and the bounded
  `CareerOrchestrator` are implemented in `src/models/`, `src/tools/`, and
  `src/agents/`.
- **Preparation Roadmap:** deterministic tiers cover missing mandatory skills,
  listed skills without project/experience-description evidence, and missing
  preferred skills. Practice suggestions are not learning plans or progress
  tracking.
- **AI Career Assistant:** native Streamlit chat, per-session explicit consent,
  revocation/reset, gap-based starters, short local replies to standalone
  greetings, Gemini/fallback labels, and an internal evidence context. Evidence
  is not rendered as a separate citation expander.
- **State synchronization:** dashboard inputs are processed through the
  existing registry workflow; changed/removed inputs invalidate stale matches
  and reset assistant consent. The dashboard reruns after input changes so its
  content and the sidebar use the same current state.

## How to interpret skill evidence

The application distinguishes a term listed in the technical-skills section
from an occurrence in project-description or experience-highlight text.
Project technology-list entries can also match a job skill and are retained as
evidence. In the current model, however, `project_evidence` is set only for
project-description text; a project technology-list match alone does not set
that flag. Likewise, `experience_evidence` means the skill term was found in an
extracted experience highlight.

These are deterministic text-attribution signals. They do not establish that a
candidate personally performed the work, measure proficiency, validate
recency, or confirm the quality or outcome of an example. A missing match means
only that the current parser/matcher did not find one.

For each requirement category, coverage is matched unique job skills divided
by unique recognized job skills, expressed as a percentage. The overall score
uses 80% mandatory and 20% preferred coverage and renormalizes when one
category has no recognized skills. Scores are rounded to two decimal places;
if neither category has recognized skills, scores are unavailable. Coverage is
not a proficiency/confidence score or a hiring probability.

Matching normalizes case and whitespace and uses complete-term checks; the
explicit alias set is small (`sklearn`/`scikit-learn`). It does not infer
semantic or related-skill equivalence.

## LLM and privacy behavior

The Gemini provider is optional. The assistant requires consent and sends the
question and prior conversation plus a minimized structured context: resume
extraction status and profile counts, target role/company and recognized job
requirements, and current match data with its evidence excerpts and provenance.
The application does not attach the original PDF, full raw resume or job
description, candidate contact fields, source filename, or temporary upload
path. User-entered chat text is sent as entered after consent, so users should
not include information they do not want sent.

Resume parsing remains application-controlled; the assistant orchestrator is
created with `allowed_tools=[]`. Gemini is lazily configured only when an
explanation is requested. Provider failures use deterministic fallback data;
the assistant UI displays a concise fallback message rather than raw exception
details. Tests use mocked providers and do not make live Gemini calls.

## Not implemented

- OCR for scanned or image-only PDFs
- Semantic or machine-learning skill matching
- Proficiency, confidence, recency, or hiring-probability scoring
- Persistent storage, user accounts, or authentication
- Personalized learning plans, learning-resource integrations, progress
  tracking, or interview-question generation
- A labeled evaluation dataset or validated extraction/matching benchmarks
- Production deployment or live-Gemini test coverage

## Known limitations

Resume section, education-table, and project-boundary parsing are heuristic.
Unusual layouts, columns, headings, or PDF text order can cause omissions or
incorrect associations. Job skill recognition uses a finite vocabulary and can
miss uncommon terms. Exact matching and limited aliases can produce false
negatives for related wording; a shared phrase can also be attributed to a
match without proving meaningful experience.

Technical-skill provenance is recorded at the field/page level rather than for
each individual skill. Project and experience evidence carries entry-level
page information. The LLM is instructed to stay concise and grounded, but its
claims are not independently verified. No benchmark or hiring-outcome
evaluation is available.
