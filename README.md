# Proof-of-Skill

# Live Demo 
Try Proof-of-Skill on streamlit: [Open the live application](https://proof-of-skill.streamlit.app)
Explore resume analysis, job-description matching, evidence-based skill intelligence, AI career assistance, and preparation roadmaps.

Proof-of-Skill is a candidate-first career intelligence application. It compares
structured evidence extracted from a resume with requirements in a target job
description, reports transparent skill coverage and gaps, and helps candidates
prepare through a deterministic roadmap and an optional AI assistant.

Skill matching is evidence-based, not proficiency measurement. A skill can be
listed in a resume, associated with a project or experience excerpt, or absent
from the extracted evidence. None of these results verifies a candidate's
ability or predicts a hiring outcome.

## Features

- **Resume analysis:** PyMuPDF extracts selectable PDF text page by page.
  Deterministic heuristics structure candidate skills, projects, experience,
  education, certifications, and page provenance.
- **Job analysis:** a plain-text job description is parsed into title, company,
  mandatory and preferred skills, responsibilities, and qualifications.
- **Skill evidence and coverage:** exact normalized skill matching reports
  mandatory/preferred coverage, missing skills, and evidence from skills lists,
  project technologies/descriptions, and experience highlights.
- **Six-page Streamlit interface:** Dashboard, Resume Analysis, Job Analysis,
  Skill Intelligence, AI Career Assistant, and Preparation Roadmap.
- **Preparation roadmap:** a deterministic queue prioritizes missing mandatory
  skills, listed skills without project/experience examples, and missing
  preferred skills. Suggested practice actions are not personalized learning
  plans or progress tracking.
- **Optional AI Career Assistant:** a provider-neutral orchestrator supports
  Gemini after explicit session consent. The assistant uses native chat,
  retains conversation history, gives short local replies to standalone
  greetings, and labels Gemini versus deterministic fallback responses.
- **Offline tests:** `unittest` and Streamlit `AppTest` cover parsers, matching,
  tool orchestration, privacy behavior, and page interactions.

## Architecture at a glance

```text
PDF -> PyMuPDF parser -> ParsedResume -> deterministic candidate extractor
                                                     \
Job text -> deterministic job parser -> JobDescription -> skill matcher
                                                        -> coverage + evidence
Streamlit pages -> application helpers -> ToolRegistry -> AgentState
Consent-gated chat -> CareerOrchestrator -> LLMProvider -> Gemini or mock
```

Resume parsing, job parsing, and matching run through deterministic code and
the validated `ToolRegistry`. `CareerOrchestrator` manages provider requests,
tool-call history, evidence citations, and deterministic fallbacks. The resume
PDF is parsed by the application; the assistant's LLM request does not expose
the raw resume file, raw resume/JD text, contact details, or local file paths.
The optional Gemini explanation flow runs with no LLM-callable tools.

### Coverage calculation

For each requirement category, coverage is the percentage of unique recognized
job skills with at least one matching resume evidence record. The overall score
uses 80% mandatory and 20% preferred coverage; if a category has no recognized
skills, the remaining category's weight is renormalized. Scores are rounded to
two decimal places. If neither category has recognizable skills, coverage is
unavailable. These are coverage statistics only—not proficiency scores,
confidence estimates, or hiring probabilities.

The matcher uses normalized complete terms and a small explicit alias set
(`sklearn`/`scikit-learn`); it does not perform semantic similarity. A skill
listed in the technical-skills section is distinct from evidence in a project
description or experience highlight. Project technology entries can match a
skill, but do not by themselves set the model's `project_evidence` flag.
Evidence matching still does not verify that a skill was personally applied or
demonstrated at a particular proficiency.

## Setup

Python **3.13.5** is the verified development runtime. The repository does not
declare a supported Python version range.

From the repository root, create and activate a virtual environment and install
the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Debian/Ubuntu, install `python3-venv` first if the venv module is unavailable:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

Launch the application from the repository root:

```bash
.venv/bin/streamlit run app.py
```

## Optional Gemini configuration

Deterministic resume/JD analysis and matching do not need Gemini credentials.
For optional explanations, copy `.env.example` to `.env` and replace the
placeholder locally, or set the same variables in the process environment:

```text
GEMINI_API_KEY=<your-api-key>
GEMINI_MODEL=gemini-3.5-flash-lite
```

`GEMINI_API_KEY` is required for a real Gemini client. `GEMINI_MODEL` is
optional and defaults to `gemini-3.5-flash-lite`. The application loads the
repository-root `.env` only when a Gemini explanation is requested, not at
startup. Existing environment variables take precedence. Never commit or share
real credentials.

## Usage

1. On the Dashboard, upload a PDF resume and enter or paste a target job
   description.
2. Review the current coverage and priority gaps. Use Resume Analysis and Job
   Analysis for extracted details, and Skill Intelligence for evidence filters.
3. Use the Preparation Roadmap to review its three deterministic priority
   tiers.
4. In AI Career Assistant, review the privacy disclosure and grant consent
   before sending questions to Gemini. Consent persists for the session and can
   be revoked; revocation clears the chat.

The assistant receives a privacy-minimized structured state summary and
conversation history after consent. This includes job requirements, matching
coverage, and evidence excerpts; it excludes the original PDF, full raw resume
and job-description text, contact details, and local paths. The assistant has no
access to local files or analysis tools. User-entered questions and prior chat
messages are sent as entered after consent; avoid including information you do
not want sent to Gemini.

The parser and extractor can also be used directly:

```python
from src.parsers.information_extractor import extract_candidate_info
from src.parsers.resume_parser import parse_resume

parsed = parse_resume("resume.pdf")
candidate = extract_candidate_info(parsed)
print(candidate.model_dump_json(indent=2))
```

## Tests and development checks

Run the complete offline test suite from the repository root:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Check a patch for whitespace errors with:

```bash
git diff --check
```

Tests use mock providers and mocked Gemini clients; they do not make live Gemini
API calls.

## Current limitations

- There is no OCR. Scanned/image-only pages can be identified, but their text is
  not recognized.
- Resume section/project extraction and job-description parsing are heuristic.
  Unusual layouts, columns, or headings can cause omissions or incorrect
  associations.
- Job skill recognition uses a finite vocabulary. Matching is exact after
  normalization, with only limited aliases; related terms and unlisted
  technologies may not match.
- Project/experience evidence means an extracted text match, not independently
  verified work or proficiency. Technical-skill source pages are field-level,
  not page attribution for each individual skill.
- No labeled evaluation dataset, extraction benchmark, hiring-outcome
  prediction, authentication, or persistent storage is implemented.
- Gemini responses are instructed to stay concise and grounded, but generated
  claims are not independently validated. Gemini integration tests are mocked;
  live API behavior is not covered by the test suite.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Project context](docs/PROJECT_CONTEXT.md)
- [Technology stack](docs/TECH_STACK.md)
- [Evaluation notes](docs/EVALUATION.md)
- [Development log](docs/DEVELOPMENT_LOG.md)
- [Project handoff](docs/PROJECT_HANDOFF.md)
