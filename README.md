# Proof-of-Skill

Proof-of-Skill is a Python project for structuring resume and job-description data, comparing candidate skills against job requirements, and laying groundwork for a career-coaching assistant.

## Current implementation

- **PDF Resume Parser:** validates local PDFs, extracts selectable text and image metadata per page, and reports extraction status. OCR is not implemented.
- **Resume Information Extractor:** deterministically extracts contact fields, skills, education, experience, projects, certifications, and source pages.
- **Job Description Analyser:** extracts title/company, requirements, preferred skills, responsibilities, and qualifications.
- **Skill Matching Engine:** reports mandatory/preferred coverage, missing skills, and matching evidence.
- **Agent orchestration:** `CareerOrchestrator` connects session state, validated career tools, and the provider-neutral LLM interface. It bounds tool execution, preserves paired call history, limits resume-data exposure, and provides deterministic fallback responses.

There is not yet a usable UI or application startup flow. Resume parsing remains application-controlled, and the default LLM tool allowlist does not expose local resume paths. Streamlit is a listed dependency only. Gemini adapter tests use mocked clients; no live API integration is exercised. Matching scores are skill-coverage measures, not hiring probabilities. No labeled evaluation dataset exists.

## Quick start on Debian/Linux

Python 3.13 or a compatible Python 3 release is recommended.

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip

cd proof-of-skills
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the 125 unit tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Basic usage

```python
from src.parsers.resume_parser import parse_resume
from src.parsers.information_extractor import extract_candidate_info

parsed = parse_resume("resume.pdf")
profile = extract_candidate_info(parsed)

print(profile.model_dump_json(indent=2))
```

## Documentation

- [Project context](docs/PROJECT_CONTEXT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Technology stack](docs/TECH_STACK.md)
- [Evaluation](docs/EVALUATION.md)
- [Development log](docs/DEVELOPMENT_LOG.md)
- [Project handoff](docs/PROJECT_HANDOFF.md)

## Project structure

```text
src/agents/    LLM provider protocol, mock, and Gemini adapter
src/models/    Candidate, job, matching, agent, and LLM data models
src/parsers/   PDF parsing and deterministic resume/JD extraction
src/services/  Deterministic skill matching
src/tools/     Validated career tool registry
tests/         unittest suites
docs/          Technical documentation and handoff
```
