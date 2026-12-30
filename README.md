# Proof-of-Skill

Proof-of-Skill is a Python project for extracting structured candidate information from resume PDFs.

## Implemented modules

- **PDF Resume Parser:** validates PDFs, extracts selectable text per page, identifies image-only pages, and reports extraction status.
- **Resume Information Extractor:** converts parsed resume text into a Pydantic candidate profile for contact details, skills, education, experience, projects, and certifications.

The project does not currently implement OCR, external AI APIs, agentic workflows, a UI, deployment, or machine-learning candidate matching.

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

Run the 28 unit tests:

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

## Project structure

```text
src/parsers/   PDF parsing and deterministic information extraction
src/models/    Pydantic candidate profile models
tests/         unittest suites
docs/          Technical documentation
```
