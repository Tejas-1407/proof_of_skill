# Technology Stack

## Runtime and dependencies

- **Python:** current virtual environment is Python 3.13.5. The repository has no `pyproject.toml` or declared supported Python range.
- **PyMuPDF (`pymupdf==2.3`):** opens PDFs and extracts selectable page text and image metadata. OCR is not implemented.
- **Pydantic v2 (`pydantic==2.14.4`):** validates and serializes candidate, job, matching, agent-state, conversation, and provider request/response models.
- **Google Gen AI SDK (`google-genai==3.12.0`):** used by `GeminiProvider` for Gemini `generate_content` calls. `CareerOrchestrator` invokes the provider through the provider-neutral protocol; tests use `MockLLMProvider` or fake Gemini clients and do not make live calls.
- **Streamlit (`streamlit==1.69.0`):** present in `requirements.txt`; no Streamlit imports or UI are implemented, and `app.py` is empty.
- **Python standard library:** `re` supports deterministic extraction and matching helpers; `unittest` is used for tests; `dataclasses`, `pathlib`, and typing support parser structures and interfaces.

`requirements.txt` pins a wider set of packages than the current application imports. Presence in the dependency list does not imply an implemented feature. The orchestrator uses existing Python/Pydantic/provider/tool interfaces and adds no dependency.

## Configuration

`.env.example` names `GEMINI_API_KEY` and `GEMINI_MODEL`. `GeminiProvider` reads these with `os.getenv`; inspected application code does not automatically load `.env`. Set variables in the process environment for a live API call. Never put real credentials in source control. `GEMINI_MODEL` defaults in code to `gemini-2.5-flash`.

## Testing

The test suite uses standard-library `unittest`; PyMuPDF creates temporary PDFs. Gemini adapter tests use mocked clients and do not call the live service.
