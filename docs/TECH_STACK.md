# Technology Stack

## Runtime and dependencies

- **Python:** verified development environment is Python 3.13.5. The repository has no `pyproject.toml` or declared supported Python range; this runtime is not a compatibility guarantee.
- **PyMuPDF (`pymupdf==2.3`):** opens PDFs and extracts selectable page text and image metadata. OCR is not implemented.
- **Pydantic v2 (`pydantic==2.14.4`):** validates and serializes candidate, job, matching, agent-state, conversation, and provider request/response models.
- **Google Gen AI SDK (`google-genai==3.12.0`):** used by `GeminiProvider` for Gemini `generate_content` calls. `CareerOrchestrator` invokes the provider through the provider-neutral protocol; tests use `MockLLMProvider` or fake Gemini clients and do not make live calls.
- **Streamlit (`streamlit==1.69.0`):** provides the native multipage UI through `st.navigation`/`st.Page`. `app.py` is the entry point; the six pages live in `app_pages/`. The assistant uses native chat input/messages, and the Dashboard refreshes after changed inputs so sidebar context and page content reflect the same session state. Reusable components, ECharts builders, theme tokens, and pure roadmap classification live under `src/ui/`. Streamlit-free workflow helpers remain in `src/services/app_helpers.py`; deterministic analysis does not construct a Gemini provider.
- **python-dotenv:** loads the repository-root `.env` for an optional Gemini explanation, only when that explanation is requested. It is not loaded at application startup.
- **Python standard library:** `re` supports deterministic extraction and matching helpers; `unittest` is used for tests; `dataclasses`, `pathlib`, and typing support parser structures and interfaces.

The UI uses native Streamlit components and `st.echarts_chart`; no frontend framework or dependency was added for the redesign. `requirements.txt` pins a wider set of packages than the current application imports. Presence in the dependency list does not imply an implemented feature.

## Configuration

`.env.example` documents `GEMINI_API_KEY` and `GEMINI_MODEL` with a placeholder key. Copy it to `.env` and configure the key locally, or set the variables in the process environment. When a user requests an optional Gemini explanation, `src/services/app_helpers.py` calls `python-dotenv`'s `load_dotenv()` immediately before constructing `GeminiProvider`; the application does not load `.env` at startup. Existing process environment variables take precedence over `.env` values. `GEMINI_API_KEY` is required for a real client, while `GEMINI_MODEL` is optional and defaults in code to `gemini-3.5-flash-lite`. Deterministic resume analysis and skill matching do not require either variable. Never commit or share real credentials.

## Testing

The test suite uses standard-library `unittest`; PyMuPDF creates temporary PDFs. Streamlit pages and interactions are covered with `streamlit.testing.v1.AppTest`. Orchestrator tests use `MockLLMProvider`; Gemini adapter tests use mocked clients. Tests do not call the live service. From the repository root, install with `.venv/bin/python -m pip install -r requirements.txt`, run tests with `.venv/bin/python -m unittest discover -s tests -v`, and launch with `.venv/bin/streamlit run app.py`.
