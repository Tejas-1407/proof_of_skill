# Proof-of-Skill Project Handoff

## 1. Project Overview

Proof-of-Skill is intended to turn resume and job-description inputs into structured candidate/job data, identify evidence-backed skill overlap, and support a career-coaching assistant. The repository currently implements the deterministic parsing and matching foundation, agent state/tool interfaces, and an LLM provider layer. It does **not** yet implement a conversational agent loop or a usable UI.

The implemented user-facing building blocks are:

1. Parse selectable text and image metadata from a local PDF resume.
2. Extract candidate fields and page-level provenance.
3. Parse a plain-text job description into requirements.
4. Match candidate skills to mandatory and preferred job skills, retaining evidence.
5. Provide state models, deterministic career tools, and an optional Gemini provider adapter for a future orchestrator.

OCR, hiring-probability prediction, and semantic or machine-learning matching are not implemented.

## 2. Current Architecture

```mermaid
flowchart TD
    PDF["Local resume PDF"] --> RP["resume_parser.parse_resume"]
    RP --> PR["ParsedResume / PageContent"]
    PR --> IE["extract_candidate_info"]
    IE --> CP["CandidateProfile"]
    JDText["Plain-text job description"] --> JP["parse_job_description"]
    JP --> JD["JobDescription"]
    CP --> SM["match_candidate_to_job"]
    JD --> SM
    SM --> MR["MatchingResult + evidence"]
    CP --> State["AgentState"]
    JD --> State
    MR --> State
    State --> Tools["ToolRegistry"]
    Tools --> RP
    Tools --> JP
    Tools --> SM
    History["ChatMessage tool-call history"] --> Request["LLMRequest"]
    Request --> LLM["LLMProvider protocol"]
    LLM --> Gemini["GeminiProvider"]
    LLM --> Mock["MockLLMProvider"]
    Gemini --> GeminiContent["Gemini function_call / function_response content"]
```

### Implemented modules

- **PDF parser — `src/parsers/resume_parser.py`:** `parse_resume()` validates a local PDF, extracts text and image presence by page with PyMuPDF, preserves page-boundary headers, and reports success, partial, empty, or scanned status. Failed page extraction is represented in the result where possible. OCR is not performed.
- **Candidate extractor — `src/parsers/information_extractor.py`:** `extract_candidate_info()` applies regexes, recognized headings, and heuristic segmentation to `ParsedResume.pages`; returns contact data, skills, education, experience, projects, certifications, and page references.
- **Job analyser — `src/parsers/job_description_parser.py`:** `parse_job_description()` uses heading aliases and a built-in technology-name list to extract title/company, mandatory/preferred skills, responsibilities, qualifications, and raw text.
- **Skill matcher — `src/services/skill_matcher.py`:** `match_candidate_to_job()` normalizes case, supports the `sklearn`/`scikit-learn` alias, checks complete terms rather than arbitrary substrings, records available candidate evidence, and computes separate coverage and an overall weighted score.
- **Models — `src/models/`:** Pydantic v2 schemas for candidate and job data, matching evidence/results, agent state, chat messages, normalized tool calls, and LLM requests/responses.
- **Career tools — `src/tools/career_tools.py`:** a validated in-process `ToolRegistry` exposes `analyze_resume`, `analyze_job_description`, and `match_skills`; handlers update `AgentState` and record tool execution results.
- **Agent state — `src/models/agent.py`:** in-memory, serializable conversation/tool history, candidate/job state, warnings, and version-bound matching results. Updating either input invalidates the stored match.
- **LLM provider layer — `src/agents/`:** provider protocol/error types, a scripted offline mock, and a Google Gemini SDK adapter. The adapter converts normalized requests/responses, tool declarations, and structured assistant/tool history; it preserves call IDs and rejects missing or mismatched pairings. No orchestrator currently calls the provider.
- **Conversation tool-call model — `src/models/tool_call.py`:** shared JSON-validated `ToolCall`; `ChatMessage.tool_calls` can hold multiple structured assistant calls. `LLMToolCall` remains available from `src.models.llm` as a compatibility subclass.

### Data flow

The deterministic path is:

`PDF -> ParsedResume -> CandidateProfile`

and independently:

`job-description text -> JobDescription`

The matcher consumes `CandidateProfile` and `JobDescription`, then the career-tool handlers can store those objects and the `MatchingResult` in `AgentState`. The Gemini adapter accepts normalized `LLMRequest` objects and returns `LLMResponse`; it is not wired into a turn loop, UI, or the deterministic path.

Assistant messages can persist structured calls in conversation history, and Gemini history conversion is implemented. Tool execution in a conversational loop is not implemented.

## 3. Technology Stack

- **Python:** implementation and standard-library regex, path handling, typing, and `unittest`. The current virtual environment is Python **3.13.5**. No project configuration file declares a supported Python range; treat 3.13.5 as the verified development runtime, not a compatibility guarantee.
- **PyMuPDF (`pymupdf==2.3`):** opens and extracts selectable text and page image metadata from PDFs. It does not provide OCR in this project.
- **Pydantic v2 (`pydantic==2.14.4`):** validates and serializes candidate, job, matching, agent-state, and LLM data models.
- **Python `re`:** deterministic extraction of resume and job-description fields and skill terms.
- **`unittest`:** standard-library test framework; most PDF parser tests generate temporary PDFs.
- **Google Gen AI SDK (`google-genai==3.12.0`):** used by `GeminiProvider` to call Gemini through the `generate_content` API. A configured API key and network access are required for a live call. Tests use fake clients and do not establish live API behavior.
- **Streamlit (`streamlit==1.69.0`):** listed in `requirements.txt`, but there is no Streamlit application in the current source; root `app.py` is empty and source contains no Streamlit imports.
- **Other dependencies:** `requirements.txt` pins many packages, but not all are used by the current application source. Do not infer implemented functionality solely from an installed dependency.

`requirements.txt` is the dependency manifest. There is no `pyproject.toml` or other checked-in Python-version declaration.

## 4. Completed Milestones

The recent Git history records these implementation milestones:

- **Resume PDF parser:** PDF validation, page text/image extraction, status classification, partial page failure reporting, and parser tests.
- **Resume information extractor:** deterministic candidate extraction and source-page tracking, plus regression coverage for skill parsing and project segmentation.
- **Job description analyser:** Pydantic job model and deterministic section/skill extraction.
- **Skill matching engine:** mandatory/preferred coverage, missing skills, exact/alias matching, and evidence from skills, project entries, and experience highlights.
- **Agent state and career tool registry:** versioned state invalidation, validated tool inputs, audit records, and three deterministic registered tools.
- **LLM provider layer:** provider-independent request/response models and protocol, offline mock provider, and Gemini adapter with mocked-client tests.
- **Milestone 4, Stage 1:** shared validated tool-call model and structured `ChatMessage` tool-call history; existing `LLMToolCall` import preserved.
- **Milestone 4, Stage 2:** Gemini serializes assistant function calls and corresponding tool responses with original IDs and ordering. Missing IDs, unmatched responses, name mismatches, and incomplete histories are rejected; Gemini response calls without IDs are not assigned synthetic IDs.

These are completed modules, not a completed end-to-end career-coaching agent.

## 5. Architecture Decisions

- **Plain Python orchestration before LangGraph:** No orchestrator or LangGraph dependency exists yet. Initially, a small explicit Python turn loop around `AgentState`, `ToolRegistry`, and `LLMProvider` is a proportionate next step: state transitions and tool execution are already direct and unit-testable. It avoids adding graph-runtime complexity before branching workflows, persistence, or retries require it. This is a forward-looking recommendation; Git history does not document a formal LangGraph decision.
- **External LLM API role:** The Gemini adapter provides a route to natural-language conversation and interpretation in a future assistant. It is infrastructure only at present. Keep user-facing interpretation separate from factual parsing/matching; do not treat generated text as evidence. The repository does not record a formal product decision for external API use.
- **Deterministic tools own parsing and matching:** Resume parsing, JD extraction, and skill coverage produce structured, testable outputs and evidence. The LLM should explain those outputs, not silently replace them or fabricate extracted fields.
- **Provider abstraction:** `LLMProvider` plus normalized models isolates provider-specific request/response conversion and errors, allows tests to use an offline scripted mock, and makes another provider possible without changing career tools. Gemini-specific logic remains in its adapter.

## 6. Current Implementation Status

- **Git branch:** `master`
- **HEAD:** `ceaf244f57eee36e54e62add8384709c2fe04946` — `fix: preserve Gemini function call history`
- **Status:** worktree was clean before this documentation synchronization; documentation updates are uncommitted, with no source or test changes.
- **Tests:** **99 tests pass** at the verified HEAD with:

  ```bash
  .venv/bin/python -m unittest discover -s tests -v
  ```

- **Current entry point/UI:** root `app.py` is zero bytes. There is no usable UI or application startup flow.
- **Live LLM use:** Gemini adapter exists, but tests use fake clients; there is no integrated agent loop and no live API validation in the test suite.
- **Documentation:** this synchronization updates the project docs to reflect Stage 2; the implementation and tests remain the source of truth.

### Known limitations and technical issues

- Resume extraction is selectable-text-only. Scanned/image-only PDFs are identified but not OCR'd; encrypted PDFs are rejected.
- Resume section and project parsing are heuristic. Unusual layouts, columns, headings, or text order can produce omissions or segmentation errors.
- Job skill recognition uses a finite hard-coded technology vocabulary in `job_description_parser.py`; uncommon skills and aliases may be missed. It is deterministic, not a general language understanding model.
- Matching uses exact normalized names plus limited aliases and bounded phrase checks. It does not infer related skills, proficiency, recency, or experience quality.
- Technical-skill source pages are field-level (`field_pages["technical_skills"]`), not a page attribution for each individual skill. Project/experience evidence uses the containing entry's source pages; descriptions are retained as line-level text evidence.
- Scores quantify extracted skill coverage only. They are not calibrated against hiring outcomes and do not predict hiring probability.
- Gemini history conversion preserves structured assistant calls and response IDs, validates names/pairings, and rejects incomplete histories. The provider does not execute calls; orchestration is still required for end-to-end multi-turn interaction.
- Gemini tests use mocked clients only. A missing function-call ID in an API response is explicitly rejected, so live Gemini behavior and compatibility with actual API responses still need validation.
- `.env.example` documents `GEMINI_API_KEY` and `GEMINI_MODEL`, but inspected source reads environment variables with `os.getenv`; no automatic `.env` loading was found. Export variables in the process environment unless a loader is deliberately added.
- No benchmark dataset, labeled evaluation, production deployment, persistence layer, or authentication is present.

## 7. Pending Work

1. **Immediate next task — Milestone 4, Stage 3:** implement a bounded plain-Python orchestration loop using `LLMProvider`, `AgentState`, and `ToolRegistry`. Validate every returned call through the registry, cap tool-call iterations, pair each tool response with the original call ID, and test the full flow offline with `MockLLMProvider`.
2. **Evidence grounding and privacy:** minimize resume data sent to the provider; ground explanations in matching results/evidence and preserve page references. Handle missing, empty, scanned, and partially extracted resumes without claiming unsupported evidence; never expose arbitrary local paths to the model.
3. **Evidence provenance:** improve per-skill provenance beyond field-level technical-skill pages and containing-entry page references.
4. **JD skill vocabulary and aliases:** improve the finite recognized vocabulary with focused false-positive/false-negative tests.
5. **UI integration:** decide whether to create a Streamlit UI; the dependency exists but `app.py` is empty.
6. **Evaluation:** create a labeled dataset and measures before claiming extraction or matching accuracy.

Items above are pending recommendations/roadmap, not implemented behavior. Gemini request-history conversion is completed; tool execution and orchestration are not.

## 8. Development Environment

### Debian/Linux setup

From the repository root:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run all tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### VS Code

Open the repository folder in VS Code and select `.venv/bin/python` as the Python interpreter. No checked-in VS Code workspace configuration or launch task was found.

### Gemini configuration

`.env.example` is a placeholder; it contains no key. For a local shell session, set variables without placing secrets in source control:

```bash
export GEMINI_API_KEY="<your-key>"
export GEMINI_MODEL="gemini-2.5-flash"
```

`GEMINI_MODEL` is optional in code and defaults to `gemini-2.5-flash`. `GEMINI_API_KEY` is required when constructing a real Gemini client unless a client is injected. Never paste a real key into documentation, tests, logs, or commits. `.env` files are ignored by Git, but the current application code does not automatically load them.

## 9. Instructions for Future AI Agents

1. Inspect `git status`, HEAD, relevant source, tests, and current docs before editing. Existing docs may be stale; use code and tests as the implementation source of truth.
2. Do not recreate completed parser, extractor, JD analyser, matcher, state, tools, or provider functionality. Extend existing modules and models.
3. Preserve the deterministic boundaries: tools own factual parsing/matching; any LLM response must remain grounded in tool output and must not invent evidence.
4. Keep Gemini-specific behavior behind `LLMProvider`; use `MockLLMProvider` or mocked clients for offline tests.
5. Preserve current tests and add focused tests for new behavior. Run the complete suite with the command above and report the count/result.
6. Avoid unnecessary dependencies, broad rewrites, unrelated documentation edits, and unverified performance/accuracy claims.
7. Keep secrets out of source, tests, command output, and Git.
8. Do not commit changes unless the user explicitly approves.
