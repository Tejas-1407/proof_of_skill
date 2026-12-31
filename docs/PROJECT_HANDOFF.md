# Proof-of-Skill Project Handoff

## 1. Project Overview

Proof-of-Skill helps candidates compare resume evidence with job requirements and supports career preparation. The repository implements deterministic parsing/matching, agent state/tools, provider adapters, a bounded conversational orchestrator, and a native six-page Streamlit application. It does not provide persistence or a production-ready deployment.

The implemented user-facing building blocks are:

1. Parse selectable text and image metadata from a local PDF resume.
2. Extract candidate fields and page-level provenance.
3. Parse a plain-text job description into requirements.
4. Match candidate skills to mandatory and preferred job skills, retaining evidence.
5. Use the conversational orchestrator to answer user turns and invoke allowlisted deterministic career tools.
6. Use the Streamlit UI for resume/JD analysis and optional, consent-gated Gemini explanations.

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
    Browser["Browser input"] --> UI["Streamlit app.py"]
    UI --> AppHelpers["src/services/app_helpers.py"]
    AppHelpers --> Tools
    AppHelpers --> Session["st.session_state"]
    MR --> UI
    UI --> Consent["Privacy consent"]
    Consent --> Orch
    User["User turn"] --> Orch["CareerOrchestrator"]
    Orch --> State
    Orch --> Request
    Orch --> Tools
    Tools --> Observation["Paired tool observation"]
    Observation --> Orch
    Orch --> AgentResponse["AgentResponse"]
```

### Implemented modules

- **PDF parser — `src/parsers/resume_parser.py`:** `parse_resume()` validates a local PDF, extracts text and image presence by page with PyMuPDF, preserves page-boundary headers, and reports success, partial, empty, or scanned status. Failed page extraction is represented in the result where possible. OCR is not performed.
- **Candidate extractor — `src/parsers/information_extractor.py`:** `extract_candidate_info()` applies regexes, recognized headings, and heuristic segmentation to `ParsedResume.pages`; returns contact data, skills, education, experience, projects, certifications, and page references.
- **Job analyser — `src/parsers/job_description_parser.py`:** `parse_job_description()` uses heading aliases and a built-in technology-name list to extract title/company, mandatory/preferred skills, responsibilities, qualifications, and raw text.
- **Skill matcher — `src/services/skill_matcher.py`:** `match_candidate_to_job()` normalizes case, supports the `sklearn`/`scikit-learn` alias, checks complete terms rather than arbitrary substrings, records available candidate evidence, and computes separate coverage and an overall weighted score.
- **Evidence interpretation:** `explicit_technical_skill` tracks a technical-skills-list match; `project_evidence` tracks project-description text; `experience_evidence` tracks an experience-highlight match. A project technology-list term can match and count toward coverage without setting `project_evidence`. These text-derived flags do not verify personal ability or proficiency.
- **Scoring:** category coverage is the share of unique recognized job skills with a matching evidence record. Overall coverage uses 80% mandatory and 20% preferred weights, renormalized when one category has no recognized skills; no recognized skills yields unavailable coverage. Scores are not hiring probabilities or proficiency measures.
- **Models — `src/models/`:** Pydantic v2 schemas for candidate and job data, matching evidence/results, agent state, chat messages, normalized tool calls, and LLM requests/responses.
- **Career tools — `src/tools/career_tools.py`:** a validated in-process `ToolRegistry` exposes `analyze_resume`, `analyze_job_description`, and `match_skills`; handlers update `AgentState` and record tool execution results.
- **Agent state — `src/models/agent.py`:** in-memory, serializable conversation/tool history, candidate/job state, warnings, and version-bound matching results. Updating either input invalidates the stored match.
- **LLM provider layer — `src/agents/`:** provider protocol/error types, a scripted offline mock, and a Google Gemini SDK adapter. The adapter converts normalized requests/responses, tool declarations, and structured assistant/tool history; it preserves call IDs and rejects missing or mismatched pairings.
- **Conversation tool-call model — `src/models/tool_call.py`:** shared JSON-validated `ToolCall`; `ChatMessage.tool_calls` can hold multiple structured assistant calls. `LLMToolCall` remains available from `src.models.llm` as a compatibility subclass.
- **Career orchestrator — `src/agents/orchestrator.py`:** `CareerOrchestrator.run_turn(user_message, state)` builds state context and LLM requests, executes allowlisted calls through `ToolRegistry`, maintains paired history, and returns `AgentResponse`. Defaults cap each turn at four tool-call rounds and eight calls. It provides deterministic fallbacks on typed provider errors or empty output, and cites only current matching evidence.
- **Observation and rollback safeguards:** observations use strict JSON with an 8,000-character cap; arbitrary custom-tool data is omitted unless an explicit serializer projects it. Unexpected tool/serialization exceptions restore `AgentState` in place before propagating. Cross-round/cross-turn call-ID collisions reject the whole batch.
- **Application helpers — `src/services/app_helpers.py`:** fingerprint uploaded bytes, route resume/JD/match work through the default registry, stage uploaded PDFs in a temporary file removed in `finally`, and invalidate current results/messages when inputs change or a resume is removed. Its optional explanation flow uses the orchestrator with `allowed_tools=[]`; Gemini is imported and constructed only when requested.
- **Streamlit entry point — `app.py`:** thin native multipage shell using `st.navigation`/`st.Page`, wide layout, persistent sidebar career context, and a four-stage Resume → Job → Evidence → Prepare journey.
- **Streamlit pages — `app_pages/`:** Dashboard, Resume Analysis, Job Analysis, Skill Intelligence, AI Career Assistant, and Preparation Roadmap. Uploaded inputs survive page navigation; changing/removing resume or JD inputs invalidates matching, clears assistant conversation history, and resets consent.
- **Reusable UI — `src/ui/`:** accessible shared components, compact skill tags, reusable ECharts option builders, visual tokens, and a pure deterministic roadmap-tier classifier. Dashboard summarizes current coverage and a few priority gaps; Skill Intelligence supports evidence/requirement filters; the roadmap orders missing mandatory, listed-only, and missing preferred skills.
- **Assistant UI — `app_pages/assistant.py`:** native Streamlit chat input/messages, gap-based starters, readable privacy disclosure, session-persistent explicit consent, revocation/reset, short local replies to standalone greetings, and Gemini/fallback distinction. Evidence remains in `MatchingResult` and per-turn citation state, but no evidence expander is rendered. Raw provider errors are not displayed.

### Data flow

The deterministic path is:

`PDF -> ParsedResume -> CandidateProfile`

and independently:

`job-description text -> JobDescription`

The Streamlit application stages uploaded PDF bytes in a temporary `.pdf` and invokes the resume tool; temporary files are removed in `finally`. It dispatches job-description analysis and matching through `ToolRegistry` and stores the `AgentState`, registry, and upload fingerprint in session state. Changed/removed inputs clear old assistant messages and invalidate/recompute any stale match. The Dashboard reruns after processing changed inputs so the sidebar, analysis status, metrics, and page content all reflect the same updated `AgentState`.

For optional explanations, the app displays a privacy notice and requires explicit consent before calling `CareerOrchestrator`. This path uses `allowed_tools=[]`; the structured context includes extraction status/counts, target role/company and recognized requirements, current match data and evidence excerpts, plus the question and prior conversation. It does not attach the original PDF, full raw resume/JD text, candidate contact fields, source filename, or temporary upload path. User-entered chat text is sent as entered after consent, so candidates should not include information they do not want sent to Gemini.

The orchestrator sends normalized requests through `LLMProvider`. When tools are enabled in other use cases, calls return through `ToolRegistry`; each result is added as a tool observation with its original ID before the next provider request. Its default LLM allowlist excludes `analyze_resume`, which accepts a local path.

## 3. Technology Stack

- **Python:** implementation and standard-library regex, path handling, typing, and `unittest`. The current virtual environment is Python **3.13.5**. No project configuration file declares a supported Python range; treat 3.13.5 as the verified development runtime, not a compatibility guarantee.
- **PyMuPDF (`pymupdf==2.3`):** opens and extracts selectable text and page image metadata from PDFs. It does not provide OCR in this project.
- **Pydantic v2 (`pydantic==2.14.4`):** validates and serializes candidate, job, matching, agent-state, and LLM data models.
- **Python `re`:** deterministic extraction of resume and job-description fields and skill terms.
- **`unittest`:** standard-library test framework; most PDF parser tests generate temporary PDFs.
- **Google Gen AI SDK (`google-genai==3.12.0`):** used by `GeminiProvider` to call Gemini through the `generate_content` API. A configured API key and network access are required for a live call. Tests use fake clients and do not establish live API behavior.
- **Streamlit (`streamlit==1.69.0`):** provides the PDF/JD interface and evidence/match display in root `app.py`. Streamlit-free application workflow helpers are in `src/services/app_helpers.py`.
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
- **Milestone 4, Stage 3:** bounded `CareerOrchestrator` connects provider, tool registry, and agent state; adds per-turn tool-call budgets, allowlisting, deterministic fallback, current-match citations, minimized observations, call-ID collision rejection, and per-batch state rollback. Offline regression tests cover these paths.
- **Milestone 4, Stage 4:** Streamlit app uses the existing registry for resume/JD analysis and matching; adds upload fingerprinting, temporary-file cleanup, stale-input invalidation, evidence rendering, and consent-gated optional Gemini explanation. Offline helper and app-startup tests use no live API.

These are completed modules, not a completed end-to-end career-coaching agent.

- **Candidate-first UI redesign:** commit `6976808111067d46daf345087e2910ba0e2a02a8` (`feat: redesign Proof-of-Skill Streamlit interface`) establishes six native pages. Follow-up work adds compact dashboard insights, structured resume/job views, filterable evidence cards, the deterministic three-tier preparation queue, gap-based assistant starters, native chat, consent revocation, and assistant behavior refinements. Current assistant evidence is retained internally rather than rendered in an expander. Existing parsing, matching, orchestration, and Gemini contracts are preserved.

## 5. Architecture Decisions

- **Plain Python orchestration rather than LangGraph:** `CareerOrchestrator` is a small explicit loop around `AgentState`, `ToolRegistry`, and `LLMProvider`, with bounded tool execution and deterministic fallback. These components remain direct and unit-testable; no graph runtime is needed for the current flow.
- **External LLM API role:** The Gemini adapter is wired through the orchestrator for natural-language turns. Keep interpretation separate from factual parsing/matching; generated claims are prompted to use verified evidence but are not independently validated. The repository does not record a formal product decision for external API use.
- **Deterministic tools own parsing and matching:** Resume parsing, JD extraction, and skill coverage produce structured, testable outputs and evidence. The LLM should explain those outputs, not silently replace them or fabricate extracted fields.
- **Provider abstraction:** `LLMProvider` plus normalized models isolates provider-specific request/response conversion and errors, allows tests to use an offline scripted mock, and makes another provider possible without changing career tools. Gemini-specific logic remains in its adapter.

## 6. Current Implementation Status

- **Git branch:** `master`
- **HEAD:** `d70c6bfb0a9b95aa606915a4b62cc3e6f230ea96`
- **Status:** The six-page redesign baseline is committed. Follow-up application, test, and documentation changes are present in the worktree and remain uncommitted. An untracked `.agents/` directory is outside this documentation update.
- **Tests:** Latest full-suite verification: **188 tests run; 1 skipped; all remaining tests passed** with:

  ```bash
  .venv/bin/python -m unittest discover -s tests -v
  ```

- **Current entry point/UI:** root `app.py` is the native Streamlit multipage entry point. Launch from the repository root with `.venv/bin/streamlit run app.py`.
- **Live LLM use:** Gemini explanations are optional and consent-gated; tests use `MockLLMProvider`/fake clients, with no live API validation.
- **Deterministic operation:** resume/JD analysis and matching neither load `.env` nor require Gemini credentials. The optional explanation path lazily loads the repository-root `.env` with `python-dotenv` and constructs Gemini only when an explanation is requested; this does not occur at application startup.
- **UI test coverage:** `AppTest` covers six-page navigation, dashboard inputs/state synchronization, resume replacement/removal and extraction statuses, assistant consent/revocation/fallback/multi-turn behavior, greeting handling, skill filters, and roadmap navigation/classification. A prior redesign smoke check recorded no horizontal overflow at 1280px and 375px on Dashboard, Skill Intelligence, Assistant, and Roadmap; this documentation update did not repeat browser checks. Gemini tests are offline; no live API request was made.
- **Documentation:** README, architecture, context, technology stack, development log, and this handoff describe the multipage UI; the evaluation document remains about parser/matcher evaluation and limitations.

### Known limitations and technical issues

- Resume extraction is selectable-text-only. Scanned/image-only PDFs are identified but not OCR'd; encrypted PDFs are rejected.
- Resume section and project parsing are heuristic. Unusual layouts, columns, headings, or text order can produce omissions or segmentation errors.
- Job skill recognition uses a finite hard-coded technology vocabulary in `job_description_parser.py`; uncommon skills and aliases may be missed. It is deterministic, not a general language understanding model.
- Matching uses exact normalized names plus limited aliases and bounded phrase checks. It does not infer related skills, proficiency, recency, or experience quality.
- Technical-skill source pages are field-level (`field_pages["technical_skills"]`), not a page attribution for each individual skill. Project/experience evidence uses the containing entry's source pages; descriptions are retained as line-level text evidence.
- Scores quantify extracted skill coverage only. They are not calibrated against hiring outcomes and do not predict hiring probability.
- The orchestrator's prompt instructs the LLM to answer concisely and ground claims in verified state data, but generated claims are not independently validated. Standalone greetings are handled locally; other response style still depends on the provider following the prompt. The UI has a deterministic preparation queue, but there are no dedicated structured learning-plan or interview-question tools/models.
- Custom observation serializers are trusted projections and must be reviewed to avoid exposing sensitive data. Original allowed-tool arguments are retained in conversation/audit history; downstream persistence and UI must treat that state as sensitive.
- The resume tool audit entry retains the temporary upload path in in-memory `AgentState.tool_history` after the actual temporary PDF has been deleted. That history is not part of the orchestrator's compact Gemini context, but should be redacted before adding persistence.
- State rollback covers `AgentState`, not external side effects a custom tool handler may perform before failing.
- Gemini tests use mocked clients only. A missing function-call ID in an API response is explicitly rejected, so live Gemini behavior and compatibility with actual API responses still need validation.
- For optional Gemini explanations, `src/services/app_helpers.py` loads the repository-root `.env` with `python-dotenv` only after an explanation is requested. It is not loaded at startup; process environment values take precedence. Deterministic analysis is independent of `.env` and Gemini credentials.
- No benchmark dataset, labeled evaluation, production deployment, persistence layer, or authentication is present.

## 7. Pending Work

1. **Evidence provenance and classification:** decide whether project technology-list entries should set a separate project-support flag; currently they can count as matches without setting `project_evidence`. Improve per-skill page attribution beyond the current field/entry-level provenance.
2. **JD vocabulary and aliases:** review the finite recognized vocabulary with focused false-positive/false-negative tests; do not add semantic aliases without a defensible rule.
3. **Privacy and persistence:** decide how `AgentState`, candidate data, tool history (including temporary upload paths), and conversation history should be persisted, redacted, and expired if persistence is introduced.
4. **Structured preparation capabilities:** define learning-plan or interview-question contracts only if product scope requires them; the current queue is deterministic presentation logic, not a learning plan or progress tracker.
5. **Live provider validation:** validate Gemini behavior and function-call ID compatibility in a controlled environment.
6. **Evaluation:** create a labeled dataset and measures before claiming extraction or matching accuracy.

Items above are pending recommendations/roadmap, not implemented behavior.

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

`.env.example` is a placeholder; it contains no key. The optional Gemini explanation path loads the repository-root `.env` lazily when requested; alternatively, set variables in the process environment:

```bash
export GEMINI_API_KEY="<your-key>"
export GEMINI_MODEL="gemini-3.5-flash-lite"
```

`GEMINI_MODEL` is optional in code and defaults to `gemini-3.5-flash-lite`. `GEMINI_API_KEY` is required when constructing a real Gemini client unless a client is injected. Deterministic resume and job analysis do not need either value. Never paste a real key into documentation, tests, logs, or commits. `.env` files are ignored by Git.

## 9. Instructions for Future AI Agents

1. Inspect `git status`, HEAD, relevant source, tests, and current docs before editing. Existing docs may be stale; use code and tests as the implementation source of truth.
2. Do not recreate completed parser, extractor, JD analyser, matcher, state, tools, or provider functionality. Extend existing modules and models.
3. Preserve the deterministic boundaries: tools own factual parsing/matching; any LLM response must remain grounded in tool output and must not invent evidence.
4. Keep Gemini-specific behavior behind `LLMProvider`; use `MockLLMProvider` or mocked clients for offline tests.
5. Preserve current tests and add focused tests for new behavior. Run the complete suite with the command above and report the count/result.
6. Avoid unnecessary dependencies, broad rewrites, unrelated documentation edits, and unverified performance/accuracy claims.
7. Keep secrets out of source, tests, command output, and Git.
8. Do not commit changes unless the user explicitly approves.
