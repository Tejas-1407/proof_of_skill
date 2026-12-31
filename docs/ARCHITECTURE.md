# Architecture

## Current data flow

```mermaid
flowchart TD
    PDF["Local PDF"] --> RP["resume_parser.parse_resume"]
    RP --> PR["ParsedResume"]
    PR --> IE["extract_candidate_info"]
    IE --> C["CandidateProfile"]
    JDText["Plain-text job description"] --> JP["parse_job_description"]
    JP --> J["JobDescription"]
    C --> T["ToolRegistry / AgentState"]
    J --> T
    T --> M["match_candidate_to_job"]
    M --> R["MatchingResult + SkillEvidence"]
    R --> T
    LLMReq["LLMRequest"] --> P["LLMProvider"]
    H["ChatMessage tool-call history"] --> LLMReq
    P --> Mock["MockLLMProvider"]
    P --> Gemini["GeminiProvider"]
    Gemini --> GC["Gemini function_call / function_response content"]
    Browser["Candidate browser"] --> UI["app.py / st.navigation"]
    UI --> Pages["app_pages/"]
    Pages --> SharedUI["src/ui/"]
    Pages --> Helpers["src/services/app_helpers.py"]
    Helpers --> T
    Helpers --> Session["st.session_state"]
    R --> UI
    UI --> Consent["Privacy notice + consent"]
    Consent --> O
    User["User turn"] --> O["CareerOrchestrator"]
    O --> LLMReq
    O --> T
    T --> Obs["ToolResult / paired observation"]
    Obs --> O
    O --> AR["AgentResponse + updated AgentState"]
```

`app.py` is a thin Streamlit entry point using `st.navigation` and `st.Page`. Six native pages call Streamlit-free application helpers for deterministic work; Gemini explanations are optional and requested only after user consent.

## Implemented modules

- **`src/parsers/resume_parser.py`:** `parse_resume()` validates and opens local PDFs with PyMuPDF, extracts selectable text and image metadata per page, preserves page markers, and reports success/partial/empty/scanned outcomes.
- **`src/parsers/information_extractor.py`:** `extract_candidate_info()` parses page lines into a `CandidateProfile` with contact data, skills, education, experience, projects, certifications, and page references. Logic is deterministic and heuristic.
- **`src/parsers/job_description_parser.py`:** `parse_job_description()` recognizes known headings and technology terms and returns a `JobDescription`.
- **`src/services/skill_matcher.py`:** `match_candidate_to_job()` performs complete-term normalized matching with a small alias map (`sklearn`/`scikit-learn`); returns separate mandatory/preferred coverage, missing skills, and evidence. Technical-skills entries, project technologies/descriptions, and experience highlights can provide match evidence. The `project_evidence` flag specifically tracks project-description text, not project-technology entries.
- **`src/tools/career_tools.py`:** `ToolRegistry` validates and dispatches `analyze_resume`, `analyze_job_description`, and `match_skills`, stores results in `AgentState`, and records execution outcomes.
- **`src/models/agent.py`:** serializable agent state, message history, tool execution records, and `AgentResponse`. Candidate/job version changes invalidate stale matching results.
- **`src/models/tool_call.py`:** shared JSON-validated `ToolCall` model for normalized conversation history.
- **`src/models/llm.py`:** provider-neutral requests/responses, tool specs, and `LLMToolCall` (a compatibility subclass of `ToolCall`).
- **`src/agents/`:** `LLMProvider` protocol/errors, scripted offline mock, and Gemini SDK adapter.
- **`src/agents/orchestrator.py`:** `CareerOrchestrator.run_turn()` builds provider requests from state, executes allowlisted calls through `ToolRegistry`, appends paired call/observation messages, enforces default limits of four tool-call rounds and eight calls, and supplies deterministic fallbacks. Tool batches roll back `AgentState` on unexpected exceptions or observation-serialization errors.
- **`src/services/app_helpers.py`:** initializes application session values, fingerprints uploaded PDF bytes, processes uploads through `analyze_resume` using a temporary PDF cleaned in `finally`, and dispatches JD analysis/matching through `ToolRegistry`. Input changes clear prior assistant messages and prevent stale matches. Gemini is constructed lazily for consented explanations, with no LLM-callable tools.
- **`app.py`:** thin entry point that configures wide layout, builds native page navigation, and renders persistent sidebar context and the Resume → Job → Evidence → Prepare journey.
- **`app_pages/`:** Dashboard, Resume Analysis, Job Analysis, Skill Intelligence, AI Career Assistant, and Preparation Roadmap. Shared session-state helpers preserve uploaded inputs across navigation. Changed inputs invalidate matching, clear old conversation messages, and reset Gemini consent. After dashboard inputs are processed, the page reruns so the sidebar context and dashboard display the same updated `AgentState`.
- **`src/ui/`:** reusable skill tags, status and KPI components, accessibility-aware chart builders, shared design tokens, and pure roadmap-tier classification. Dashboard contains the native coverage chart. Skill Intelligence filters matched/missing skills by requirement and can isolate skills listed without project-description or experience-highlight evidence.
- **`app_pages/roadmap.py`:** presents a deterministic queue ordered as missing mandatory skills, listed-only skills without project/experience evidence, and missing preferred skills. It can route a selected skill to the assistant; learning plans and interview generation remain planned.
- **`app_pages/assistant.py`:** renders gap-based prompt starters, native Streamlit chat input/messages, a privacy disclosure, session-persistent consent, short local replies to standalone greetings, and Gemini versus deterministic fallback labels. Verified evidence remains in the matching state and per-response citation state, but the UI does not render a citation expander.

## Conversation tool-call status

`ChatMessage` stores multiple structured assistant tool calls. Tool responses remain messages with `role="tool"`, `tool_name`, and `tool_call_id`. `GeminiProvider` converts these to Gemini function-call/response parts, preserving ordering and IDs. The orchestrator checks IDs against conversation history before dispatch and keeps tool responses paired for Gemini replay. The default LLM allowlist excludes `analyze_resume`; PDF paths remain under application control. The UI stores `AgentState`, `ToolRegistry`, and the active upload fingerprint in Streamlit session state. Changed or removed inputs invalidate stale matching and clear old assistant messages.

The UI displays the privacy notice before an optional Gemini request and requires explicit consent. Consent persists for the session until revoked or source inputs change. The request includes the question and prior conversation, extraction status and section counts, target role/company and recognized requirements, and the current match payload with its evidence excerpts and provenance. It excludes the raw PDF, full raw resume/JD text, contact details, and local paths. User-entered questions and conversation text are sent as entered after consent. The explanation flow constructs the orchestrator with `allowed_tools=[]`; the LLM cannot execute tools. Standalone greetings are answered locally and do not invoke the provider.

Tool observations are strict JSON, capped at 8,000 characters, and do not pass custom `ToolResult.data` through without a configured projection. Provider errors and empty responses produce a deterministic summary of current state; the assistant UI presents a concise fallback and does not expose raw provider exceptions. Stale matches are not cited. The orchestrator has offline `MockLLMProvider` tests.

## Skill evidence and score interpretation

The matcher treats a job skill as matched when a normalized complete term is
found in an eligible candidate field; it does not infer semantic equivalence.
`explicit_technical_skill` indicates a technical-skills-list match.
`project_evidence` indicates a match in project-description text, and
`experience_evidence` indicates a match in an experience highlight. A project
technology-list match is retained as evidence and can count toward coverage,
but does not set `project_evidence`. A listed term or extracted text match is
not proof of proficiency or independently verified ability.

Each category's coverage is `matched unique skills / unique recognized job
skills × 100`. Overall coverage combines mandatory at 80% and preferred at 20%,
renormalizing the weights when a category has no recognized skills. Scores are
rounded to two decimals; no recognized skills yields unavailable scores. These
values describe extracted evidence coverage only, not a hiring probability,
confidence score, or skill-proficiency measure.

## Data models

Pydantic v2 models under `src/models/` represent candidate data, job descriptions, matching evidence/results, agent state, normalized tool calls, and normalized LLM requests/responses. The PDF parser returns dataclasses (`ParsedResume` and `PageContent`), which feed the candidate extractor.
