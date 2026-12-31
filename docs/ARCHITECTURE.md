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
- **`src/services/skill_matcher.py`:** `match_candidate_to_job()` performs exact normalized/limited-alias matching; returns separate mandatory/preferred coverage, missing skills, and evidence.
- **`src/tools/career_tools.py`:** `ToolRegistry` validates and dispatches `analyze_resume`, `analyze_job_description`, and `match_skills`, stores results in `AgentState`, and records execution outcomes.
- **`src/models/agent.py`:** serializable agent state, message history, tool execution records, and `AgentResponse`. Candidate/job version changes invalidate stale matching results.
- **`src/models/tool_call.py`:** shared JSON-validated `ToolCall` model for normalized conversation history.
- **`src/models/llm.py`:** provider-neutral requests/responses, tool specs, and `LLMToolCall` (a compatibility subclass of `ToolCall`).
- **`src/agents/`:** `LLMProvider` protocol/errors, scripted offline mock, and Gemini SDK adapter.
- **`src/agents/orchestrator.py`:** `CareerOrchestrator.run_turn()` builds provider requests from state, executes allowlisted calls through `ToolRegistry`, appends paired call/observation messages, enforces default limits of four tool-call rounds and eight calls, and supplies deterministic fallbacks. Tool batches roll back `AgentState` on unexpected exceptions or observation-serialization errors.
- **`src/services/app_helpers.py`:** initializes application session values, fingerprints uploaded PDF bytes, processes uploads through `analyze_resume` using a temporary PDF cleaned in `finally`, and dispatches JD analysis/matching through `ToolRegistry`. Input changes clear prior assistant messages and prevent stale matches. Gemini is constructed lazily for consented explanations, with no LLM-callable tools.
- **`app.py`:** thin entry point that configures wide layout, builds native page navigation, and renders persistent sidebar context and the Resume → Job → Evidence → Prepare journey.
- **`app_pages/`:** Dashboard, Resume Analysis, Job Analysis, Skill Intelligence, AI Career Assistant, and Preparation Roadmap. Shared session-state helpers preserve uploaded inputs and assistant drafts across navigation; changed inputs invalidate matching and reset Gemini consent.
- **`src/ui/`:** reusable skill tags, status and KPI components, accessibility-aware chart builders, shared design tokens, and pure roadmap-tier classification. Dashboard contains the native coverage chart. Skill Intelligence filters matched/missing skills by requirement and can isolate listed skills without project/experience evidence.
- **`app_pages/roadmap.py`:** presents a deterministic queue ordered as missing mandatory skills, listed-only skills without project/experience evidence, and missing preferred skills. It can route a selected skill to the assistant; learning plans and interview generation remain planned.
- **`app_pages/assistant.py`:** renders gap-based prompt starters, conversation history, the explicit privacy disclosure, consent, Gemini versus deterministic fallback status, and evidence citations. The UI does not display raw provider errors or send raw resume/JD text.

## Conversation tool-call status

`ChatMessage` stores multiple structured assistant tool calls. Tool responses remain messages with `role="tool"`, `tool_name`, and `tool_call_id`. `GeminiProvider` converts these to Gemini function-call/response parts, preserving ordering and IDs. The orchestrator checks IDs against conversation history before dispatch and keeps tool responses paired for Gemini replay. The default LLM allowlist excludes `analyze_resume`; PDF paths remain under application control. The UI stores `AgentState`, `ToolRegistry`, and the active upload fingerprint in Streamlit session state. Changed or removed inputs invalidate stale matching and clear old assistant messages.

The UI displays the privacy notice before any optional Gemini request and requires the user's consent. The disclosure lists the question, conversation, extraction summary, role/requirements, match, and selected evidence that may be sent, and excludes contact details, filenames, raw resume/JD text, and local paths. The LLM is not allowed to execute tools in this explanation flow.

Tool observations are strict JSON, capped at 8,000 characters, and do not pass custom `ToolResult.data` through without a configured projection. Provider errors and empty responses use a deterministic summary of current state; stale matches are not cited. The orchestrator has offline `MockLLMProvider` tests.

## Data models

Pydantic v2 models under `src/models/` represent candidate data, job descriptions, matching evidence/results, agent state, normalized tool calls, and normalized LLM requests/responses. The PDF parser returns dataclasses (`ParsedResume` and `PageContent`), which feed the candidate extractor.
