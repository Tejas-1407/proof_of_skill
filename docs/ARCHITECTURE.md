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
```

The LLM-provider path is not connected to an orchestrator or application entry point. Gemini history conversion is implemented, but no turn loop executes returned tool calls.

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
- **`app.py`:** currently empty; no UI or runtime orchestration.

## Conversation tool-call status

`ChatMessage` stores multiple structured assistant tool calls. Tool responses remain messages with `role="tool"`, `tool_name`, and `tool_call_id`. `GeminiProvider` converts assistant calls and tool responses to Gemini function-call/response parts, preserving order, names, arguments, and IDs. It rejects missing, unmatched, or name-mismatched IDs rather than fabricating pairings. This is history conversion only: there is no orchestrator to execute calls or run a complete conversational tool loop.

## Data models

Pydantic v2 models under `src/models/` represent candidate data, job descriptions, matching evidence/results, agent state, normalized tool calls, and normalized LLM requests/responses. The PDF parser returns dataclasses (`ParsedResume` and `PageContent`), which feed the candidate extractor.
