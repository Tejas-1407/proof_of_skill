# Development Log

This log records implemented repository milestones. Roadmap items are listed as pending, not completed.

## Initial project setup

- Established the Python package structure.
- Added parser, model, test, and package directories.

## Resume parsing and information extraction

- Implemented PDF path validation, PyMuPDF page extraction, page/image metadata, page boundaries, and empty/scanned/partial/success statuses.
- Implemented deterministic candidate field and section extraction with source page references.
- Added parser and extractor regression tests.

## Job analysis and deterministic matching

- Added the Pydantic `JobDescription` model and deterministic heading/technology extraction.
- Added `MatchingResult` models and `match_candidate_to_job()` with mandatory/preferred coverage and candidate evidence.

## Agent state and career tools

- Added versioned `AgentState`, conversation/tool history, and stale-match invalidation.
- Added validated registry tools for resume analysis, job-description analysis, and matching.

## LLM provider foundation

- Added provider-neutral request/response models and `LLMProvider`.
- Added scripted `MockLLMProvider` and `GeminiProvider` adapter with mocked-client tests.
- No orchestration loop or UI was implemented in this milestone.

## Milestone 4, Stage 1: conversation model improvements

- Commit `f8e5edc` added shared `ToolCall` validation and `ChatMessage.tool_calls` for structured assistant tool-call history.
- Preserved `LLMToolCall` and its existing import from `src.models.llm`.
- Added multi-call and JSON round-trip tests.
- Gemini history conversion and orchestration remained pending after Stage 1.

## Milestone 4, Stage 2: Gemini conversation history pairing

- Commit `ceaf244` serializes assistant tool calls and tool responses as Gemini function-call/response parts, preserving call IDs, names, arguments, and message order.
- Rejects missing, unmatched, or mismatched call IDs/names instead of inventing pairings; Gemini responses without call IDs are rejected.
- Added mocked SDK tests for single/multiple calls, multi-turn ordering, mixed text, response payloads, and invalid IDs. No live API calls are tested.
- The provider conversion is implemented, but orchestration and automated tool execution remain pending.

## Milestone 4, Stage 3: career orchestration

- Commit `b9fd994` added `CareerOrchestrator`, connecting `AgentState`, `ToolRegistry`, and `LLMProvider` through a bounded plain-Python turn loop.
- Default LLM tools are job-description analysis and skill matching; resume parsing remains application-controlled. Defaults cap execution at four tool-call rounds and eight calls per turn.
- Added paired conversation history, Gemini-compatible ID checks, deterministic fallback responses, evidence citations from current matches, privacy-minimized observations, and per-batch `AgentState` rollback.
- Added regression coverage for rollback, serialization failures, bounded strict-JSON observations, validation-error redaction, call-ID collisions, and offline tool flows.
- No UI, persistent store, or live Gemini test was added.

## Milestone 4, Stage 4: application integration

- Commit `ea3c77a` adds the Streamlit application interface and integration workflow.
- Added a Streamlit UI that collects a resume PDF and job-description text, displays extraction status, deterministic coverage, missing skills, and evidence page references.
- Added Streamlit-free helpers that route parsing and matching through `ToolRegistry`, stage uploads in temporary PDF files with `finally` cleanup, fingerprint uploads, and invalidate stale results/messages when either input changes or a resume is removed.
- Added an optional, consent-gated Gemini explanation path through `CareerOrchestrator` with `allowed_tools=[]`; Gemini is constructed only when an explanation is requested. Deterministic processing does not require API credentials.
- Added offline helper and Streamlit startup tests. No live Gemini API calls.

## Verified status at Stage 4

- HEAD: `ea3c77a52d6efbc9af38cc3119047c2380fff0ff` (`feat: integrate Streamlit application interface`).
- Full suite: **138 tests passed** with `.venv/bin/python -m unittest discover -s tests -v`.
- The worktree had an untracked `.agents/` directory at inspection; it was not modified.
- OCR, deployment, persistence, authentication, structured roadmap/interview features, and labeled evaluation were not implemented at this milestone.

## Candidate-first UI redesign and refinements

- Replaced the single-page experience with six native Streamlit pages while preserving `app.py` as the navigation shell and retaining existing backend contracts and session-state invalidation behavior.
- Added persistent candidate context and the Resume → Job → Evidence → Prepare journey, shared visual tokens/skill tags, a compact dashboard, structured resume/job views, and filterable candidate-facing evidence.
- Added a deterministic three-tier preparation queue: missing mandatory requirements, listed skills without project/experience examples, and missing preferred requirements. Interview generation, personalized learning plans, progress tracking, and proficiency measures remain unimplemented.
- Added gap-based assistant prompt starters and retained explicit consent and the existing privacy boundary. Gemini remains optional; no live API calls were made.
- The six-page redesign baseline is at commit `6976808111067d46daf345087e2910ba0e2a02a8` (`feat: redesign Proof-of-Skill Streamlit interface`). Follow-up UI refinements, tests, and documentation remain uncommitted.
- Added focused AppTest and roadmap-classification cases. At that stage, the full suite reported **176 tests passed** with `.venv/bin/python -m unittest discover -s tests -v`.
- Browser smoke checks at 1280px and 375px covered Dashboard, Skill Intelligence, AI Career Assistant, and Preparation Roadmap; no horizontal overflow was observed.
- `.agents/` remains untouched.

## Current implementation status (2026-12-31)

- Branch: `master`; HEAD: `d70c6bfb0a9b95aa606915a4b62cc3e6f230ea96`. The current worktree contains uncommitted application, test, and documentation changes.
- Full suite: **188 tests run; 1 skipped; all remaining tests passed** with `.venv/bin/python -m unittest discover -s tests -v`.
- Dashboard input changes trigger a rerun after processing so dashboard metrics/status and the persistent sidebar reflect the same `AgentState`. Replacement, removal, and invalid-resume cases are covered by AppTest.
- The assistant uses native Streamlit chat input/messages, preserves per-session consent until revocation or source-input changes, and clears its conversation when consent is revoked. Standalone greetings receive a short local reply; evidence remains in current match/citation state, with no evidence expander in the UI.
- The assistant system instruction asks Gemini to answer concisely, avoid unsolicited skill summaries, mention projects only when relevant, and explain requested evidence selectively. Non-greeting LLM output remains model-generated and is not independently validated.
- Gemini remains optional and consent-gated. Tests use mocked providers/clients; no live Gemini request was made.
- OCR, deployment, persistence, authentication, personalized learning plans, interview generation, and labeled evaluation remain unimplemented.
