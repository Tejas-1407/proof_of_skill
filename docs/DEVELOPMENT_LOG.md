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

## Current verified status

- HEAD: `ceaf244f57eee36e54e62add8384709c2fe04946`.
- Full suite: 99 tests passed using `.venv/bin/python -m unittest discover -s tests -v`.
- OCR, conversational orchestration, automated tool execution, UI, deployment, and labeled evaluation are not implemented.
