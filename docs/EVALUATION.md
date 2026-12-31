# Evaluation

## Current test status

At HEAD `190fdba4f51dbd42e0fc75d8828a2bddaf3ff517` plus the uncommitted Stage 4 application changes, the full `unittest` suite ran **138 tests: all passed**.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Coverage includes PDF validation/extraction and partial/scanned behavior; candidate and job-description parsing; deterministic skill matching and provenance; career tool/state behavior; LLM models and providers; Gemini history conversion; orchestrator tool-call limits, fallback, pairing, privacy-safe observations, collision rejection, and batch rollback; and application upload cleanup, state invalidation, optional mock-provider explanations, and Streamlit startup.

This is a unit-test result, not a benchmark or extraction-quality metric. The suite has no labeled resume/JD dataset, precision/recall results, live Gemini integration test, or hiring-outcome evaluation. Do not claim general extraction or matching accuracy.
