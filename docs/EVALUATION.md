# Evaluation

## Current test status

At commit `b9fd9943d43c2102b94c0173048639822fa2ce74`, the full `unittest` suite ran **125 tests: all passed**.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Coverage includes PDF validation/extraction and partial/scanned behavior; candidate and job-description parsing; deterministic skill matching and provenance; career tool/state behavior; LLM models and providers; Gemini history conversion; and orchestrator tool-call limits, fallback, pairing, privacy-safe observations, collision rejection, and batch rollback.

This is a unit-test result, not a benchmark or extraction-quality metric. The suite has no labeled resume/JD dataset, precision/recall results, live Gemini integration test, or hiring-outcome evaluation. Do not claim general extraction or matching accuracy.
