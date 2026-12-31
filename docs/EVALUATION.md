# Evaluation

## Current test status

At commit `ceaf244f57eee36e54e62add8384709c2fe04946`, the full `unittest` suite ran **99 tests: all passed**.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Coverage includes PDF validation/extraction and partial/scanned behavior; candidate and job-description parsing; deterministic skill matching and provenance; career tool/state behavior; LLM models, mock provider, Gemini adapter history conversion and ID validation, and structured conversation tool-call serialization.

This is a unit-test result, not a benchmark or extraction-quality metric. The suite has no labeled resume/JD dataset, precision/recall results, live Gemini integration test, or hiring-outcome evaluation. Do not claim general extraction or matching accuracy.
