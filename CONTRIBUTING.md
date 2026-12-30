# Contributing to VideoX-Ray AI

Thank you for helping improve VideoX-Ray AI! This project is MIT-licensed, local-first, and built around honest, evidence-backed video analysis.

## Ground Rules

1. **No mandatory paid APIs**: Keep core analysis functional offline and on CPU after installation.
2. **Evidence discipline**: Tag analytical outputs as `observed`, `inferred`, or `unknown`. Include confidence and evidence notes on inferences.
3. **Never fabricate output**: Missing models or failed stages must report `unavailable` / `failed` with actionable guidance rather than dummy data.
4. **No retention guarantees or biometric ID**: Attention signals must stay labeled as heuristic estimates. Do not add face recognition or identity matching.
5. **No committed media or weights**: Never commit user videos, sample copyrighted clips, secrets, `.env`, or large model weights. Use `backend/demo.py` to generate synthetic test clips.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,web,pyav]"
```

## Checks Before Opening a PR

```bash
ruff check backend frontend tests
pytest -v
python -m py_compile frontend/app.py
```

## Adding a New Analyzer

1. Create a focused module under `backend/analyzers/`.
2. Lazy-load any optional heavy dependency (PyTorch, Whisper, EasyOCR, librosa, transformers) inside the analyzer function.
3. Return structured Pydantic models (or JSON-safe dicts matching `backend/models.py`).
4. Wire the stage into `backend/pipeline.py` with timing and explicit `StageStatus` reporting.
5. Add unit tests under `tests/`, including tests for graceful behavior when optional packages are missing.
6. Document any new dependency and model license in `THIRD_PARTY_LICENSES.md`.
