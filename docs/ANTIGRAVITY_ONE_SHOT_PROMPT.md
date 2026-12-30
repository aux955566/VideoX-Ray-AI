# Antigravity One-Shot Build Prompt

Paste the prompt below into Antigravity after opening this repository folder.

---

You are the lead Python engineer for VideoX-Ray AI. Read `AGENTS.md`, `README.md`, `docs/ARCHITECTURE.md`, and `docs/ROADMAP.md` before coding.

Your task is to turn this starter into a reliable, runnable MVP. Work directly in the current repository.

## Non-negotiable constraints

- Local-first and free/open-source by default.
- No mandatory paid API, cloud account, or API key.
- Keep CPU-only baseline functional.
- Optional AI features must be clearly optional and fail gracefully.
- Do not claim to recover the exact original editing project, plugins, prompts, fonts, or settings from a flattened video.
- Do not claim actual audience retention from pixels. Label attention values as heuristic predictions.
- Do not add face identification or biometric identity features.
- Never upload user media to external services without explicit opt-in.
- Never commit sample user videos, model weights, secrets, or generated private media.

## Work plan

1. Inspect every file and identify missing or broken implementation.
2. Create a clean Python 3.11 setup path for Windows, macOS, and Linux.
3. Validate FFmpeg and FFprobe availability and show installation guidance.
4. Improve video upload validation, supported formats, maximum size and duration.
5. Implement safe temporary file handling and cleanup.
6. Complete metadata extraction, scene detection, representative frame extraction, and a contact sheet.
7. Improve Streamlit UI with scene thumbnails, timestamps, metadata, transcript/OCR status, limitations, and JSON download.
8. Ensure optional Whisper and EasyOCR are lazy-loaded and do not break baseline analysis.
9. Add a synthetic short video fixture generator for tests, so tests do not depend on copyrighted sample media.
10. Add tests for metadata parsing, scene schema, bad files, missing FFmpeg, and report serialization.
11. Add GitHub Actions CI for supported Python versions.
12. Add Docker support if it can be done without making FFmpeg setup fragile.
13. Update README with exact installation/run commands and troubleshooting.
14. Run tests and lint. Fix issues rather than merely listing them.

## Quality requirements

- Use type hints and small functions.
- Use structured errors and helpful UI messages.
- Avoid loading entire videos into memory.
- Use subprocess argument arrays, never `shell=True`.
- Add subprocess timeouts.
- Make output paths deterministic and safe; sanitize uploaded filenames.
- Add configurable processing limits.
- Avoid hard-coded claims when analysis is unavailable.
- Include evidence, confidence, and limitations in generated reports.
- Add a clear distinction between observed facts and inferences.

## Deliverables

- Working application that launches with `streamlit run frontend/app.py`.
- Working CLI command.
- Passing `pytest` suite.
- Updated README and docs.
- `.github/workflows/ci.yml`.
- Dockerfile and `.dockerignore` if practical.
- A concise implementation summary listing completed features, commands run, test results, known limitations, and next steps.

Do not stop after planning. Implement the MVP, run the checks, and fix failures. If a feature cannot be completed reliably, document it as a limitation instead of faking output.
