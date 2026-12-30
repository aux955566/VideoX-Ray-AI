# Antigravity Agent Instructions — VideoX-Ray AI

You are working in this repository to build a maintainable, local-first video analysis application.

## Product objective

Create an open-source tool that analyzes a user-provided video and generates:
1. Technical metadata.
2. Scene/shot segmentation with timestamps.
3. Representative frame contact sheets.
4. Audio transcription and sound observations when enabled.
5. OCR text observations when enabled.
6. Scene-by-scene visual descriptions.
7. An evidence-backed recreation blueprint.
8. JSON and human-readable reports.

Do not describe the project as capable of discovering the exact original editing project, software, plugins, source assets, prompts, or settings from a flattened rendered video. Instead, distinguish:
- `observed`: directly measurable or visible/audio evidence.
- `inferred`: plausible interpretation based on evidence.
- `unknown`: cannot be reliably determined from the rendered file.

Every inference should include a confidence value and a short evidence note.

## Default implementation decisions

- Python 3.11.
- Streamlit for the first UI.
- FastAPI can be added later; do not introduce it unless needed.
- FFmpeg/FFprobe for media operations.
- PySceneDetect for scene boundaries.
- OpenCV for frame/image operations.
- Whisper and EasyOCR are optional, lazy-loaded features.
- Keep core analysis working without network access after dependencies are installed.
- No paid API keys or mandatory cloud services.
- Use adapters/interfaces for optional models.
- Store temporary files under a unique directory in `outputs/`; clean up safely.
- Never overwrite the user's input video.
- Do not commit uploaded videos, model weights, generated reports, secrets, or caches.

## Engineering rules

- Inspect the existing repository before editing.
- Implement in small, testable increments.
- Prefer typed functions, dataclasses/Pydantic models, clear exceptions, and structured logging.
- Add unit tests for each meaningful feature.
- Validate input paths, file size, extension, duration, and subprocess arguments.
- Use subprocess argument lists, never shell=True for media commands.
- Add timeouts and useful error messages to FFmpeg/FFprobe calls.
- Avoid loading every frame into RAM; sample frames or process incrementally.
- Make optional integrations fail gracefully with an actionable message.
- Do not silently fabricate results. Missing analysis must be represented as unavailable.
- Keep dependency versions bounded and document any licensing concerns.
- Update README and docs when behavior changes.

## Build order

1. Inspect scaffold and run tests.
2. Complete metadata extraction with FFprobe.
3. Complete scene detection with PySceneDetect; provide a fallback if unavailable.
4. Extract one representative frame per scene and create a contact sheet.
5. Add optional Whisper transcription.
6. Add optional OCR.
7. Build a unified report schema with evidence and confidence.
8. Build Streamlit UI and downloadable JSON.
9. Add robust tests and setup instructions.
10. Only then add VLM-based scene descriptions and advanced analysis.

## Acceptance criteria for MVP

- `pip install -e ".[dev]"` succeeds in a clean Python 3.11 environment with FFmpeg installed.
- `streamlit run frontend/app.py` starts.
- A valid MP4/MOV/MKV/WebM can be uploaded and analyzed.
- Metadata and scene timestamps appear in the UI.
- A JSON report can be downloaded.
- Invalid/corrupt videos produce a helpful error, not a crash.
- If optional Whisper/OCR dependencies are missing, the rest of analysis still works.
- Tests pass with `pytest`.

## Do not

- Claim exact editor/plugin/font identification without direct evidence.
- Claim actual audience retention from video pixels alone.
- Upload user videos to external services without explicit opt-in.
- add face identification, biometric identity matching, or surveillance features.
- Add expensive hosted APIs as a required dependency.
- Build all advanced features before the baseline pipeline is reliable.

## First task for Antigravity

Read `README.md`, this file, `docs/ARCHITECTURE.md`, and `docs/ROADMAP.md`. Inspect the scaffold. Then implement and test the MVP in the build order above. Before making large architectural changes, explain the reason and preserve the local-first/no-paid-API requirement.
