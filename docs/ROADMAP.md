# Roadmap

## Milestone 0 — Repository bootstrap
- [x] Project structure and agent instructions
- [x] Metadata, scene detection, representative frame extraction
- [x] Optional transcription and OCR adapters
- [x] JSON report schema and Streamlit baseline
- [x] Environment verification, bug fixes, and passing test suite

## Milestone 1 — Reliable MVP
- [x] Upload validation, filename sanitization, size/duration limits, and safe temp cleanup
- [x] Persist JSON/Markdown reports and labeled contact sheet
- [x] Scene thumbnails, color swatches, and charts in UI (Streamlit + optional FastAPI studio)
- [x] Synthetic multi-scene test fixture generator (`backend/demo.py`) and comprehensive tests
- [x] Dockerfile, `.dockerignore`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`)
- [x] Multi-backend fallbacks (FFprobe/PyAV, PySceneDetect/OpenCV/PyAV, librosa/stdlib)

## Milestone 2 — Deeper understanding
- [x] Optional local CLIP/VLM adapter scaffold (`backend/analyzers/vision_models.py`)
- [x] Observable scene descriptions with evidence items and confidence scores
- [x] OCR scene/timestamp mapping and position/height estimates
- [x] Audio energy curve, silence segments, SFX spike candidates, and optional librosa BPM/beat metrics
- [x] Optical-flow (OpenCV) and block-shift (PyAV fallback) camera-motion heuristics
- [ ] Run live benchmark evaluation of Qwen2-VL / CLIP / Whisper / EasyOCR weights on real hardware

## Milestone 3 — Recreation intelligence
- [x] Per-scene editing, camera/framing, lighting/color, text, motion, and audio timeline instructions
- [x] Editing rhythm and pacing fingerprint
- [x] Practical recreation steps with free tool suggestions (DaVinci Resolve / Kdenlive / FFmpeg / Blender / Audacity)
- [x] Heuristic attention & retention-tactic markers with explicit disclaimers
- [ ] Interactive manual scene-boundary editing and re-export in UI

## Milestone 4 — Comparison and exports
- [x] Markdown and SRT subtitle exports alongside JSON
- [ ] Reference vs recreation side-by-side comparison metrics
- [ ] Self-contained HTML/PDF report export
- [ ] Optional timeline/EDL/FCPXML export where format fidelity is verified
- [ ] Plugin-based model registry and cached local model manager
