# Architecture

## Overview

VideoX-Ray AI uses a modular, local-first analysis pipeline built around typed Pydantic v2 models (`backend/models.py`). Every stage records explicit execution status (`completed`, `skipped`, `unavailable`, or `failed`) in `VideoReport.stages` so missing optional dependencies or runtime failures are never silently hidden.

## Pipeline Stages

1. **Validation** (`backend/validation.py`): Sanitizes filenames against path traversal, verifies file existence, non-empty size, allowed extensions, and configured upload size limits.
2. **Technical Metadata** (`backend/analyzers/metadata.py`): Extracts container, video stream (dimensions, rotation-adjusted display size, aspect ratio, orientation, FPS, codec, pixel format, bitrate), and primary audio/subtitle stream info via **FFprobe** (with automatic **PyAV** fallback if FFprobe is unavailable on PATH).
3. **Scene Detection** (`backend/analyzers/scenes.py`): Detects scene boundaries using **PySceneDetect** (`ContentDetector`), with **OpenCV** HSV-histogram fallback and **PyAV/Pillow** RGB-histogram fallback when upstream libraries are absent. Estimates transition types (`opening_frame`, `hard_cut`, `dissolve_or_soft_cut`, `fade_from_black`, `fade_to_black`, `flash_cut`).
4. **Representative Frames & Contact Sheet** (`backend/analyzers/frames.py`): Extracts midpoint JPEG frames per scene using **OpenCV** (or **PyAV/Pillow** fallback) and generates a labeled dark-themed grid contact sheet (`contact_sheet.jpg`).
5. **Visual Style, Composition & Motion** (`backend/analyzers/visual.py`): Computes exposure brightness, contrast std, saturation, sharpness proxy, warmth score, dominant 5-color quantized HEX palette, 3×3 rule-of-thirds focal zone proxy, style tags, and sampled frame-pair camera motion/zoom estimates (Farneback optical flow in OpenCV, or block-shift + edge-scale fallback in pure Python/PyAV).
6. **Optional Vision Models** (`backend/analyzers/vision_models.py`): Lazy-loaded local adapters for **CLIP** zero-shot tags and an optional user-configured local **VLM** via `transformers` + `torch`. Skipped or marked `unavailable` cleanly when not installed or disabled.
7. **Optional Speech Transcription** (`backend/analyzers/transcription.py`): Lazy-loaded **OpenAI Whisper** adapter with auto CPU/GPU device detection, temporary 16 kHz mono WAV extraction, speaking rate (WPM), pause counting, and scene alignment.
8. **Audio Signal Analysis** (`backend/analyzers/audio.py`): Streams audio to a temporary 16 kHz mono PCM WAV via **FFmpeg** (or **PyAV** fallback) and measures RMS dBFS mean, peak dBFS, dynamic range, zero-crossing rate, silence segments, energy curve, SFX/onset spikes, and voiceover-cut sync. Enriches with tempo (BPM), beats, and spectral centroid when optional `librosa` is installed.
9. **Optional OCR** (`backend/analyzers/ocr.py`): Lazy-loaded **EasyOCR** primary and **PaddleOCR** secondary adapters with JSON-safe float bounding boxes, scene/timestamp mapping, frame band (`upper`/`center`/`lower`), and relative line height estimates.
10. **Editing Rhythm, Attention Heuristics & Recreation Blueprint** (`backend/analyzers/editing.py`, `backend/analyzers/attention.py`, `backend/blueprint.py`): Aggregates pacing metrics, heuristic attention cues (with explicit disclaimers), and a scene-by-scene recreation blueprint plus free software recommendations and checklist.
11. **Export** (`backend/reporting.py`): Generates JSON (`VideoReport`), structured Markdown, and optional SRT subtitles.

## Dual Web Frontend Design

- **Primary UI (`frontend/app.py`)**: Streamlit app matching the original repository architecture (`streamlit run frontend/app.py`), with chunked upload streaming, sidebar environment health, live progress, scene thumbnails, color swatches, charts, recreation blueprint, and downloads.
- **Optional Zero-Streamlit Studio UI (`backend/server.py` + `frontend/web/`)**: Lightweight FastAPI + Uvicorn + Vanilla HTML/CSS/JS studio (`videoxray serve`). Added so environments that already have FastAPI/Uvicorn and PyAV (or prefer a standalone browser UI without Streamlit) can run the full web app, upload videos, poll live progress, inspect thumbnails/SVG charts, and export JSON/Markdown/SRT locally. No external CDN assets are required.

## Evidence Discipline

Every analytical claim is tagged as:
- `observed`: Directly measured from media headers, decoded pixel values, or PCM waveform samples.
- `inferred`: Heuristic interpretation supported by observable evidence, paired with a confidence value (`0.0`–`1.0`).
- `unknown`: Source details that cannot be reliably recovered from a flattened rendered video (original editor, plugins, LUTs, exact fonts, camera lens, prompts, actual audience retention).

## Memory & Safety Guarantees

- Uploaded files are streamed in 1 MiB chunks to unique run directories with sanitized filenames.
- Video streams are decoded incrementally; raw video frames are never buffered all at once in memory.
- Audio is resampled to a temporary 16 kHz mono WAV and read in small windows; temporary files are cleaned up after analysis.
- All FFmpeg/FFprobe subprocess invocations use argument arrays (`shell=False`) with configurable timeouts.
- No face recognition or biometric identity features are included.
