# Third-Party Dependencies & Model Licenses

VideoX-Ray AI itself is released under the **MIT License** (see `LICENSE`). Third-party packages, system binaries, and optional AI models carry their own licenses. Always verify upstream license terms before commercial redistribution.

## 1. System Tools

| Tool | License | Role | Bundled? |
| --- | --- | --- | --- |
| FFmpeg / FFprobe | LGPL v2.1+ (or GPL v2+ depending on build flags, e.g. `libx264`) | Metadata inspection, audio extraction, video transcoding | No (installed separately by user) |

## 2. Core Python Dependencies

| Package | License | Role |
| --- | --- | --- |
| `streamlit` | Apache-2.0 | Primary upload and analysis web UI (`frontend/app.py`) |
| `opencv-python-headless` | Apache-2.0 | Frame decoding, histogram scene fallback, Farneback optical flow |
| `pyscenedetect` | BSD-3-Clause | Primary scene boundary detection (`ContentDetector`) |
| `Pillow` | MIT-CMU (HPND) | Image manipulation, color palettes, contact sheets, synthetic clips |
| `pydantic` | MIT | Typed report schema and JSON validation |
| `python-dotenv` | BSD-3-Clause | Optional `.env` file loading (stdlib fallback included) |
| `numpy` | BSD-3-Clause | Numerical arrays used by OpenCV/PySceneDetect/librosa |

## 3. Optional Runtime & Web Extras

| Extra | Package | License | Role |
| --- | --- | --- | --- |
| `pyav` | `av` (PyAV) | BSD-3-Clause (links LGPL/GPL FFmpeg libs inside wheel) | Fallback metadata, scene, frame, and audio decoding when CLI tools or OpenCV are absent |
| `web` | `fastapi`, `uvicorn`, `python-multipart` | MIT / BSD-3-Clause / Apache-2.0 | Optional local FastAPI studio UI (`videoxray serve`) |
| `audio-features` | `librosa`, `soundfile` | ISC / BSD-3-Clause | Tempo (BPM), beat tracking, onset detection, spectral centroid |
| `audio` | `openai-whisper` | MIT | Optional local speech transcription |
| `ocr` | `easyocr` | Apache-2.0 | Optional on-screen text detection |
| `paddleocr` | `paddleocr` | Apache-2.0 | Alternative optional OCR backend |
| `vision` | `transformers`, `torch` | Apache-2.0 / BSD-3-Clause | Optional local CLIP / VLM runtime |
| `dev` | `pytest`, `ruff` | MIT / MIT | Testing and linting |

## 4. Optional AI Model Weights (Not Bundled)

Model weights are **never** committed to this repository. If you opt in to optional stages, models are downloaded on first use or loaded from a local cache configured by the user.

| Model Family | Typical Model ID / Size | License | Hardware Notes | First-Run Network? |
| --- | --- | --- | --- | --- |
| OpenAI Whisper | `tiny`, `base`, `small` (~75 MB – 460 MB) | MIT | CPU-compatible (`tiny`/`base`); CUDA speeds up inference | Yes, unless pre-cached in `~/.cache/whisper` |
| EasyOCR CRAFT + English recognizer | `en` (~100 MB) | Apache-2.0 (check individual language packs) | CPU-compatible; CUDA optional | Yes, unless pre-cached in `~/.EasyOCR` |
| PaddleOCR | `en` PP-OCRv4 (~15–100 MB) | Apache-2.0 | CPU-compatible | Yes, unless pre-cached |
| CLIP | `openai/clip-vit-base-patch32` (~600 MB) | MIT | CPU possible (slower); GPU recommended | Yes, unless pre-cached in Hugging Face cache |
| Local VLM (user-supplied) | User-configured `VLM_MODEL_ID` | Depends on selected model (verify model card!) | Usually 6+ GB VRAM or slow CPU | Yes, unless pointed to a local directory |
