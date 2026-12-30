# VideoX-Ray AI

Open-source, local-first video analysis and recreation blueprint generator (MIT License).

> **Evidence discipline**: VideoX-Ray AI measures observable properties (`observed`), reports plausible interpretations with confidence scores (`inferred`), and marks unverifiable source details as `unknown`. It never claims to recover the exact original editing project, plugins, LUTs, fonts, prompts, or actual viewer-retention analytics from a flattened video.

## What It Analyzes

- **Technical metadata**: Duration, resolution, rotation-adjusted display size, aspect ratio, orientation, FPS, codec, pixel format, bitrate, and audio/subtitle streams.
- **Scenes & shots**: Boundary detection with timestamps, representative midpoint frames, and a labeled grid **contact sheet** (`contact_sheet.jpg`).
- **Visual style & composition**: Exposure brightness, contrast, saturation, sharpness proxy, warmth score, dominant 5-color HEX palette, 3×3 focal-zone composition proxy, lighting description, and camera-motion/zoom estimates.
- **Editing rhythm & pacing**: Cut frequency (cuts/min), average/median/min/max shot durations, pacing classification, transition estimates, and motion summary.
- **Audio, speech & OCR**:
  - Built-in audio signal metrics: RMS dBFS mean, peak dB, dynamic range, zero-crossing rate, silence segments, energy curve, SFX/onset spike candidates, and optional **librosa** tempo (BPM), beats, and spectral centroid.
  - Optional **Whisper** speech transcription with timestamps, language, speaking rate (WPM), pause count, scene alignment, and **SRT** export.
  - Optional **EasyOCR** / **PaddleOCR** on-screen text detection with JSON-safe bounding boxes, timestamps, frame bands (`upper`/`center`/`lower`), and relative height estimates.
  - Optional local **CLIP** zero-shot tags and local **VLM** scene captions (no bundled weights, no paid APIs).
- **Attention & retention heuristics**: Opening hook cues, pattern interrupts, visual brightness/motion spikes, audio energy peaks, curiosity-gap/CTA wording cues, and rough story structure estimates — explicitly labeled as heuristics, never actual audience retention.
- **Recreation blueprint**: Scene-by-scene editing instructions, suggested shot durations, camera/framing notes, lighting/color palette anchors, typography & animation guidance, audio/music/VO placement, free software suggestions, and an interactive production checklist.

## Requirements

- **Python** 3.10–3.12 (3.11 recommended)
- **FFmpeg + FFprobe** on `PATH` (recommended; automatic **PyAV** fallback is supported if the `pyav` extra is installed)
- CPU-only defaults (optional CUDA/MPS acceleration used automatically when PyTorch detects a GPU)
- No paid API keys or cloud accounts required

## Installation

### 1. Install FFmpeg

- **Ubuntu/Debian**: `sudo apt update && sudo apt install -y ffmpeg`
- **macOS (Homebrew)**: `brew install ffmpeg`
- **Windows**: `winget install Gyan.FFmpeg` or download from https://ffmpeg.org/download.html

### 2. Install VideoX-Ray AI

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,web,pyav]"

# Windows PowerShell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,web,pyav]"
```

Optional local AI / audio-feature extras (install only what you need):

```bash
pip install -e ".[audio-features]"  # librosa BPM, beats, spectral centroid
pip install -e ".[audio]"           # OpenAI Whisper local speech transcription
pip install -e ".[ocr]"             # EasyOCR on-screen text detection
pip install -e ".[paddleocr]"       # PaddleOCR alternative backend
pip install -e ".[vision]"          # transformers + torch for local CLIP / VLM
```

Copy `.env.example` to `.env` if you want to customize limits (`MAX_UPLOAD_MB`, `MAX_VIDEO_SECONDS`, `MAX_SCENES`, timeouts, or optional model names).

## Quick Start & Run Commands

### Check Environment Readiness

```bash
python3 -m backend.cli check
# or if installed as console script:
videoxray check
```

### Web UI Option A — Streamlit (default repo UI)

```bash
streamlit run frontend/app.py
```

### Web UI Option B — FastAPI Studio (no Streamlit required)

```bash
python3 -m backend.cli serve --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

### CLI Analysis

```bash
# Generate a copyright-free synthetic test clip
python3 -m backend.cli demo-clip --output outputs/demo_clip.mp4 --scenes 3 --scene-seconds 2.0

# Run full analysis (writes JSON, Markdown, contact sheet, and SRT when speech is transcribed)
python3 -m backend.cli analyze outputs/demo_clip.mp4 --output outputs/demo_report.json --verbose

# Enable optional local transcription, OCR, or vision models
python3 -m backend.cli analyze path/to/video.mp4 --output outputs/report.json --audio --ocr --whisper-model tiny
```

## Testing & Code Quality

```bash
pytest -v
ruff check backend frontend tests
python3 -m py_compile frontend/app.py
```

## Docker

```bash
docker build -t videoxray-ai .
docker run --rm -p 8501:8501 videoxray-ai
# Or run the FastAPI studio UI instead:
docker run --rm -p 8000:8000 videoxray-ai videoxray serve --host 0.0.0.0 --port 8000
```

## Documentation

- [Architecture & Multi-Backend Fallbacks](docs/ARCHITECTURE.md)
- [Example Output (Synthetic Clip)](docs/EXAMPLES.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Roadmap](docs/ROADMAP.md)
- [Third-Party & Model Licenses](THIRD_PARTY_LICENSES.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Optional Model Storage](models/README.md)

## Responsible Use

- Analyze only videos you own or are authorized to process.
- Respect copyright, privacy, publicity, and platform terms.
- Do not add or use biometric face recognition / identity matching.
- Treat attention/retention markers as heuristic estimates, never actual audience data.
- Uploaded media, outputs, `.env`, and model weights are excluded from Git by default.

## License

MIT — see [LICENSE](LICENSE). Third-party dependency and model licenses are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
