# Troubleshooting

## FFprobe / FFmpeg not found

Symptoms: `FFprobe not found` or metadata/audio stages fall back to `pyav` (or fail if PyAV is absent).

Fix:
- **Ubuntu/Debian**: `sudo apt update && sudo apt install -y ffmpeg`
- **macOS (Homebrew)**: `brew install ffmpeg`
- **Windows**: `winget install Gyan.FFmpeg` or download builds from https://ffmpeg.org/download.html and add `bin/` to `PATH`.
- Verify with `ffmpeg -version`, `ffprobe -version`, and `videoxray check`.

## `streamlit: command not found`

Install the core dependencies inside your virtual environment:

```bash
pip install -e ".[dev]"
streamlit run frontend/app.py
```

If you only have FastAPI/Uvicorn available (or prefer a standalone HTML/JS UI without Streamlit):

```bash
pip install -e ".[web,pyav]"
videoxray serve --host 127.0.0.1 --port 8000
```

## Optional Whisper / EasyOCR / PaddleOCR / CLIP errors

- **Missing package**: Install the matching extra:
  - `pip install -e ".[audio]"` (Whisper)
  - `pip install -e ".[audio-features]"` (librosa BPM/beats/spectral metrics)
  - `pip install -e ".[ocr]"` (EasyOCR)
  - `pip install -e ".[paddleocr]"` (PaddleOCR)
  - `pip install -e ".[vision]"` (transformers + PyTorch)
- **Offline runtime error**: Optional AI models download weights on first use. Run once with network access or copy pre-downloaded caches (`~/.cache/whisper`, `~/.EasyOCR`, `~/.cache/huggingface`) into the offline environment.
- **Slow CPU inference**: Use `--whisper-model tiny` (or `base`), lower `--max-scenes`, or keep `ENABLE_VISION_MODELS=false` unless a CUDA GPU is available.

## Large or long videos hit limits or timeouts

Adjust values in `.env` (copied from `.env.example`):

- `MAX_UPLOAD_MB` (default `500`)
- `MAX_VIDEO_SECONDS` (default `3600`)
- `MAX_SCENES` (default `200`)
- `FFMPEG_TIMEOUT_SECONDS` (default `300`)
- `FFPROBE_TIMEOUT_SECONDS` (default `60`)

## Corrupt or unsupported video error

Check that the file has a valid video stream and extension (`.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`, `.avi`). Try re-muxing or transcoding with FFmpeg:

```bash
ffmpeg -i broken_input.mov -c:v libx264 -pix_fmt yuv420p -c:a aac fixed.mp4
```

## `Pillow` version conflict

If installing on Python 3.12 with Pillow 13 preinstalled, verify `pyproject.toml` and `requirements.txt` specify `Pillow>=10,<14`.
