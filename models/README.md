# Model Storage & Optional Local Weights

Do **not** commit model weights to Git. Download models at runtime or configure local cache directories (`HF_HOME`, `~/.cache/whisper`, `~/.EasyOCR`).

For full dependency and model license details, see `../THIRD_PARTY_LICENSES.md`.

| Adapter | Extra | Default Model | Notes |
| --- | --- | --- | --- |
| Whisper transcription | `.[audio]` | `base` (`WHISPER_MODEL`) | Use `tiny` for faster CPU transcription |
| EasyOCR | `.[ocr]` | `en` (`OCR_LANGUAGES`) | Runs on CPU by default, uses CUDA if available |
| PaddleOCR | `.[paddleocr]` | `en` | Automatic fallback if EasyOCR is absent/fails |
| CLIP zero-shot | `.[vision]` | `openai/clip-vit-base-patch32` (`CLIP_MODEL_ID`) | Only loaded when `--vision` / checkbox enabled |
| Local VLM | `.[vision]` | *(empty by default)* (`VLM_MODEL_ID`) | Supply any local/HF image-to-text model ID compatible with `transformers` |

Verify model checksums, licenses, hardware requirements, and network-access constraints before deploying in production or offline environments.
