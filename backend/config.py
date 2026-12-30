"""Configuration and logging helpers for VideoX-Ray AI."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def _load_env_file(env_path: Path) -> None:
    """Load simple KEY=VALUE entries from .env using python-dotenv or a stdlib fallback."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
        return
    except ImportError:
        pass
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return


_load_env_file(ROOT_DIR / ".env")


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


OUTPUT_DIR = Path(os.getenv("VIDEOXRAY_OUTPUT_DIR", str(ROOT_DIR / "outputs")))
UPLOAD_DIR = Path(os.getenv("VIDEOXRAY_UPLOAD_DIR", str(ROOT_DIR / "uploads")))
MODELS_DIR = Path(os.getenv("VIDEOXRAY_MODELS_DIR", str(ROOT_DIR / "models")))

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"})

MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 500)
MAX_VIDEO_SECONDS = _env_int("MAX_VIDEO_SECONDS", 3600)
MAX_SCENES = _env_int("MAX_SCENES", 200)
MAX_OCR_FRAMES = _env_int("MAX_OCR_FRAMES", 60)
FRAME_SAMPLE_EVERY_SECONDS = _env_float("FRAME_SAMPLE_EVERY_SECONDS", 2.0, minimum=0.2)
SCENE_THRESHOLD = _env_float("SCENE_THRESHOLD", 27.0, minimum=1.0)
MIN_SCENE_LEN_SECONDS = _env_float("MIN_SCENE_LEN_SECONDS", 0.5, minimum=0.1)

FFPROBE_TIMEOUT_SECONDS = _env_int("FFPROBE_TIMEOUT_SECONDS", 60)
FFMPEG_TIMEOUT_SECONDS = _env_int("FFMPEG_TIMEOUT_SECONDS", 300)

ENABLE_TRANSCRIPTION_DEFAULT = _env_bool("ENABLE_TRANSCRIPTION", False)
ENABLE_OCR_DEFAULT = _env_bool("ENABLE_OCR", False)
ENABLE_AUDIO_ANALYSIS_DEFAULT = _env_bool("ENABLE_AUDIO_ANALYSIS", True)
ENABLE_VISION_MODELS_DEFAULT = _env_bool("ENABLE_VISION_MODELS", False)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base").strip() or "base"
OCR_LANGUAGES = [
    lang.strip() for lang in os.getenv("OCR_LANGUAGES", "en").split(",") if lang.strip()
] or ["en"]
CLIP_MODEL_ID = (
    os.getenv("CLIP_MODEL_ID", "openai/clip-vit-base-patch32").strip()
    or "openai/clip-vit-base-patch32"
)
VLM_MODEL_ID = os.getenv("VLM_MODEL_ID", "").strip()
DEVICE_PREFERENCE = os.getenv("DEVICE_PREFERENCE", "auto").strip().lower() or "auto"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class AnalysisConfig:
    """Per-run configuration passed into the analysis pipeline."""

    enable_audio_analysis: bool = ENABLE_AUDIO_ANALYSIS_DEFAULT
    enable_transcription: bool = ENABLE_TRANSCRIPTION_DEFAULT
    enable_ocr: bool = ENABLE_OCR_DEFAULT
    enable_vision_models: bool = ENABLE_VISION_MODELS_DEFAULT
    whisper_model: str = WHISPER_MODEL
    ocr_languages: tuple[str, ...] = tuple(OCR_LANGUAGES)
    clip_model_id: str = CLIP_MODEL_ID
    vlm_model_id: str = VLM_MODEL_ID
    device_preference: str = DEVICE_PREFERENCE
    scene_threshold: float = SCENE_THRESHOLD
    min_scene_len_seconds: float = MIN_SCENE_LEN_SECONDS
    max_scenes: int = MAX_SCENES
    max_ocr_frames: int = MAX_OCR_FRAMES
    max_video_seconds: int = MAX_VIDEO_SECONDS
    max_upload_mb: int = MAX_UPLOAD_MB
    create_contact_sheet: bool = True
    motion_sample_frames: int = 5
    ffprobe_timeout_seconds: int = FFPROBE_TIMEOUT_SECONDS
    ffmpeg_timeout_seconds: int = FFMPEG_TIMEOUT_SECONDS


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure and return the root package logger without duplicating handlers."""
    target_level = (level or LOG_LEVEL).upper()
    logger = logging.getLogger("videoxray")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, target_level, logging.INFO))
    return logger
