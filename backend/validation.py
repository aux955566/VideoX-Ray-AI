"""Input validation, filename sanitization, and environment checks."""

from __future__ import annotations

import importlib.util
import re
import shutil
from pathlib import Path
from typing import Any

from backend.config import MAX_UPLOAD_MB, SUPPORTED_VIDEO_EXTENSIONS


class ValidationError(ValueError):
    """Raised when an input video or option fails validation."""


class MediaToolError(RuntimeError):
    """Raised when FFmpeg/FFprobe is missing, times out, or fails to parse media."""


_SAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str, fallback: str = "uploaded_video.mp4") -> str:
    """Return a safe, single-segment filename without directory traversal."""
    base = Path(filename.replace("\\", "/")).name.strip()
    if not base or base in {".", ".."}:
        return fallback
    stem = Path(base).stem
    suffix = Path(base).suffix.lower()
    clean_stem = _SAFE_CHARS_RE.sub("_", stem).strip("._-") or "video"
    clean_stem = clean_stem[:80]
    if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
        suffix = Path(fallback).suffix.lower()
    return f"{clean_stem}{suffix}"


def validate_video_file(
    video_path: str | Path,
    *,
    max_upload_mb: int = MAX_UPLOAD_MB,
    allowed_extensions: frozenset[str] = SUPPORTED_VIDEO_EXTENSIONS,
) -> Path:
    """Validate that a local video path exists, is non-empty, supported, and within size limits."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValidationError(f"Path is not a regular file: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise ValidationError(f"Video file is empty (0 bytes): {path.name}")

    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise ValidationError(
            f"File '{path.name}' is {size_mb:.1f} MB, exceeding the configured "
            f"{max_upload_mb} MB limit."
        )

    suffix = path.suffix.lower()
    if suffix and suffix not in allowed_extensions:
        supported = ", ".join(sorted(allowed_extensions))
        raise ValidationError(
            f"Unsupported video format '{suffix}'. Supported formats: {supported}"
        )
    return path


def has_module(module_name: str) -> bool:
    """Return True if an optional Python module can be found without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def detect_compute_device(preference: str = "auto") -> str:
    """Resolve the best available compute device ('cuda', 'mps', or 'cpu')."""
    pref = (preference or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"

    if has_module("torch"):
        try:
            import torch

            if pref == "cuda":
                return "cuda" if torch.cuda.is_available() else "cpu"
            if pref == "mps":
                mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                return "mps" if mps_avail else "cpu"
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            return "cpu"
    return "cpu"


def get_ffmpeg_install_hint() -> str:
    """Return cross-platform FFmpeg installation instructions."""
    return (
        "Install FFmpeg/FFprobe and ensure they are on PATH:\n"
        "- Ubuntu/Debian: sudo apt update && sudo apt install -y ffmpeg\n"
        "- macOS (Homebrew): brew install ffmpeg\n"
        "- Windows: https://ffmpeg.org/download.html (or winget install Gyan.FFmpeg)"
    )


def check_environment() -> dict[str, Any]:
    """Inspect system media tools, Python dependencies, optional AI packages, and GPU."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    gpu_device = detect_compute_device("auto")

    return {
        "ffmpeg": {"installed": bool(ffmpeg_path), "path": ffmpeg_path},
        "ffprobe": {"installed": bool(ffprobe_path), "path": ffprobe_path},
        "compute_device": gpu_device,
        "core_packages": {
            "cv2": has_module("cv2"),
            "scenedetect": has_module("scenedetect"),
            "PIL": has_module("PIL"),
            "pydantic": has_module("pydantic"),
            "numpy": has_module("numpy"),
            "streamlit": has_module("streamlit"),
        },
        "optional_packages": {
            "av": has_module("av"),
            "librosa": has_module("librosa"),
            "whisper": has_module("whisper"),
            "easyocr": has_module("easyocr"),
            "paddleocr": has_module("paddleocr"),
            "transformers": has_module("transformers"),
            "torch": has_module("torch"),
            "fastapi": has_module("fastapi"),
            "uvicorn": has_module("uvicorn"),
        },
        "ffmpeg_install_hint": get_ffmpeg_install_hint()
        if not (ffmpeg_path and ffprobe_path)
        else "",
    }
