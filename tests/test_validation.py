"""Tests for file validation, filename sanitization, and environment checks."""

from pathlib import Path

import pytest

from backend.validation import (
    ValidationError,
    check_environment,
    detect_compute_device,
    sanitize_filename,
    validate_video_file,
)


def test_sanitize_filename_blocks_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.mp4") == "passwd.mp4"
    assert sanitize_filename("..\\..\\clip name!@#.MOV") == "clip_name.mov"
    assert sanitize_filename("...") == "video.mp4"
    long_name = "a" * 150 + ".webm"
    assert len(sanitize_filename(long_name)) <= 85


def test_validate_video_file_checks(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_video_file(tmp_path / "missing.mp4")

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(ValidationError, match="empty"):
        validate_video_file(empty)

    txt = tmp_path / "notes.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(ValidationError, match="Unsupported"):
        validate_video_file(txt)

    big = tmp_path / "big.mp4"
    big.write_bytes(b"0" * (2 * 1024 * 1024))
    with pytest.raises(ValidationError, match="limit"):
        validate_video_file(big, max_upload_mb=1)


def test_environment_and_device() -> None:
    env = check_environment()
    assert "ffmpeg" in env
    assert "ffprobe" in env
    assert "optional_packages" in env
    assert detect_compute_device("cpu") == "cpu"
    assert detect_compute_device("auto") in {"cpu", "cuda", "mps"}
