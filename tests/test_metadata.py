"""Tests for metadata extraction, FFprobe parsing, rotation, and error handling."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from backend.analyzers.metadata import (
    _compute_aspect_ratio,
    _parse_frame_rate,
    get_video_metadata,
)
from backend.validation import MediaToolError


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        get_video_metadata("this-file-does-not-exist.mp4")


def test_parse_frame_rate_and_aspect_ratio() -> None:
    assert _parse_frame_rate("30000/1001") == 29.97
    assert _parse_frame_rate("24/1") == 24.0
    assert _parse_frame_rate("0/0") == 0.0
    assert _compute_aspect_ratio(1920, 1080) == ("16:9", "landscape")
    assert _compute_aspect_ratio(1080, 1920) == ("9:16", "portrait")
    assert _compute_aspect_ratio(1080, 1080) == ("1:1", "square")


def test_metadata_on_synthetic_clip(synthetic_video: Path) -> None:
    meta = get_video_metadata(synthetic_video)
    assert meta["width"] == 320
    assert meta["height"] == 180
    assert meta["aspect_ratio"] == "16:9"
    assert meta["orientation"] == "landscape"
    assert meta["duration_seconds"] >= 5.5
    assert meta["fps"] == pytest.approx(12.0, abs=0.5)
    assert meta["audio_streams"] == 1
    assert meta["primary_audio"]["sample_rate"] == 16000


def test_corrupt_video_raises_media_tool_error(corrupt_video: Path) -> None:
    with pytest.raises(MediaToolError):
        get_video_metadata(corrupt_video)


def test_missing_ffprobe_without_fallback_raises(synthetic_video: Path) -> None:
    with patch("backend.analyzers.metadata.shutil.which", return_value=None):
        with pytest.raises(MediaToolError, match="FFprobe not found"):
            get_video_metadata(synthetic_video, allow_pyav_fallback=False)


def test_ffprobe_json_parsing_with_rotation(synthetic_video: Path) -> None:
    fake_json = json.dumps(
        {
            "format": {
                "format_name": "mov,mp4",
                "duration": "12.5",
                "size": "123456",
                "bit_rate": "80000",
            },
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "30000/1001",
                    "pix_fmt": "yuv420p",
                    "tags": {"rotate": "90"},
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "sample_rate": "48000",
                    "bit_rate": "128000",
                    "tags": {"language": "eng"},
                },
            ],
        }
    )
    mock_proc = MagicMock(returncode=0, stdout=fake_json, stderr="")
    with patch("backend.analyzers.metadata.shutil.which", return_value="/usr/bin/ffprobe"):
        with patch("backend.analyzers.metadata.subprocess.run", return_value=mock_proc):
            meta = get_video_metadata(synthetic_video)
    assert meta["metadata_engine"] == "ffprobe"
    assert meta["rotation_degrees"] == 90
    assert meta["display_width"] == 1080
    assert meta["display_height"] == 1920
    assert meta["aspect_ratio"] == "9:16"
    assert meta["orientation"] == "portrait"
    assert meta["fps"] == 29.97
    assert meta["primary_audio"]["language"] == "eng"
