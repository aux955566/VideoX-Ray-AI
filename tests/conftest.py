"""Shared pytest fixtures generating synthetic media without copyrighted files."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.demo import generate_synthetic_video


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a 3-scene 6s synthetic MP4 with animated objects and audio+silence."""
    out = tmp_path_factory.mktemp("media") / "synthetic_3scene.mp4"
    return generate_synthetic_video(
        out,
        width=320,
        height=180,
        fps=12,
        scene_seconds=2.0,
        num_scenes=3,
        include_audio=True,
    )


@pytest.fixture(scope="session")
def silent_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a 1-scene 2s synthetic MP4 with no audio stream."""
    out = tmp_path_factory.mktemp("media") / "silent_1scene.mp4"
    return generate_synthetic_video(
        out,
        width=320,
        height=180,
        fps=12,
        scene_seconds=2.0,
        num_scenes=1,
        include_audio=False,
    )


@pytest.fixture()
def corrupt_video(tmp_path: Path) -> Path:
    p = tmp_path / "corrupt.mp4"
    p.write_bytes(b"not a real video container payload 123456")
    return p
