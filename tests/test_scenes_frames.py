"""Tests for scene detection, frame extraction, contact sheet, visuals, and editing stats."""

from __future__ import annotations

from pathlib import Path

from backend.analyzers.editing import analyze_editing
from backend.analyzers.frames import build_contact_sheet, extract_representative_frames
from backend.analyzers.scenes import detect_scenes
from backend.analyzers.visual import analyze_scene_visuals


def test_detect_scenes_and_extract_frames(synthetic_video: Path, tmp_path: Path) -> None:
    scenes = detect_scenes(synthetic_video, fps=12.0, min_scene_len_seconds=0.5)
    assert len(scenes) >= 3
    assert scenes[0]["start_seconds"] == 0.0
    assert scenes[-1]["end_seconds"] >= 5.5

    with_frames = extract_representative_frames(synthetic_video, scenes, tmp_path / "frames")
    for s in with_frames:
        assert s["representative_frame"] is not None
        assert Path(s["representative_frame"]).is_file()

    sheet = build_contact_sheet(with_frames, tmp_path / "contact_sheet.jpg")
    assert sheet is not None
    assert Path(sheet).is_file()

    profiles = analyze_scene_visuals(synthetic_video, with_frames, motion_sample_frames=4)
    assert len(profiles) == len(with_frames)
    for scene, prof in zip(with_frames, profiles, strict=False):
        assert len(prof["color_palette"]) >= 1
        assert 0.0 <= prof["brightness_mean"] <= 255.0
        assert prof["scene_description"]
        scene["visual"] = prof

    editing = analyze_editing(with_frames, duration_seconds=6.0)
    assert editing.scene_count == len(with_frames)
    assert editing.cuts_detected == len(with_frames) - 1
    assert editing.cuts_per_minute > 0
    assert editing.average_shot_duration_seconds > 0


def test_single_scene_and_max_scenes(silent_video: Path, synthetic_video: Path) -> None:
    single = detect_scenes(silent_video, fps=12.0)
    assert len(single) == 1
    ed = analyze_editing(single, duration_seconds=2.0)
    assert ed.pacing_label == "single_continuous_take"

    capped = detect_scenes(synthetic_video, fps=12.0, max_scenes=2)
    assert len(capped) == 2
