"""Tests for audio extraction/analysis, attention heuristics, optional adapters, and blueprint."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.analyzers.attention import analyze_attention_heuristics
from backend.analyzers.audio import analyze_audio
from backend.analyzers.editing import analyze_editing
from backend.analyzers.metadata import get_video_metadata
from backend.analyzers.ocr import _to_json_bbox, extract_ocr
from backend.analyzers.transcription import transcribe_audio
from backend.analyzers.vision_models import analyze_with_vision_models
from backend.blueprint import generate_recreation_blueprint
from backend.models import OcrResult, SceneRecord, TranscriptResult, VideoReport
from backend.reporting import render_markdown_report, render_srt


def test_audio_analysis_with_and_without_audio(synthetic_video: Path, silent_video: Path) -> None:
    meta = get_video_metadata(synthetic_video)
    audio = analyze_audio(synthetic_video, meta)
    assert audio.available is True
    assert audio.has_audio_stream is True
    assert audio.rms_db_mean is not None
    assert audio.peak_db is not None
    assert len(audio.energy_curve) > 0
    assert audio.silence_ratio > 0.05  # Synthetic clip includes silence gap

    s_meta = get_video_metadata(silent_video)
    s_audio = analyze_audio(silent_video, s_meta)
    assert s_audio.available is False
    assert s_audio.has_audio_stream is False


def test_attention_heuristics_and_cues(synthetic_video: Path, silent_video: Path) -> None:
    meta = get_video_metadata(synthetic_video)
    audio = analyze_audio(synthetic_video, meta)
    scenes = [
        {"scene_index": 1, "start_seconds": 0.0, "end_seconds": 2.0, "duration_seconds": 2.0, "transition_in": "opening_frame", "visual": {"brightness_mean": 40.0, "motion_magnitude": 2.2}},
        {"scene_index": 2, "start_seconds": 2.0, "end_seconds": 6.0, "duration_seconds": 4.0, "transition_in": "hard_cut", "visual": {"brightness_mean": 130.0, "motion_magnitude": 0.5}},
    ]
    editing = analyze_editing(scenes, 6.0)
    transcript = [{"start": 0.2, "end": 1.8, "text": "Wait, why do creators miss this?"}]
    ocr = [{"timestamp_seconds": 5.0, "text": "Subscribe now"}]
    att = analyze_attention_heuristics(scenes, editing, audio, transcript, ocr, 6.0)
    assert "heuristic" in att.disclaimer.lower()
    cats = {m.category for m in att.markers}
    assert "hook" in cats
    assert "visual_change" in cats
    assert "curiosity_gap" in cats
    assert "call_to_action" in cats


def test_optional_adapters_degrade_gracefully(synthetic_video: Path) -> None:
    real_import = builtins.__import__

    def block_optional(name, *args, **kwargs):
        if name in {"whisper", "easyocr", "paddleocr", "transformers", "torch"}:
            raise ImportError(f"Simulated missing {name}")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=block_optional):
        tr = transcribe_audio(synthetic_video)
        assert tr["available"] is False
        assert "whisper" in tr["reason"].lower()

        ocr = extract_ocr([synthetic_video])
        assert ocr["available"] is False
        assert "easyocr" in ocr["reason"].lower()

        vis = analyze_with_vision_models(
            [{"scene_index": 1, "representative_frame": str(synthetic_video)}]
        )
        assert vis["available"] is False
        assert "vision" in vis["reason"].lower()


def test_ocr_bbox_json_safe_and_whisper_mock(tmp_path: Path) -> None:
    class FakeScalar:
        def __init__(self, v: int) -> None:
            self._v = v

        def __float__(self) -> float:
            return float(self._v)

    raw_bbox = [[FakeScalar(10), FakeScalar(20)], [FakeScalar(100), FakeScalar(20)], [FakeScalar(100), FakeScalar(60)], [FakeScalar(10), FakeScalar(60)]]
    cleaned = _to_json_bbox(raw_bbox)
    assert json.dumps(cleaned)  # Must be JSON-serializable

    # Mock whisper module returning 2 segments
    fake_whisper = SimpleNamespace(
        load_model=lambda *_a, **_k: SimpleNamespace(
            transcribe=lambda *_a, **_k: {
                "language": "en",
                "segments": [
                    {"start": 0.1, "end": 1.5, "text": "Hello world test."},
                    {"start": 2.6, "end": 4.0, "text": "Subscribe for more tips."},
                ],
            }
        )
    )
    with patch.dict("sys.modules", {"whisper": fake_whisper}):
        tr = transcribe_audio(
            tmp_path / "unused.mp4",
            model_name="tiny",
            scenes=[
                {"scene_index": 1, "start_seconds": 0.0, "end_seconds": 2.0},
                {"scene_index": 2, "start_seconds": 2.0, "end_seconds": 5.0},
            ],
            has_audio_stream=True,
        )
    assert tr["available"] is True
    assert tr["word_count"] == 7
    assert tr["pause_count"] == 1
    assert tr["segments"][0]["scene_index"] == 1
    assert tr["segments"][1]["scene_index"] == 2


def test_blueprint_markdown_and_srt() -> None:
    meta = {
        "filename": "clip.mp4",
        "duration_seconds": 6.0,
        "width": 1280,
        "height": 720,
        "aspect_ratio": "16:9",
        "orientation": "landscape",
        "fps": 30.0,
        "audio_streams": 1,
        "metadata_engine": "ffprobe",
    }
    scenes = [
        SceneRecord(scene_index=1, start_seconds=0.0, end_seconds=3.0, duration_seconds=3.0, transition_in="opening_frame"),
        SceneRecord(scene_index=2, start_seconds=3.0, end_seconds=6.0, duration_seconds=3.0, transition_in="hard_cut"),
    ]
    editing = analyze_editing([s.model_dump() for s in scenes], 6.0)
    tr = TranscriptResult(
        available=True,
        language="en",
        model="tiny",
        word_count=5,
        speaking_rate_wpm=100.0,
        segments=[{"start": 0.5, "end": 2.5, "text": "Welcome to VideoX-Ray AI.", "scene_index": 1}],
    )
    bp = generate_recreation_blueprint(meta, scenes, editing, analyze_audio.__globals__["AudioAnalysis"](), tr, OcrResult())
    assert len(bp.scene_instructions) == 2
    assert len(bp.suggested_free_software_and_assets) >= 4
    assert len(bp.production_checklist) >= 5

    report = VideoReport(
        source_name="clip.mp4",
        metadata=meta,
        scenes=scenes,
        editing=editing,
        transcript=tr,
        recreation_blueprint=bp,
    )
    md = render_markdown_report(report)
    assert "# VideoX-Ray AI Report: clip.mp4" in md
    assert "Recreation Blueprint" in md
    assert "Heuristic" in md

    srt = render_srt(report)
    assert "00:00:00,500 --> 00:00:02,500" in srt
    assert "Welcome to VideoX-Ray AI." in srt
