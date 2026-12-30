"""Optional local speech transcription via OpenAI Whisper (lazy-loaded)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from backend.analyzers.audio import extract_mono_wav
from backend.validation import detect_compute_device

logger = logging.getLogger("videoxray.transcription")


def _find_scene_index(timestamp: float, scenes: list[dict[str, Any]] | None) -> int | None:
    if not scenes:
        return None
    for scene in scenes:
        if scene["start_seconds"] <= timestamp <= scene["end_seconds"]:
            return int(scene["scene_index"])
    return None


def transcribe_audio(
    video_path: str | Path,
    model_name: str = "base",
    *,
    device_preference: str = "auto",
    scenes: list[dict[str, Any]] | None = None,
    has_audio_stream: bool = True,
) -> dict[str, Any]:
    """Transcribe speech using local Whisper if installed; fail gracefully otherwise."""
    if not has_audio_stream:
        return {
            "available": False,
            "model": model_name,
            "segments": [],
            "reason": "The video file contains no audio stream to transcribe.",
        }

    try:
        import whisper
    except ImportError:
        return {
            "available": False,
            "model": model_name,
            "segments": [],
            "reason": (
                "Optional Whisper package missing. Install with: pip install -e '.[audio]'"
            ),
        }

    device = detect_compute_device(device_preference)
    if device == "mps":
        # Whisper on MPS can be unstable in some PyTorch versions; prefer CPU fallback.
        device = "cpu"
    use_fp16 = device == "cuda"

    try:
        with tempfile.TemporaryDirectory(prefix="videoxray_whisper_") as tmp:
            wav_path = Path(tmp) / "speech.wav"
            target_input = str(video_path)
            if extract_mono_wav(video_path, wav_path, sample_rate=16_000):
                target_input = str(wav_path)

            model = whisper.load_model(model_name, device=device)
            result = model.transcribe(target_input, fp16=use_fp16)

        raw_segments = result.get("segments", []) or []
        segments: list[dict[str, Any]] = []
        word_count = 0
        pause_count = 0
        prev_end = 0.0
        for item in raw_segments:
            text = str(item.get("text", "")).strip()
            start = round(float(item.get("start", 0.0)), 3)
            end = round(float(item.get("end", start)), 3)
            if not text:
                continue
            word_count += len(text.split())
            if segments and (start - prev_end) >= 0.8:
                pause_count += 1
            prev_end = max(prev_end, end)
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "text": text,
                    "scene_index": _find_scene_index(start, scenes),
                }
            )

        speech_span = (
            max(0.1, segments[-1]["end"] - segments[0]["start"]) if segments else 0.0
        )
        wpm = round((word_count / speech_span) * 60.0, 1) if speech_span > 0 else None

        return {
            "available": True,
            "model": model_name,
            "language": result.get("language"),
            "device": device,
            "word_count": word_count,
            "speaking_rate_wpm": wpm,
            "pause_count": pause_count,
            "segments": segments,
            "reason": "",
        }
    except Exception as exc:
        logger.warning("Whisper transcription failed: %s", exc)
        return {
            "available": False,
            "model": model_name,
            "device": device,
            "segments": [],
            "reason": (
                f"Whisper failed at runtime: {exc}. If offline, pre-download the '{model_name}' "
                "model cache before running."
            ),
        }
