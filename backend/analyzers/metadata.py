"""Video and audio stream metadata extraction via FFprobe (with PyAV fallback)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from backend.config import FFPROBE_TIMEOUT_SECONDS
from backend.validation import MediaToolError, get_ffmpeg_install_hint


def _parse_frame_rate(raw: str | None) -> float:
    if not raw or raw in {"0/0", "0", "N/A"}:
        return 0.0
    try:
        value = float(Fraction(raw))
    except (ValueError, ZeroDivisionError):
        try:
            value = float(raw)
        except ValueError:
            return 0.0
    return round(value, 3) if math.isfinite(value) and value >= 0 else 0.0


def _compute_aspect_ratio(width: int | None, height: int | None) -> tuple[str | None, str | None]:
    if not width or not height or width <= 0 or height <= 0:
        return None, None
    ratio = width / height
    known = [
        (16 / 9, "16:9"),
        (9 / 16, "9:16"),
        (1.0, "1:1"),
        (4 / 3, "4:3"),
        (3 / 4, "3:4"),
        (4 / 5, "4:5"),
        (21 / 9, "21:9"),
        (2.39, "2.39:1"),
        (3 / 2, "3:2"),
        (2 / 3, "2:3"),
    ]
    closest_val, closest_label = min(known, key=lambda item: abs(item[0] - ratio))
    if abs(closest_val - ratio) < 0.04:
        label = closest_label
    else:
        divisor = math.gcd(width, height)
        label = f"{width // divisor}:{height // divisor}"
    if ratio > 1.05:
        orientation = "landscape"
    elif ratio < 0.95:
        orientation = "portrait"
    else:
        orientation = "square"
    return label, orientation


def _extract_rotation_ffprobe(video_stream: dict[str, Any]) -> int:
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            pass
    for side in video_stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return int(round(float(side["rotation"]))) % 360
            except (TypeError, ValueError):
                continue
    return 0


def _to_int(value: Any) -> int | None:
    try:
        return int(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:
    try:
        parsed = float(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None
    return parsed if parsed is not None and math.isfinite(parsed) else None


def _metadata_via_ffprobe(path: Path, ffprobe: str, timeout_seconds: int) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaToolError("FFprobe timed out while inspecting this file.") from exc

    if result.returncode != 0:
        detail = result.stderr.strip() or "Unable to inspect video."
        raise MediaToolError(f"FFprobe could not read this file: {detail}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaToolError("FFprobe returned invalid JSON metadata.") from exc

    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise MediaToolError("No video stream was found in the uploaded file.")

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    subtitle_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    fmt = data.get("format", {})

    duration = _to_float(fmt.get("duration")) or _to_float(video_stream.get("duration")) or 0.0
    width = _to_int(video_stream.get("width"))
    height = _to_int(video_stream.get("height"))
    rotation = _extract_rotation_ffprobe(video_stream)
    display_w, display_h = (height, width) if rotation in {90, 270} else (width, height)
    aspect_ratio, orientation = _compute_aspect_ratio(display_w, display_h)
    raw_rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
    if raw_rate in (None, "0/0"):
        raw_rate = video_stream.get("r_frame_rate")
    fps = _parse_frame_rate(raw_rate)

    primary_audio = None
    if audio_streams:
        a = audio_streams[0]
        primary_audio = {
            "codec": a.get("codec_name"),
            "channels": _to_int(a.get("channels")),
            "channel_layout": a.get("channel_layout"),
            "sample_rate": _to_int(a.get("sample_rate")),
            "bit_rate": _to_int(a.get("bit_rate")),
            "duration_seconds": _to_float(a.get("duration")),
            "language": (a.get("tags") or {}).get("language"),
        }

    return {
        "filename": path.name,
        "duration_seconds": round(float(duration), 3),
        "format_name": fmt.get("format_name"),
        "size_bytes": _to_int(fmt.get("size")) or path.stat().st_size,
        "bit_rate": _to_int(fmt.get("bit_rate")) or _to_int(video_stream.get("bit_rate")) or 0,
        "video_codec": video_stream.get("codec_name"),
        "width": width,
        "height": height,
        "display_width": display_w,
        "display_height": display_h,
        "rotation_degrees": rotation,
        "aspect_ratio": aspect_ratio,
        "orientation": orientation,
        "frame_rate": raw_rate,
        "fps": fps,
        "pixel_format": video_stream.get("pix_fmt"),
        "color_space": video_stream.get("color_space"),
        "audio_streams": len(audio_streams),
        "primary_audio": primary_audio,
        "subtitle_streams": len(subtitle_streams),
        "metadata_engine": "ffprobe",
    }


def _metadata_via_pyav(path: Path) -> dict[str, Any]:
    import av

    try:
        container = av.open(str(path))
    except Exception as exc:
        raise MediaToolError(f"PyAV could not read this file: {exc}") from exc

    with container:
        if not container.streams.video:
            raise MediaToolError("No video stream was found in the uploaded file.")
        vs = container.streams.video[0]
        audio_streams = list(container.streams.audio)
        subtitle_streams = list(container.streams.subtitles)

        duration_s = 0.0
        if container.duration is not None and container.duration > 0:
            duration_s = float(container.duration) / float(av.time_base)
        elif vs.duration is not None and vs.time_base is not None:
            duration_s = float(vs.duration * vs.time_base)

        width = int(vs.codec_context.width) if vs.codec_context.width else None
        height = int(vs.codec_context.height) if vs.codec_context.height else None
        rotation = 0
        try:
            rot_val = vs.metadata.get("rotate")
            if rot_val is not None:
                rotation = int(float(rot_val)) % 360
        except (TypeError, ValueError):
            rotation = 0
        display_w, display_h = (height, width) if rotation in {90, 270} else (width, height)
        aspect_ratio, orientation = _compute_aspect_ratio(display_w, display_h)

        rate = vs.average_rate or vs.guessed_rate
        raw_rate = f"{rate.numerator}/{rate.denominator}" if rate else None
        fps = round(float(rate), 3) if rate else 0.0

        size_bytes = path.stat().st_size
        bit_rate = int(container.bit_rate or 0)
        if bit_rate == 0 and duration_s > 0:
            bit_rate = int((size_bytes * 8) / duration_s)

        primary_audio = None
        if audio_streams:
            a = audio_streams[0]
            a_dur = (
                float(a.duration * a.time_base)
                if a.duration is not None and a.time_base is not None
                else None
            )
            primary_audio = {
                "codec": a.codec_context.name,
                "channels": a.codec_context.channels,
                "channel_layout": getattr(a.codec_context.layout, "name", None),
                "sample_rate": a.codec_context.sample_rate,
                "bit_rate": int(a.codec_context.bit_rate or 0) or None,
                "duration_seconds": round(a_dur, 3) if a_dur is not None else None,
                "language": a.metadata.get("language") if a.metadata else None,
            }

        pix_fmt = getattr(vs.codec_context.format, "name", None)
        color_space = None
        try:
            cs = getattr(vs.codec_context, "colorspace", None)
            color_space = str(cs) if cs is not None else None
        except Exception:
            color_space = None

        return {
            "filename": path.name,
            "duration_seconds": round(duration_s, 3),
            "format_name": getattr(container.format, "name", None),
            "size_bytes": size_bytes,
            "bit_rate": bit_rate,
            "video_codec": vs.codec_context.name,
            "width": width,
            "height": height,
            "display_width": display_w,
            "display_height": display_h,
            "rotation_degrees": rotation,
            "aspect_ratio": aspect_ratio,
            "orientation": orientation,
            "frame_rate": raw_rate,
            "fps": fps,
            "pixel_format": pix_fmt,
            "color_space": color_space,
            "audio_streams": len(audio_streams),
            "primary_audio": primary_audio,
            "subtitle_streams": len(subtitle_streams),
            "metadata_engine": "pyav",
        }


def get_video_metadata(
    video_path: str | Path,
    *,
    timeout_seconds: int = FFPROBE_TIMEOUT_SECONDS,
    allow_pyav_fallback: bool = True,
) -> dict[str, Any]:
    """Extract container, video, and audio metadata from a local media file.

    Uses FFprobe when available on PATH; falls back to PyAV if installed and allowed.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        return _metadata_via_ffprobe(path, ffprobe, timeout_seconds)

    if allow_pyav_fallback:
        try:
            import av  # noqa: F401
        except ImportError:
            pass
        else:
            return _metadata_via_pyav(path)

    raise MediaToolError(
        f"FFprobe not found and PyAV fallback is unavailable.\n{get_ffmpeg_install_hint()}"
    )
