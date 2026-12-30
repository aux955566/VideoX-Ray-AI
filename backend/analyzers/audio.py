"""Audio energy, silence, beat/SFX candidate, and voiceover-sync analysis.

Uses FFmpeg (or PyAV fallback) to extract a temporary 16 kHz mono WAV stream.
If `librosa` is installed it enriches tempo/beat/spectral metrics; otherwise a
lightweight pure-Python/NumPy signal analyzer computes RMS energy, silence windows,
dynamic range, ZCR, and onset-burst SFX candidates without external APIs.
"""

from __future__ import annotations

import logging
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from backend.config import FFMPEG_TIMEOUT_SECONDS
from backend.models import AudioAnalysis, EnergyPoint, EvidenceItem, SilenceSegment

logger = logging.getLogger("videoxray.audio")


def extract_mono_wav(
    video_path: str | Path,
    wav_path: str | Path,
    *,
    sample_rate: int = 16_000,
    timeout_seconds: int = FFMPEG_TIMEOUT_SECONDS,
) -> bool:
    """Extract mono 16-bit PCM WAV from a video using FFmpeg or PyAV fallback.

    Returns True if an audio stream was extracted, False if no audio stream exists.
    """
    src = Path(video_path)
    dst = Path(wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout_seconds, check=False
            )
            if proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 44:
                return True
            if "does not contain any stream" in proc.stderr.lower() or "no audio" in proc.stderr.lower():
                return False
            logger.debug("FFmpeg audio extract returned %d: %s", proc.returncode, proc.stderr[:240])
        except subprocess.TimeoutExpired:
            logger.warning("FFmpeg audio extraction timed out for %s.", src.name)
            return False

    try:
        import av
    except ImportError:
        return False

    try:
        with av.open(str(src)) as container:
            if not container.streams.audio:
                return False
            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(
                format="s16",
                layout="mono",
                rate=sample_rate,
            )
            with wave.open(str(dst), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                frames_written = 0
                for frame in container.decode(stream):
                    out_frames = resampler.resample(frame)
                    if out_frames is None:
                        continue
                    if not isinstance(out_frames, list):
                        out_frames = [out_frames]
                    for out in out_frames:
                        pcm = bytes(out.planes[0])[: out.samples * 2]
                        wf.writeframesraw(pcm)
                        frames_written += len(pcm) // 2
                # Flush resampler
                for out in resampler.resample(None) or []:
                    pcm = bytes(out.planes[0])[: out.samples * 2]
                    wf.writeframesraw(pcm)
                    frames_written += len(pcm) // 2
            return frames_written > 0
    except Exception as exc:
        logger.warning("PyAV audio extraction failed: %s", exc)
        return False


def _amp_to_db(amp: float, floor_db: float = -80.0) -> float:
    if amp <= 1e-6:
        return floor_db
    return max(floor_db, 20.0 * math.log10(amp))


def _analyze_wav_stdlib(
    wav_path: Path,
    window_seconds: float = 0.25,
    silence_threshold_db: float = -42.0,
) -> dict[str, Any]:
    """Stream-read a mono 16-bit PCM WAV file in small chunks (low RAM)."""
    rms_dbs: list[float] = []
    time_points: list[float] = []
    zcrs: list[float] = []
    overall_peak = 0.0
    sum_sq = 0.0
    total_samples = 0

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        duration = total_frames / float(sr) if sr > 0 else 0.0
        chunk_frames = max(256, int(sr * window_seconds))
        if sampwidth != 2:
            return {"duration_seconds": duration, "sample_rate": sr, "channels": channels}

        frame_cursor = 0
        while True:
            raw = wf.readframes(chunk_frames)
            if not raw:
                break
            count = len(raw) // 2
            if count == 0:
                break
            samples = struct.unpack(f"<{count}h", raw[: count * 2])
            inv = 1.0 / 32768.0
            c_sum_sq = 0.0
            c_peak = 0.0
            crossings = 0
            prev_sign = samples[0] >= 0
            for s in samples:
                v = s * inv
                c_sum_sq += v * v
                av = -v if v < 0 else v
                if av > c_peak:
                    c_peak = av
                sign = s >= 0
                if sign != prev_sign:
                    crossings += 1
                    prev_sign = sign
            rms = math.sqrt(c_sum_sq / count)
            rms_dbs.append(_amp_to_db(rms))
            time_points.append(frame_cursor / float(sr))
            zcrs.append(crossings / float(count))
            sum_sq += c_sum_sq
            total_samples += count
            if c_peak > overall_peak:
                overall_peak = c_peak
            frame_cursor += count

    if not rms_dbs:
        return {"duration_seconds": duration, "sample_rate": sr, "channels": channels}

    overall_rms = math.sqrt(sum_sq / max(total_samples, 1))
    rms_db_mean = _amp_to_db(overall_rms)
    peak_db = _amp_to_db(overall_peak)
    quiet_ref = min(rms_dbs)
    dynamic_range = max(0.0, peak_db - max(quiet_ref, -70.0))
    zcr_mean = sum(zcrs) / len(zcrs)

    # Silence segments
    silence_segments: list[SilenceSegment] = []
    in_silence = False
    sil_start = 0.0
    for t, db in zip(time_points, rms_dbs, strict=False):
        if db <= silence_threshold_db:
            if not in_silence:
                in_silence = True
                sil_start = t
        elif in_silence:
            in_silence = False
            seg_dur = t - sil_start
            if seg_dur >= 0.45:
                silence_segments.append(
                    SilenceSegment(
                        start_seconds=round(sil_start, 3),
                        end_seconds=round(t, 3),
                        duration_seconds=round(seg_dur, 3),
                    )
                )
    if in_silence and duration - sil_start >= 0.45:
        silence_segments.append(
            SilenceSegment(
                start_seconds=round(sil_start, 3),
                end_seconds=round(duration, 3),
                duration_seconds=round(duration - sil_start, 3),
            )
        )

    silent_time = sum(1 for db in rms_dbs if db <= silence_threshold_db) * window_seconds
    silence_ratio = min(1.0, silent_time / max(duration, 0.001))

    # Onset / SFX burst candidates (sudden >= 9 dB jump above trailing level)
    onset_bursts: list[float] = []
    for idx in range(1, len(rms_dbs)):
        jump = rms_dbs[idx] - rms_dbs[idx - 1]
        if jump >= 9.0 and rms_dbs[idx] > silence_threshold_db + 8.0:
            t = round(time_points[idx], 3)
            if not onset_bursts or t - onset_bursts[-1] >= 0.6:
                onset_bursts.append(t)

    # Downsample energy curve to <= 120 points for compact JSON and UI charts
    step = max(1, math.ceil(len(rms_dbs) / 120))
    energy_curve = [
        EnergyPoint(time_seconds=round(time_points[i], 2), rms_db=round(rms_dbs[i], 2))
        for i in range(0, len(rms_dbs), step)
    ]

    return {
        "duration_seconds": round(duration, 3),
        "sample_rate": sr,
        "channels": channels,
        "rms_db_mean": round(rms_db_mean, 2),
        "peak_db": round(peak_db, 2),
        "dynamic_range_db": round(dynamic_range, 2),
        "zero_crossing_rate_mean": round(zcr_mean, 4),
        "silence_ratio": round(silence_ratio, 3),
        "silence_segments": silence_segments,
        "energy_curve": energy_curve,
        "onset_burst_timestamps": onset_bursts[:80],
    }


def _enrich_with_librosa(wav_path: Path) -> dict[str, Any]:
    """Optionally enrich audio features with librosa (BPM, beats, spectral centroid)."""
    try:
        import librosa
        import numpy as np
    except ImportError:
        return {}

    try:
        y, sr = librosa.load(str(wav_path), sr=16_000, mono=True, duration=300.0)
        if y.size == 0:
            return {}
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        tempo_val = float(np.atleast_1d(tempo)[0])
        beat_times = librosa.frames_to_time(beats, sr=sr).tolist()
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time").tolist()
        return {
            "tempo_bpm_estimate": round(tempo_val, 1) if tempo_val > 0 else None,
            "beat_timestamps": [round(float(t), 3) for t in beat_times[:120]],
            "spectral_centroid_hz": round(centroid, 1),
            "onset_burst_timestamps": [round(float(t), 3) for t in onsets[:80]],
            "librosa_used": True,
        }
    except Exception as exc:
        logger.warning("Librosa analysis failed (%s); keeping baseline audio metrics.", exc)
        return {}


def _build_music_sfx_note(
    rms_db_mean: float | None,
    silence_ratio: float,
    zcr_mean: float | None,
    onset_count: int,
    duration: float,
    tempo_bpm: float | None,
) -> str:
    if rms_db_mean is None:
        return "Audio signal metrics were unavailable."
    parts: list[str] = []
    if silence_ratio > 0.65:
        parts.append("Mostly quiet or sparse audio track with frequent pauses.")
    elif silence_ratio < 0.12:
        parts.append("Dense, continuous audio bed (consistent music, ambience, or narration).")
    else:
        parts.append("Mixed audio density alternating between active segments and brief pauses.")
    if duration > 0 and onset_count / duration > 0.7:
        parts.append(
            f"Detected {onset_count} sharp energy spikes (possible percussive beats, hits, or SFX)."
        )
    elif onset_count > 0:
        parts.append(f"Detected {onset_count} notable audio energy spike(s).")
    if zcr_mean is not None and zcr_mean > 0.16:
        parts.append("Higher zero-crossing rate suggests crisp highs, speech sibilance, or percussive noise.")
    if tempo_bpm:
        parts.append(f"Estimated rhythmic tempo: ~{tempo_bpm:.0f} BPM (heuristic).")
    return " ".join(parts)


def analyze_audio(
    video_path: str | Path,
    metadata: dict[str, Any],
    transcript_segments: list[dict[str, Any]] | None = None,
    scenes: list[dict[str, Any]] | None = None,
    *,
    timeout_seconds: int = FFMPEG_TIMEOUT_SECONDS,
) -> AudioAnalysis:
    """Extract and analyze audio characteristics without loading video frames into RAM."""
    has_audio = int(metadata.get("audio_streams") or 0) > 0
    if not has_audio:
        return AudioAnalysis(
            available=False,
            has_audio_stream=False,
            engine="none",
            reason="The video file contains no audio stream.",
            observations=[
                EvidenceItem(
                    kind="observed",
                    statement="No audio stream was detected in the source container.",
                    confidence=1.0,
                    evidence="Inspected stream headers via metadata analyzer.",
                )
            ],
        )

    with tempfile.TemporaryDirectory(prefix="videoxray_audio_") as tmp:
        wav_path = Path(tmp) / "audio_mono.wav"
        extracted = extract_mono_wav(
            video_path, wav_path, sample_rate=16_000, timeout_seconds=timeout_seconds
        )
        if not extracted or not wav_path.is_file():
            return AudioAnalysis(
                available=False,
                has_audio_stream=True,
                engine="none",
                reason=(
                    "Audio stream exists, but extraction failed. Ensure FFmpeg or PyAV is installed."
                ),
            )

        base = _analyze_wav_stdlib(wav_path)
        enriched = _enrich_with_librosa(wav_path)
        extractor_name = "ffmpeg" if shutil.which("ffmpeg") else "pyav"
        engine = (
            f"{extractor_name}+librosa"
            if enriched.get("librosa_used")
            else f"{extractor_name}+stdlib_rms"
        )

        onset_bursts = enriched.get("onset_burst_timestamps") or base.get("onset_burst_timestamps", [])
        tempo_bpm = enriched.get("tempo_bpm_estimate")
        duration = float(base.get("duration_seconds") or metadata.get("duration_seconds") or 0.0)
        rms_db_mean = base.get("rms_db_mean")
        silence_ratio = float(base.get("silence_ratio", 0.0))
        zcr_mean = base.get("zero_crossing_rate_mean")

        music_note = _build_music_sfx_note(
            rms_db_mean, silence_ratio, zcr_mean, len(onset_bursts), duration, tempo_bpm
        )

        # Voiceover/cut synchronization check when transcript is present
        vo_note = "Enable Whisper transcription to evaluate speech/voiceover alignment with scene cuts."
        if transcript_segments:
            cut_times = [float(s["start_seconds"]) for s in (scenes or [])[1:]]
            aligned = 0
            for seg in transcript_segments:
                s_start = float(seg.get("start", 0.0))
                if any(abs(s_start - ct) <= 0.45 for ct in cut_times):
                    aligned += 1
            vo_note = (
                f"{len(transcript_segments)} transcript segment(s) analyzed; "
                f"{aligned} segment start(s) fall within 0.45s of a detected scene cut."
            )

        observations = [
            EvidenceItem(
                kind="observed",
                statement=(
                    f"Audio RMS mean is {rms_db_mean} dBFS, peak {base.get('peak_db')} dBFS, "
                    f"silence ratio {silence_ratio * 100:.1f}%."
                ),
                confidence=0.95,
                evidence=f"Measured directly on 16 kHz mono PCM waveform ({engine}).",
            ),
            EvidenceItem(
                kind="inferred",
                statement=music_note,
                confidence=0.62 if not enriched.get("librosa_used") else 0.72,
                evidence="Signal-envelope heuristic; cannot separate exact stems or song names.",
            ),
        ]

        return AudioAnalysis(
            available=True,
            has_audio_stream=True,
            engine=engine,
            duration_seconds=duration,
            sample_rate=base.get("sample_rate"),
            channels=(metadata.get("primary_audio") or {}).get("channels") or base.get("channels"),
            rms_db_mean=rms_db_mean,
            peak_db=base.get("peak_db"),
            dynamic_range_db=base.get("dynamic_range_db"),
            zero_crossing_rate_mean=zcr_mean,
            silence_ratio=silence_ratio,
            silence_segments=base.get("silence_segments", []),
            energy_curve=base.get("energy_curve", []),
            tempo_bpm_estimate=tempo_bpm,
            beat_timestamps=enriched.get("beat_timestamps", []),
            onset_burst_timestamps=onset_bursts,
            spectral_centroid_hz=enriched.get("spectral_centroid_hz"),
            music_sfx_note=music_note,
            voiceover_sync_note=vo_note,
            reason="" if enriched.get("librosa_used") else (
                "Baseline signal metrics computed; install 'pip install -e \".[audio-features]\"' "
                "for librosa BPM, beat-tracking, and spectral centroid features."
            ),
            observations=observations,
        )
