"""Heuristic attention and retention-tactic estimation.

IMPORTANT: Never claim actual viewer retention, watch time, or audience behavior
from video pixels alone. Every output here is explicitly marked as a heuristic.
"""

from __future__ import annotations

import re
from typing import Any

from backend.models import (
    AttentionAnalysis,
    AttentionMarker,
    AudioAnalysis,
    EditingAnalysis,
    EvidenceItem,
)

_CURIOSITY_RE = re.compile(
    r"\b(why|how|secret|mistake|wait|never|nobody|truth|what happens|watch till|before you|stop doing|\?)\b",
    re.IGNORECASE,
)
_CTA_RE = re.compile(
    r"\b(subscribe|follow|like|comment|share|click|link in bio|check out|download|sign up|try it|buy|join)\b",
    re.IGNORECASE,
)


def analyze_attention_heuristics(
    scenes: list[dict[str, Any]],
    editing: EditingAnalysis,
    audio: AudioAnalysis,
    transcript_segments: list[dict[str, Any]],
    ocr_items: list[dict[str, Any]],
    duration_seconds: float,
) -> AttentionAnalysis:
    """Identify potential hooks, pattern interrupts, energy spikes, curiosity gaps, and CTAs."""
    markers: list[AttentionMarker] = []
    duration = max(0.0, duration_seconds)

    # 1. Opening hook check (first 0-3s / first scene)
    hook_signals: list[str] = []
    if scenes:
        first = scenes[0]
        if first["duration_seconds"] <= 3.0 and len(scenes) > 1:
            hook_signals.append(f"fast opening cut at {first['end_seconds']:.2f}s")
        vis = first.get("visual") or {}
        if float(vis.get("motion_magnitude", 0.0)) >= 1.8:
            hook_signals.append("noticeable early visual motion")
        if first.get("transition_in") == "flash_cut":
            hook_signals.append("high-luminance opening flash")
    early_ocr = [o for o in ocr_items if (o.get("timestamp_seconds") or 999.0) <= 3.5]
    if early_ocr:
        hook_signals.append(f"early on-screen text ({len(early_ocr)} region(s))")
    early_speech = [t for t in transcript_segments if float(t.get("start", 999.0)) <= 3.5]
    if early_speech:
        hook_signals.append("immediate speech in opening 3.5s")

    if hook_signals:
        opening_hook = (
            "Opening 0–3.5s combines " + ", ".join(hook_signals) + " (heuristic hook candidate)."
        )
        markers.append(
            AttentionMarker(
                category="hook",
                start_seconds=0.0,
                end_seconds=round(min(duration, 3.5), 2),
                label="Opening hook candidate",
                rationale=opening_hook,
                confidence=0.62,
            )
        )
    else:
        opening_hook = (
            "No strong rapid-cut, high-motion, text, or immediate-speech hook cues were detected "
            "in the opening 3.5 seconds."
        )

    # 2. Pattern interrupts & visual change spikes between adjacent scenes
    prev_brightness: float | None = None
    prev_motion: float | None = None
    for scene in scenes:
        vis = scene.get("visual") or {}
        b = float(vis.get("brightness_mean", 0.0))
        m = float(vis.get("motion_magnitude", 0.0))
        t_start = float(scene["start_seconds"])
        t_end = float(scene["end_seconds"])
        if prev_brightness is not None and abs(b - prev_brightness) >= 50.0:
            markers.append(
                AttentionMarker(
                    category="visual_change",
                    start_seconds=t_start,
                    end_seconds=round(min(t_end, t_start + 1.2), 2),
                    label=f"Brightness shift at scene {scene['scene_index']}",
                    rationale=f"Luminance shifted by {abs(b - prev_brightness):.1f} (0–255 scale) vs prior scene.",
                    confidence=0.72,
                )
            )
        if prev_motion is not None and (m - prev_motion) >= 2.0:
            markers.append(
                AttentionMarker(
                    category="pattern_interrupt",
                    start_seconds=t_start,
                    end_seconds=round(min(t_end, t_start + 1.5), 2),
                    label=f"Motion spike at scene {scene['scene_index']}",
                    rationale="Sharp increase in estimated motion energy relative to previous shot.",
                    confidence=0.58,
                )
            )
        if scene.get("transition_in") in {"flash_cut", "fade_from_black"} and scene["scene_index"] > 1:
            markers.append(
                AttentionMarker(
                    category="pattern_interrupt",
                    start_seconds=t_start,
                    end_seconds=round(min(t_end, t_start + 1.0), 2),
                    label=f"{scene['transition_in'].replace('_', ' ').title()}",
                    rationale="Abrupt luminance transition can act as a visual reset.",
                    confidence=0.6,
                )
            )
        prev_brightness = b
        prev_motion = m

    # 3. Audio energy peak candidates
    if audio.available and audio.energy_curve and audio.rms_db_mean is not None:
        threshold_db = audio.rms_db_mean + 6.5
        peaks_added = 0
        for pt in audio.energy_curve:
            if pt.rms_db >= threshold_db and pt.rms_db > -28.0:
                if peaks_added < 5:
                    markers.append(
                        AttentionMarker(
                            category="emotional_peak_candidate",
                            start_seconds=pt.time_seconds,
                            end_seconds=round(min(duration, pt.time_seconds + 1.5), 2),
                            label="High audio-energy moment",
                            rationale=(
                                f"Audio level ({pt.rms_db:.1f} dBFS) exceeds mean ({audio.rms_db_mean:.1f} dBFS) "
                                "by >6.5 dB; may mark emphasis, music swell, or dramatic beat."
                            ),
                            confidence=0.5,
                        )
                    )
                    peaks_added += 1

    # 4. Curiosity-gap and CTA cues from transcript or OCR text
    text_sources: list[tuple[float, float, str, str]] = []
    for seg in transcript_segments:
        text_sources.append(
            (float(seg.get("start", 0.0)), float(seg.get("end", 0.0)), str(seg.get("text", "")), "speech")
        )
    for item in ocr_items:
        ts = float(item.get("timestamp_seconds") or 0.0)
        text_sources.append((ts, ts + 1.5, str(item.get("text", "")), "on-screen text"))

    for start_s, end_s, text, source_label in text_sources:
        if _CURIOSITY_RE.search(text):
            markers.append(
                AttentionMarker(
                    category="curiosity_gap",
                    start_seconds=round(start_s, 2),
                    end_seconds=round(min(duration or end_s, max(end_s, start_s + 1.0)), 2),
                    label=f"Curiosity cue ({source_label})",
                    rationale=f"Text contains question/anticipation wording: \"{text[:80]}\"",
                    confidence=0.56,
                )
            )
        if _CTA_RE.search(text):
            markers.append(
                AttentionMarker(
                    category="call_to_action",
                    start_seconds=round(start_s, 2),
                    end_seconds=round(min(duration or end_s, max(end_s, start_s + 1.0)), 2),
                    label=f"Call-to-action cue ({source_label})",
                    rationale=f"Text contains action prompt wording: \"{text[:80]}\"",
                    confidence=0.68,
                )
            )

    # 5. Story progression structure estimate based on duration and scene distribution
    if duration >= 12.0 and len(scenes) >= 3:
        t1 = round(duration * 0.2, 1)
        t2 = round(duration * 0.78, 1)
        story_estimate = (
            f"Rough three-part arc heuristic: Opening/Setup (0–{t1}s), "
            f"Body/Development ({t1}–{t2}s), Closing/Resolution ({t2}–{duration:.1f}s)."
        )
        markers.append(
            AttentionMarker(
                category="story_progression",
                start_seconds=0.0,
                end_seconds=round(duration, 2),
                label="Three-part pacing arc (heuristic)",
                rationale=story_estimate,
                confidence=0.45,
            )
        )
    elif len(scenes) <= 2:
        story_estimate = "Too few detected scenes to infer multi-act story progression."
    else:
        story_estimate = (
            f"Short-form clip ({duration:.1f}s) with {len(scenes)} scenes; likely follows a "
            "compressed hook-to-payoff flow."
        )

    markers.sort(key=lambda m: m.start_seconds)

    observations = [
        EvidenceItem(
            kind="inferred",
            statement=opening_hook,
            confidence=0.55,
            evidence="Derived from opening cut timing, visual motion, early text, and speech cues.",
        ),
        EvidenceItem(
            kind="inferred",
            statement=story_estimate,
            confidence=0.45,
            evidence=f"Proportional timeline estimate based on {editing.scene_count} scenes over {duration:.1f}s.",
        ),
        EvidenceItem(
            kind="unknown",
            statement="Actual viewer retention curve, drop-off points, and CTR cannot be determined from the file.",
            confidence=1.0,
            evidence="Requires platform analytics (e.g., YouTube/TikTok/Instagram Studio data).",
        ),
    ]

    return AttentionAnalysis(
        opening_hook_summary=opening_hook,
        story_structure_estimate=story_estimate,
        markers=markers[:40],
        observations=observations,
    )
