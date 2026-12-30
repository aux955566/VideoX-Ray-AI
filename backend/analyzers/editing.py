"""Aggregate editing pacing, cut frequency, transitions, and motion-effect analysis."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any

from backend.models import EditingAnalysis, EvidenceItem


def analyze_editing(
    scenes: list[dict[str, Any]],
    duration_seconds: float,
) -> EditingAnalysis:
    """Summarize observable editing rhythm, shot durations, and motion patterns."""
    scene_count = len(scenes)
    if scene_count == 0:
        return EditingAnalysis(
            rhythm_note="No scenes were available to compute editing statistics.",
        )

    durations = [max(0.0, float(s.get("duration_seconds", 0.0))) for s in scenes]
    total_duration = duration_seconds if duration_seconds > 0 else sum(durations)
    cuts_detected = max(0, scene_count - 1)
    cuts_per_minute = (cuts_detected / total_duration * 60.0) if total_duration > 0 else 0.0

    avg_dur = statistics.fmean(durations)
    med_dur = statistics.median(durations)
    shortest = min(durations)
    longest = max(durations)
    std_dur = statistics.pstdev(durations) if len(durations) > 1 else 0.0

    if scene_count == 1:
        pacing = "single_continuous_take"
        rhythm = "No hard cuts were detected; the clip reads as a single continuous shot or subtle dissolve sequence."
    elif cuts_per_minute >= 30:
        pacing = "very_fast_cut"
        rhythm = "Very rapid cutting cadence typical of montage, hook-heavy short-form, or high-energy reels."
    elif cuts_per_minute >= 16:
        pacing = "fast_paced"
        rhythm = "Fast editing pace with frequent visual refreshes every few seconds."
    elif cuts_per_minute >= 7:
        pacing = "moderate_paced"
        rhythm = "Balanced editing rhythm suitable for tutorials, explainers, or narrative storytelling."
    else:
        pacing = "slow_deliberate"
        rhythm = "Longer average shot holds emphasizing calm pacing, atmosphere, or continuous demonstrations."

    if std_dur > avg_dur * 0.65 and scene_count >= 3:
        rhythm += " Shot lengths vary significantly, mixing quick beats with longer holds."
    elif scene_count >= 3:
        rhythm += " Shot durations are relatively uniform."

    transitions = Counter(str(s.get("transition_in") or "unknown") for s in scenes)

    motion_counts: Counter[str] = Counter()
    zoom_count = 0
    for s in scenes:
        visual = s.get("visual") or {}
        if isinstance(visual, dict):
            mot = visual.get("camera_motion_estimate")
            zoom = visual.get("zoom_indicator")
        else:
            mot = getattr(visual, "camera_motion_estimate", None)
            zoom = getattr(visual, "zoom_indicator", None)
        if mot and mot != "unknown":
            motion_counts[str(mot)] += 1
        if zoom and zoom != "none_detected":
            zoom_count += 1

    motion_summary = [f"{label}: {count} scene(s)" for label, count in motion_counts.most_common()]
    if zoom_count > 0:
        motion_summary.append(f"Possible zoom/reframe changes detected in {zoom_count} scene(s).")

    observations = [
        EvidenceItem(
            kind="observed",
            statement=(
                f"Detected {scene_count} scene(s) ({cuts_detected} cut(s), "
                f"{cuts_per_minute:.1f} cuts/min) with average shot duration {avg_dur:.2f}s."
            ),
            confidence=0.95,
            evidence="Derived directly from detected scene start/end timestamps.",
        ),
        EvidenceItem(
            kind="inferred",
            statement=f"Overall editing pace classified as '{pacing.replace('_', ' ')}'.",
            confidence=0.78 if scene_count > 1 else 0.7,
            evidence=f"Cut frequency {cuts_per_minute:.1f}/min and shot duration std {std_dur:.2f}s.",
        ),
        EvidenceItem(
            kind="unknown",
            statement=(
                "Speed ramps, exact easing curves, and keyframe plugin parameters cannot be "
                "recovered exactly from rendered pixels alone."
            ),
            confidence=1.0,
            evidence="Rendered video does not retain NLE timeline metadata.",
        ),
    ]

    if not math.isfinite(cuts_per_minute):
        cuts_per_minute = 0.0

    return EditingAnalysis(
        scene_count=scene_count,
        cuts_detected=cuts_detected,
        cuts_per_minute=round(cuts_per_minute, 2),
        average_shot_duration_seconds=round(avg_dur, 3),
        median_shot_duration_seconds=round(med_dur, 3),
        shortest_shot_seconds=round(shortest, 3),
        longest_shot_seconds=round(longest, 3),
        shot_duration_std_seconds=round(std_dur, 3),
        pacing_label=pacing,
        rhythm_note=rhythm,
        transition_counts=dict(transitions),
        motion_effects_summary=motion_summary,
        observations=observations,
    )
