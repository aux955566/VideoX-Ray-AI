"""Human-readable Markdown, JSON, and SRT report exporters."""

from __future__ import annotations

from typing import Any

from backend.models import VideoReport


def _srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(report: VideoReport) -> str:
    """Export transcript segments as SRT subtitles (empty string if unavailable)."""
    if not report.transcript.available or not report.transcript.segments:
        return ""
    lines: list[str] = []
    for idx, seg in enumerate(report.transcript.segments, start=1):
        lines.append(str(idx))
        lines.append(f"{_srt_timestamp(seg.start)} --> {_srt_timestamp(seg.end)}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _meta_get(metadata: Any, key: str, default: Any = None) -> Any:
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def render_markdown_report(report: VideoReport) -> str:
    """Render a complete, structured Markdown analysis and recreation blueprint report."""
    meta = report.metadata
    bp = report.recreation_blueprint
    ed = report.editing
    aud = report.audio
    tr = report.transcript
    ocr = report.ocr
    att = report.attention

    lines: list[str] = [
        f"# VideoX-Ray AI Report: {report.source_name}",
        "",
        f"- **Generated at**: {report.generated_at}",
        f"- **Schema version**: {report.schema_version}",
        f"- **Status**: {report.status}",
        "",
        "> **Evidence Discipline**: Observable measurements (`observed`), plausible interpretations (`inferred`), and unverifiable production details (`unknown`) are explicitly separated. Attention metrics are heuristic estimates, never actual viewer retention.",
        "",
        "## 1. Technical Metadata",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Duration | {_meta_get(meta, 'duration_seconds', 0)}s |",
        f"| Resolution | {_meta_get(meta, 'display_width') or _meta_get(meta, 'width')} × {_meta_get(meta, 'display_height') or _meta_get(meta, 'height')} |",
        f"| Aspect Ratio / Orientation | {_meta_get(meta, 'aspect_ratio', 'unknown')} ({_meta_get(meta, 'orientation', 'unknown')}) |",
        f"| Frame Rate | {_meta_get(meta, 'fps', 0)} fps (`{_meta_get(meta, 'frame_rate', 'unknown')}`) |",
        f"| Video Codec / Pixel Format | {_meta_get(meta, 'video_codec', 'unknown')} / {_meta_get(meta, 'pixel_format', 'unknown')} |",
        f"| Container / Bitrate | {_meta_get(meta, 'format_name', 'unknown')} / {_meta_get(meta, 'bit_rate', 0)} bps |",
        f"| File Size | {_meta_get(meta, 'size_bytes', 0):,} bytes |",
        f"| Rotation | {_meta_get(meta, 'rotation_degrees', 0)}° |",
        f"| Audio Streams | {_meta_get(meta, 'audio_streams', 0)} |",
        f"| Metadata Engine | {_meta_get(meta, 'metadata_engine', 'unknown')} |",
        "",
        "## 2. Pipeline Stage Status",
        "",
        "| Stage | Status | Duration (s) | Notes |",
        "| --- | --- | --- | --- |",
    ]

    for st in report.stages:
        lines.append(f"| `{st.stage}` | `{st.status}` | {st.duration_seconds:.2f} | {st.message} |")

    lines.extend(
        [
            "",
            "## 3. Editing & Pacing Analysis",
            "",
            f"- **Scenes detected**: {ed.scene_count}",
            f"- **Cuts detected**: {ed.cuts_detected} ({ed.cuts_per_minute:.1f} cuts/min)",
            f"- **Average shot duration**: {ed.average_shot_duration_seconds:.2f}s (median {ed.median_shot_duration_seconds:.2f}s, min {ed.shortest_shot_seconds:.2f}s, max {ed.longest_shot_seconds:.2f}s)",
            f"- **Pacing estimate**: `{ed.pacing_label}` — {ed.rhythm_note}",
            f"- **Transitions (estimated)**: {', '.join(f'{k} ({v})' for k, v in ed.transition_counts.items()) or 'none'}",
            "",
            "## 4. Scene-by-Scene Analysis",
            "",
        ]
    )

    for scene in report.scenes:
        lines.append(
            f"### Scene {scene.scene_index} ({scene.start_seconds:.2f}s – {scene.end_seconds:.2f}s | {scene.duration_seconds:.2f}s)"
        )
        lines.append(f"- **Transition in (estimated)**: `{scene.transition_in}`")
        if scene.visual:
            vis = scene.visual
            palette = ", ".join(f"`{s.hex}` ({int(s.proportion * 100)}%)" for s in vis.color_palette)
            lines.append(f"- **Description (measured)**: {vis.scene_description}")
            lines.append(
                f"- **Exposure / Color**: brightness {vis.brightness_mean:.1f}/255, contrast std {vis.contrast_std:.1f}, "
                f"saturation {vis.saturation_mean:.1f}/255, warmth {vis.warmth_score:+.2f}"
            )
            lines.append(f"- **Lighting & palette**: {vis.lighting_style} | {palette or 'n/a'}")
            lines.append(
                f"- **Composition & motion**: focal zone `{vis.subject_zone}` — {vis.composition_note} "
                f"Camera motion estimate: `{vis.camera_motion_estimate}` (mag {vis.motion_magnitude:.2f})."
            )
            if vis.vision_labels:
                labels = ", ".join(
                    f"{lbl['label']} ({lbl['score']:.2f})" for lbl in vis.vision_labels
                )
                lines.append(f"- **CLIP zero-shot labels (inferred)**: {labels}")
            if vis.vlm_description:
                lines.append(f"- **Local VLM caption (inferred)**: {vis.vlm_description}")
        if scene.ocr_text:
            lines.append(f"- **Detected OCR text**: {', '.join(scene.ocr_text)}")
        if scene.transcript_excerpt:
            lines.append(f"- **Speech excerpt**: \"{scene.transcript_excerpt}\"")
        if scene.representative_frame:
            lines.append(f"- **Representative frame**: `{scene.representative_frame}`")
        lines.append("")

    lines.extend(["## 5. Audio, Speech & On-Screen Text", ""])
    if aud.available:
        lines.extend(
            [
                f"- **Audio engine**: `{aud.engine}`",
                f"- **RMS mean / Peak / Dynamic range**: {aud.rms_db_mean} dBFS / {aud.peak_db} dBFS / {aud.dynamic_range_db} dB",
                f"- **Silence ratio**: {aud.silence_ratio * 100:.1f}% ({len(aud.silence_segments)} segment(s))",
                f"- **Energy spikes (SFX/hit candidates)**: {len(aud.onset_burst_timestamps)}",
                f"- **Estimated BPM**: {aud.tempo_bpm_estimate or 'unavailable (requires librosa)'}",
                f"- **Characteristics (inferred)**: {aud.music_sfx_note}",
                f"- **Voiceover sync**: {aud.voiceover_sync_note}",
            ]
        )
    else:
        lines.append(f"- **Audio analysis unavailable**: {aud.reason or 'No audio stream.'}")

    if tr.available and tr.segments:
        lines.append(
            f"- **Transcript**: {tr.word_count} words | language `{tr.language}` | model `{tr.model}` | "
            f"pace ~{tr.speaking_rate_wpm or 'n/a'} WPM"
        )
        lines.append("")
        for seg in tr.segments[:50]:
            lines.append(f"  - `[{seg.start:.2f}s–{seg.end:.2f}s]` {seg.text}")
    else:
        lines.append(f"- **Transcript**: unavailable ({tr.reason or 'disabled'})")

    if ocr.available:
        lines.append(
            f"- **OCR ({ocr.engine})**: {len(ocr.items)} detection(s) across {ocr.frames_scanned} frame(s)."
        )
        if ocr.unique_texts:
            lines.append(f"  - Unique text samples: {', '.join(ocr.unique_texts[:15])}")
    else:
        lines.append(f"- **OCR**: unavailable ({ocr.reason or 'disabled'})")

    lines.extend(
        [
            "",
            "## 6. Attention & Retention Tactics (Heuristic Estimates)",
            "",
            f"> {att.disclaimer}",
            "",
            f"- **Opening hook (heuristic)**: {att.opening_hook_summary}",
            f"- **Story structure (heuristic)**: {att.story_structure_estimate}",
            "",
        ]
    )
    if att.markers:
        lines.append("| Time | Category | Signal | Rationale |")
        lines.append("| --- | --- | --- | --- |")
        for m in att.markers:
            lines.append(
                f"| {m.start_seconds:.2f}s–{m.end_seconds:.2f}s | `{m.category}` | {m.label} | {m.rationale} |"
            )

    lines.extend(
        [
            "",
            "## 7. Recreation Blueprint",
            "",
            bp.overview,
            "",
            f"> {bp.estimation_notice}",
            "",
            "### Scene-by-Scene Editing Instructions",
            "",
        ]
    )
    for item in bp.scene_instructions:
        lines.append(
            f"#### Scene {item.scene_index} ({item.time_range[0]:.2f}s–{item.time_range[1]:.2f}s)"
        )
        lines.append(f"- **Transition**: {item.transition_in_suggestion}")
        lines.append(f"- **Camera & framing**: {item.camera_and_framing}")
        lines.append(f"- **Lighting & color**: {item.lighting_and_color}")
        lines.append(f"- **Text & typography**: {item.text_and_typography}")
        lines.append(f"- **Motion & effects**: {item.motion_and_effects}")
        lines.append(f"- **Audio & VO**: {item.audio_and_voiceover}")
        lines.append("")

    for heading, bullets in [
        ("Color Grading Direction (Estimates)", bp.color_grading_direction),
        ("Text & Typography Guidance", bp.typography_and_graphics_guidance),
        ("Animation & Transition Guidance", bp.animation_and_transition_guidance),
        ("Audio & Music Placement", bp.audio_and_music_guidance),
        ("Voiceover & Subtitle Guidance", bp.voiceover_and_subtitle_guidance),
    ]:
        lines.append(f"### {heading}")
        lines.extend(f"- {b}" for b in bullets)
        lines.append("")

    lines.append("### Suggested Free Software & Assets")
    lines.append("| Tool / Resource | Purpose |")
    lines.append("| --- | --- |")
    for row in bp.suggested_free_software_and_assets:
        lines.append(f"| {row['tool']} | {row['purpose']} |")

    lines.extend(["", "### Final Production Checklist"])
    for step in bp.production_checklist:
        lines.append(f"- [ ] {step}")

    lines.extend(["", "## 8. Known Limitations", ""])
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")

    return "\n".join(lines)
