"""Practical recreation blueprint generator from observable video analysis."""

from __future__ import annotations

from typing import Any

from backend.models import (
    AudioAnalysis,
    EditingAnalysis,
    OcrResult,
    RecreationBlueprint,
    SceneBlueprint,
    SceneRecord,
    TranscriptResult,
)


def _format_time_range(start_s: float, end_s: float) -> str:
    return f"{start_s:.2f}s–{end_s:.2f}s"


def _transition_instruction(transition_in: str, scene_index: int) -> str:
    if scene_index == 1:
        if transition_in == "fade_from_black":
            return "Fade in from black (~0.3–0.6s ease-in, estimate)."
        return "Start directly on the opening frame (no intro fade detected)."
    mapping = {
        "fade_from_black": "Fade up from black (~0.3–0.5s, estimate).",
        "fade_to_black": "Dip/fade to black (~0.3–0.5s, estimate).",
        "flash_cut": "Hard cut accompanied by a brief bright flash/exposure spike (estimate).",
        "dissolve_or_soft_cut": "Cross-dissolve or soft blend (~0.2–0.5s, estimate).",
        "hard_cut": "Straight hard cut synced on beat or phrase boundary.",
    }
    return mapping.get(transition_in, "Straight cut (transition type is an estimate).")


def _camera_instruction(camera_motion: str, zoom: str, subject_zone: str) -> str:
    motion_map = {
        "static_or_locked": "Use a locked-off tripod or stationary screen capture.",
        "pan_left_candidate": "Consider a gentle pan left across the frame (estimate).",
        "pan_right_candidate": "Consider a gentle pan right across the frame (estimate).",
        "tilt_up_candidate": "Consider a gentle upward tilt (estimate).",
        "tilt_down_candidate": "Consider a gentle downward tilt (estimate).",
        "push_in_candidate": "Add a slow push-in or digital scale zoom in (estimate, e.g., 100%→108%).",
        "pull_out_candidate": "Add a slow pull-out or digital zoom out (estimate, e.g., 108%→100%).",
        "high_motion_or_handheld": "Use dynamic handheld movement or brisk motion (estimate).",
        "variable_motion": "Vary movement energy within the shot (estimate).",
        "gentle_motion": "Allow subtle natural subject or camera movement.",
    }
    base = motion_map.get(camera_motion, "Match the framing observed in the representative frame.")
    if zoom == "zoom_in_candidate":
        base += " Subtle zoom-in cue detected."
    elif zoom == "zoom_out_candidate":
        base += " Subtle zoom-out cue detected."
    return f"{base} Position main visual weight near the {subject_zone} zone."


def generate_recreation_blueprint(
    metadata: dict[str, Any],
    scenes: list[SceneRecord],
    editing: EditingAnalysis,
    audio: AudioAnalysis,
    transcript: TranscriptResult,
    ocr: OcrResult,
) -> RecreationBlueprint:
    """Build a practical, honest recreation guide strictly from measured evidence and estimates."""
    width = metadata.get("display_width") or metadata.get("width")
    height = metadata.get("display_height") or metadata.get("height")
    fps = metadata.get("fps") or 0
    aspect = metadata.get("aspect_ratio") or "unknown"
    duration = float(metadata.get("duration_seconds") or 0.0)
    orientation = metadata.get("orientation") or "unknown"

    overview = (
        f"Match a {duration:.1f}s {orientation} video ({width}×{height}, {aspect}, ~{fps} fps) "
        f"structured around {editing.scene_count} detected shot(s) at "
        f"{editing.cuts_per_minute:.1f} cuts/min ({editing.pacing_label.replace('_', ' ')} pacing). "
        "All creative settings below are practical starting estimates rather than recovered source settings."
    )

    target_format = {
        "resolution": f"{width}x{height}" if width and height else "unknown",
        "aspect_ratio": aspect,
        "orientation": orientation,
        "fps": fps or "unknown",
        "duration_seconds": round(duration, 2),
        "audio_channels": (metadata.get("primary_audio") or {}).get("channels", 0),
        "audio_sample_rate": (metadata.get("primary_audio") or {}).get("sample_rate"),
    }

    timeline_summary: list[dict[str, Any]] = []
    scene_instructions: list[SceneBlueprint] = []

    all_warmth: list[float] = []
    all_brightness: list[float] = []
    all_contrast: list[float] = []
    all_sat: list[float] = []

    for scene in scenes:
        vis = scene.visual
        if vis:
            all_warmth.append(vis.warmth_score)
            all_brightness.append(vis.brightness_mean)
            all_contrast.append(vis.contrast_std)
            all_sat.append(vis.saturation_mean)

        palette_hex = (
            ", ".join(sw.hex for sw in vis.color_palette[:3])
            if vis and vis.color_palette
            else "unavailable"
        )
        lighting = vis.lighting_style if vis else "match reference frame"
        cam_note = _camera_instruction(
            vis.camera_motion_estimate if vis else "unknown",
            vis.zoom_indicator if vis else "none_detected",
            vis.subject_zone if vis else "center",
        )
        trans_note = _transition_instruction(scene.transition_in, scene.scene_index)

        if scene.ocr_text:
            joined_ocr = " | ".join(scene.ocr_text[:3])
            text_note = f"Add on-screen text similar to detected copy: \"{joined_ocr}\" (font family is an estimate)."
        else:
            text_note = "No OCR text recorded for this scene (enable OCR or verify manually)."

        if scene.transcript_excerpt:
            audio_note = f"Align speech/VO cue: \"{scene.transcript_excerpt[:110]}\""
        elif audio.available:
            audio_note = (
                f"Maintain audio energy consistent with source track "
                f"(overall mean {audio.rms_db_mean} dBFS)."
            )
        else:
            audio_note = "No audio stream detected; add optional music/SFX if desired."

        motion_fx = (
            f"Motion energy {vis.motion_magnitude:.2f}; {vis.camera_motion_estimate.replace('_', ' ')}."
            if vis
            else "Review original frame movement manually."
        )

        editing_steps = [
            f"Trim clip to ~{scene.duration_seconds:.2f}s ({_format_time_range(scene.start_seconds, scene.end_seconds)}).",
            trans_note,
            cam_note,
            f"Balance exposure and palette toward {palette_hex} ({lighting}).",
        ]
        if scene.ocr_text:
            editing_steps.append("Place crisp high-contrast title/caption overlay synced to this shot.")
        if scene.transcript_excerpt:
            editing_steps.append("Cut or keyframe visual emphasis on the spoken phrase start.")

        timeline_summary.append(
            {
                "scene_index": scene.scene_index,
                "time_range": f"{scene.start_seconds:.2f}s – {scene.end_seconds:.2f}s",
                "duration_seconds": scene.duration_seconds,
                "transition_in": scene.transition_in,
                "camera_motion_estimate": vis.camera_motion_estimate if vis else "unknown",
                "dominant_colors": [sw.hex for sw in vis.color_palette[:3]] if vis else [],
            }
        )
        scene_instructions.append(
            SceneBlueprint(
                scene_index=scene.scene_index,
                time_range=[scene.start_seconds, scene.end_seconds],
                suggested_duration_seconds=scene.duration_seconds,
                transition_in_suggestion=trans_note,
                camera_and_framing=cam_note,
                lighting_and_color=f"Lighting estimate: {lighting}. Palette anchors: {palette_hex}.",
                text_and_typography=text_note,
                motion_and_effects=motion_fx,
                audio_and_voiceover=audio_note,
                editing_instructions=editing_steps,
            )
        )

    # Color grading summary
    color_guidance: list[str] = []
    if all_brightness:
        avg_b = sum(all_brightness) / len(all_brightness)
        avg_c = sum(all_contrast) / len(all_contrast)
        avg_w = sum(all_warmth) / len(all_warmth)
        avg_s = sum(all_sat) / len(all_sat)
        if avg_b < 75:
            color_guidance.append("Expose slightly moody/low-key with protected shadows (estimate).")
        elif avg_b > 175:
            color_guidance.append("Keep highlights clean and bright for a high-key look (estimate).")
        else:
            color_guidance.append("Aim for balanced midtones matching standard Rec.709 exposure (estimate).")
        if avg_c > 60:
            color_guidance.append("Apply a firm S-curve for punchy contrast (estimate).")
        elif avg_c < 32:
            color_guidance.append("Keep contrast gentle/soft; avoid crushing blacks (estimate).")
        if avg_w > 0.12:
            color_guidance.append("Shift white balance slightly warm (amber highlights / skin warmth, estimate).")
        elif avg_w < -0.12:
            color_guidance.append("Shift temperature slightly cool (blue-cyan tint, estimate).")
        if avg_s < 30:
            color_guidance.append("Lower global saturation substantially for a muted/desaturated palette (estimate).")
        elif avg_s > 115:
            color_guidance.append("Boost vibrancy moderately while keeping skin tones natural (estimate).")
    else:
        color_guidance.append("Review extracted contact sheet frames to set white balance and contrast.")

    # Typography guidance
    typo_guidance: list[str] = []
    if ocr.available and ocr.items:
        bands = sorted({item.position_band for item in ocr.items if item.position_band != "unknown"})
        avg_h = sum(item.relative_height_pct for item in ocr.items) / len(ocr.items)
        typo_guidance.append(
            f"Observed text overlays sit primarily in: {', '.join(bands) or 'mixed'} frame band(s)."
        )
        typo_guidance.append(
            f"Approximate OCR box height averages {avg_h:.1f}% of frame height (sizing estimate)."
        )
        typo_guidance.append(
            "Exact original font family cannot be verified from pixels; choose a clean sans-serif "
            "(e.g., Inter, Roboto, or Montserrat) with strong edge contrast or subtle drop shadow."
        )
    else:
        typo_guidance.append(
            "OCR was not enabled or found no text. If the reference uses titles or burned-in captions, "
            "pair a legible sans-serif typeface with safe-zone margins (keep inside central 80%)."
        )

    # Animation & transition guidance
    trans_summary = ", ".join(
        f"{k.replace('_', ' ')} ({v})" for k, v in editing.transition_counts.items()
    ) or "hard cuts"
    anim_guidance = [
        f"Dominant transition profile (estimated): {trans_summary}.",
        "Keep shot lengths aligned to the average shot duration "
        f"(~{editing.average_shot_duration_seconds:.2f}s) to reproduce similar pacing.",
    ]
    if editing.motion_effects_summary:
        anim_guidance.append("Observed motion profile: " + "; ".join(editing.motion_effects_summary[:4]))
    anim_guidance.append(
        "Avoid guessing original transition plugin presets; use standard cuts, simple dissolves, "
        "or subtle 100%→106% scale keyframes as clean starting points."
    )

    # Audio & music guidance
    audio_guidance: list[str] = []
    if audio.available:
        audio_guidance.append(
            f"Target loudness/energy profile: mean {audio.rms_db_mean} dBFS, peak {audio.peak_db} dBFS "
            f"(leave headroom around -1 dBFS true peak for streaming exports)."
        )
        if audio.tempo_bpm_estimate:
            audio_guidance.append(
                f"Select royalty-free background music near ~{audio.tempo_bpm_estimate:.0f} BPM (estimate)."
            )
        if audio.onset_burst_timestamps:
            audio_guidance.append(
                f"Consider subtle whoosh/riser/impact SFX near the {len(audio.onset_burst_timestamps)} "
                "detected energy spike(s) where visually motivated."
            )
        if audio.silence_ratio > 0.25:
            audio_guidance.append(
                f"Preserve intentional pauses (~{audio.silence_ratio * 100:.0f}% low-energy audio)."
            )
    else:
        audio_guidance.append("Source had no analyzed audio track; add original voiceover or CC0/royalty-free bed if desired.")

    # Voiceover & subtitles guidance
    vo_guidance: list[str] = []
    if transcript.available and transcript.segments:
        wpm_note = f"~{transcript.speaking_rate_wpm:.0f} WPM" if transcript.speaking_rate_wpm else "natural pace"
        vo_guidance.append(
            f"Recorded {transcript.word_count} words across {len(transcript.segments)} segments "
            f"({wpm_note}, {transcript.pause_count} longer pause(s))."
        )
        vo_guidance.append("Export and refine the generated SRT captions before burning in or uploading subtitles.")
        vo_guidance.append(audio.voiceover_sync_note)
    else:
        vo_guidance.append(
            "Enable optional Whisper transcription to extract timed narration cues and speaking pace (WPM)."
        )

    free_tools = [
        {"tool": "DaVinci Resolve (Free)", "purpose": "Editing, color grading, Fusion titles, Fairlight audio mix"},
        {"tool": "Kdenlive / Shotcut (GPL)", "purpose": "Open-source non-linear editing across Linux/macOS/Windows"},
        {"tool": "FFmpeg (LGPL/GPL)", "purpose": "Transcoding, trimming, batch scaling, subtitle muxing"},
        {"tool": "Audacity (GPL)", "purpose": "Voiceover cleanup, noise reduction, compression"},
        {"tool": "Blender (GPL)", "purpose": "3D/2D motion graphics, VFX composites, animated titles"},
        {"tool": "Openverse / Freesound (CC0/CC-BY)", "purpose": "Check individual asset licenses for music & SFX"},
        {"tool": "Google Fonts (OFL)", "purpose": "Free open-licensed typography (Inter, Space Grotesk, Roboto)"},
    ]

    checklist = [
        f"Create project timeline matching {width}×{height} ({aspect}) at {fps or 30} fps.",
        "Lay down rough cuts using the scene timeline breakdown and duration targets.",
        "Verify transitions manually against the contact sheet frames.",
        "Add camera framing/gentle zoom keyframes where movement was estimated.",
        "Match lighting, exposure, and dominant color mood using scopes (not guesswork).",
        "Place titles/captions inside safe margins using clean, licensed fonts.",
        "Record or import original voiceover, licensed music, and subtle SFX.",
        "Check audio levels (avoid clipping; keep voice clear over music).",
        "Export final MP4 (H.264/AAC) and compare side-by-side against your reference.",
    ]

    return RecreationBlueprint(
        overview=overview,
        target_format=target_format,
        timeline_summary=timeline_summary,
        scene_instructions=scene_instructions,
        color_grading_direction=color_guidance,
        typography_and_graphics_guidance=typo_guidance,
        animation_and_transition_guidance=anim_guidance,
        audio_and_music_guidance=audio_guidance,
        voiceover_and_subtitle_guidance=vo_guidance,
        suggested_free_software_and_assets=free_tools,
        production_checklist=checklist,
    )
