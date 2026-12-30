"""Streamlit web UI for VideoX-Ray AI (local-first video analysis studio)."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from backend.config import (
    MAX_SCENES,
    MAX_UPLOAD_MB,
    OUTPUT_DIR,
    WHISPER_MODEL,
    AnalysisConfig,
)
from backend.demo import generate_synthetic_video
from backend.pipeline import analyze_video
from backend.reporting import render_markdown_report, render_srt
from backend.validation import check_environment, sanitize_filename

st.set_page_config(
    page_title="VideoX-Ray AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .vx-swatch {
        display: inline-block;
        width: 18px;
        height: 18px;
        border-radius: 4px;
        vertical-align: middle;
        margin-right: 6px;
        border: 1px solid rgba(255,255,255,0.2);
    }
    .vx-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _save_upload_streaming(uploaded_file, target_path: Path, chunk_size: int = 1024 * 1024) -> int:
    """Stream an uploaded Streamlit file to disk without loading the full video into RAM."""
    total = 0
    uploaded_file.seek(0)
    with target_path.open("wb") as out:
        while True:
            chunk = uploaded_file.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    return total


def _render_report(data: dict, md_text: str, srt_text: str) -> None:
    meta = data.get("metadata") or {}
    editing = data.get("editing") or {}
    audio = data.get("audio") or {}
    transcript = data.get("transcript") or {}
    ocr = data.get("ocr") or {}
    attention = data.get("attention") or {}
    bp = data.get("recreation_blueprint") or {}
    scenes = data.get("scenes") or []

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Duration", f"{float(meta.get('duration_seconds', 0)):.1f}s")
    c2.metric("Resolution", f"{meta.get('display_width') or meta.get('width')}×{meta.get('display_height') or meta.get('height')}")
    c3.metric("Aspect / FPS", f"{meta.get('aspect_ratio', '?')} • {meta.get('fps', 0)}")
    c4.metric("Scenes", len(scenes))
    c5.metric("Pacing", str(editing.get("pacing_label", "unknown")).replace("_", " ").title())

    tabs = st.tabs(
        [
            "Overview",
            "Scenes & Frames",
            "Editing & Visual",
            "Audio & Speech",
            "Attention Heuristics",
            "Recreation Blueprint",
            "Export & Raw JSON",
        ]
    )

    with tabs[0]:
        st.subheader("Technical Metadata")
        col_a, col_b = st.columns(2)
        with col_a:
            st.json(meta)
        with col_b:
            st.subheader("Pipeline Stage Status")
            st.dataframe(
                [
                    {
                        "Stage": s["stage"],
                        "Status": s["status"],
                        "Time (s)": s["duration_seconds"],
                        "Details": s["message"],
                    }
                    for s in data.get("stages", [])
                ],
                hide_index=True,
                width="stretch",
            )
        sheet = data.get("contact_sheet")
        if sheet and Path(sheet).is_file():
            st.subheader("Scene Contact Sheet")
            st.image(sheet, caption="Extracted midpoint frames with timestamps and transition estimates.")

        st.subheader("Limitations & Evidence Discipline")
        for lim in data.get("limitations", []):
            st.write(f"- {lim}")

    with tabs[1]:
        st.subheader(f"Scene-by-Scene Breakdown ({len(scenes)} scene(s))")
        for scene in scenes:
            vis = scene.get("visual") or {}
            title = (
                f"Scene {scene['scene_index']:02d}  |  "
                f"{scene['start_seconds']:.2f}s–{scene['end_seconds']:.2f}s  "
                f"({scene['duration_seconds']:.2f}s)  |  {scene.get('transition_in', 'cut')}"
            )
            with st.expander(title, expanded=scene["scene_index"] <= 3):
                left, right = st.columns([1, 2])
                frame_path = scene.get("representative_frame")
                with left:
                    if frame_path and Path(frame_path).is_file():
                        st.image(frame_path, caption=f"Midpoint frame — Scene {scene['scene_index']}")
                    else:
                        st.info("No frame extracted for this scene.")
                with right:
                    if vis:
                        st.write(f"**Description (measured):** {vis.get('scene_description', '')}")
                        st.write(
                            f"**Lighting:** {vis.get('lighting_style', 'unknown')}  |  "
                            f"**Brightness:** {vis.get('brightness_mean', 0):.1f}/255  |  "
                            f"**Contrast:** {vis.get('contrast_std', 0):.1f}  |  "
                            f"**Warmth:** {vis.get('warmth_score', 0):+.2f}"
                        )
                        st.write(
                            f"**Composition:** `{vis.get('subject_zone', 'unknown')}` — "
                            f"{vis.get('composition_note', '')}"
                        )
                        st.write(
                            f"**Camera motion (est.):** `{vis.get('camera_motion_estimate', 'unknown')}` "
                            f"(mag {vis.get('motion_magnitude', 0):.2f})  |  "
                            f"**Zoom cue:** `{vis.get('zoom_indicator', 'none_detected')}`"
                        )
                        swatches = vis.get("color_palette") or []
                        if swatches:
                            html = " ".join(
                                f'<span class="vx-swatch" style="background:{s["hex"]}" title="{s["hex"]}"></span>'
                                f'<code>{s["hex"]}</code> ({int(s["proportion"]*100)}%)'
                                for s in swatches[:5]
                            )
                            st.markdown(f"**Palette:** {html}", unsafe_allow_html=True)
                        if vis.get("vision_labels"):
                            st.write("**CLIP zero-shot tags (inferred):**", vis["vision_labels"])
                        if vis.get("vlm_description"):
                            st.write(f"**VLM caption (inferred):** {vis['vlm_description']}")
                    if scene.get("ocr_text"):
                        st.write("**Detected OCR text:**", ", ".join(scene["ocr_text"]))
                    if scene.get("transcript_excerpt"):
                        st.write(f"**Transcript excerpt:** \"{scene['transcript_excerpt']}\"")
                    st.markdown("**Evidence items:**")
                    for obs in scene.get("observations", []):
                        st.write(
                            f"- `[{obs['kind']}]` ({obs['confidence']:.2f}) {obs['statement']} "
                            f"— *{obs.get('evidence', '')}*"
                        )

    with tabs[2]:
        st.subheader("Editing Rhythm & Pacing")
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("Cuts detected", editing.get("cuts_detected", 0))
        ec2.metric("Cuts / min", f"{editing.get('cuts_per_minute', 0):.1f}")
        ec3.metric("Avg shot", f"{editing.get('average_shot_duration_seconds', 0):.2f}s")
        ec4.metric("Median shot", f"{editing.get('median_shot_duration_seconds', 0):.2f}s")
        st.write(editing.get("rhythm_note", ""))
        st.write("**Transition counts (estimated):**", editing.get("transition_counts", {}))
        if editing.get("motion_effects_summary"):
            st.write("**Motion & effects summary:**")
            for m in editing["motion_effects_summary"]:
                st.write(f"- {m}")
        if scenes:
            st.subheader("Shot Duration Timeline")
            st.bar_chart({f"S{s['scene_index']:02d}": s["duration_seconds"] for s in scenes})

    with tabs[3]:
        st.subheader("Audio Signal Characteristics")
        if audio.get("available"):
            ac1, ac2, ac3, ac4 = st.columns(4)
            ac1.metric("Mean RMS", f"{audio.get('rms_db_mean')} dBFS")
            ac2.metric("Peak", f"{audio.get('peak_db')} dBFS")
            ac3.metric("Silence ratio", f"{float(audio.get('silence_ratio', 0))*100:.1f}%")
            ac4.metric("BPM (est.)", str(audio.get("tempo_bpm_estimate") or "n/a"))
            st.write(f"**Engine:** `{audio.get('engine')}`")
            st.write(f"**Music/SFX note (inferred):** {audio.get('music_sfx_note', '')}")
            st.write(f"**Voiceover sync:** {audio.get('voiceover_sync_note', '')}")
            curve = audio.get("energy_curve") or []
            if curve:
                st.subheader("Audio Energy Curve (dBFS)")
                st.line_chart({f"{p['time_seconds']:.1f}s": p["rms_db"] for p in curve})
            if audio.get("reason"):
                st.info(audio["reason"])
        else:
            st.info(audio.get("reason") or "No audio analysis available.")

        st.subheader("Speech Transcription (Optional Whisper)")
        if transcript.get("available"):
            st.write(
                f"Language: `{transcript.get('language')}` | Words: {transcript.get('word_count')} | "
                f"Speaking rate: {transcript.get('speaking_rate_wpm')} WPM"
            )
            st.dataframe(transcript.get("segments", []), hide_index=True, width="stretch")
        else:
            st.info(transcript.get("reason") or "Transcription disabled.")

        st.subheader("On-Screen Text OCR (Optional EasyOCR / PaddleOCR)")
        if ocr.get("available"):
            st.write(f"Engine: `{ocr.get('engine')}` | Scanned frames: {ocr.get('frames_scanned')}")
            st.caption(ocr.get("typography_note", ""))
            st.dataframe(ocr.get("items", []), hide_index=True, width="stretch")
        else:
            st.info(ocr.get("reason") or "OCR disabled.")

    with tabs[4]:
        st.warning(attention.get("disclaimer", "Heuristic estimates only."))
        st.write(f"**Opening hook (heuristic):** {attention.get('opening_hook_summary', '')}")
        st.write(f"**Story structure (heuristic):** {attention.get('story_structure_estimate', '')}")
        markers = attention.get("markers") or []
        if markers:
            st.dataframe(
                [
                    {
                        "Start (s)": m["start_seconds"],
                        "End (s)": m["end_seconds"],
                        "Category": m["category"],
                        "Signal": m["label"],
                        "Confidence": m["confidence"],
                        "Rationale": m["rationale"],
                    }
                    for m in markers
                ],
                hide_index=True,
                width="stretch",
            )

    with tabs[5]:
        st.subheader("Recreation Blueprint")
        st.info(bp.get("estimation_notice", "Creative settings are practical estimates."))
        st.write(bp.get("overview", ""))
        st.markdown("#### Target Format")
        st.json(bp.get("target_format", {}))
        st.markdown("#### Scene-by-Scene Editing Instructions")
        for row in bp.get("scene_instructions", []):
            with st.expander(
                f"Scene {row['scene_index']} ({row['time_range'][0]:.2f}s–{row['time_range'][1]:.2f}s)"
            ):
                st.write(f"- **Transition:** {row['transition_in_suggestion']}")
                st.write(f"- **Camera & framing:** {row['camera_and_framing']}")
                st.write(f"- **Lighting & color:** {row['lighting_and_color']}")
                st.write(f"- **Text & typography:** {row['text_and_typography']}")
                st.write(f"- **Motion & effects:** {row['motion_and_effects']}")
                st.write(f"- **Audio & voiceover:** {row['audio_and_voiceover']}")
        for label, key in [
            ("Color Grading Direction (Estimates)", "color_grading_direction"),
            ("Text & Typography Guidance", "typography_and_graphics_guidance"),
            ("Animation & Transition Guidance", "animation_and_transition_guidance"),
            ("Audio & Music Placement", "audio_and_music_guidance"),
            ("Voiceover & Subtitle Guidance", "voiceover_and_subtitle_guidance"),
        ]:
            st.markdown(f"#### {label}")
            for line in bp.get(key, []):
                st.write(f"- {line}")
        st.markdown("#### Suggested Free Software & Assets")
        st.dataframe(bp.get("suggested_free_software_and_assets", []), hide_index=True, width="stretch")
        st.markdown("#### Final Production Checklist")
        for step in bp.get("production_checklist", []):
            st.checkbox(step, value=False, key=f"chk_{hash(step)}")

    with tabs[6]:
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "Download JSON Report",
            data=json.dumps(data, indent=2),
            file_name="videoxray_report.json",
            mime="application/json",
            width="stretch",
        )
        dl2.download_button(
            "Download Markdown Report",
            data=md_text,
            file_name="videoxray_report.md",
            mime="text/markdown",
            width="stretch",
        )
        if srt_text:
            dl3.download_button(
                "Download SRT Subtitles",
                data=srt_text,
                file_name="videoxray_subtitles.srt",
                mime="text/plain",
                width="stretch",
            )
        else:
            dl3.caption("SRT export activates when Whisper transcription finds speech.")
        st.markdown("#### Rendered Markdown Preview")
        st.markdown(md_text)


def main() -> None:
    st.title("🎬 VideoX-Ray AI")
    st.caption(
        "Open-source, local-first video analysis and recreation blueprint studio — no paid APIs required."
    )
    st.warning(
        "Evidence discipline: Observable measurements, inferred interpretations, and unknown source "
        "settings are clearly separated. Attention signals are heuristic estimates, not actual viewer retention."
    )

    env = check_environment()
    with st.sidebar:
        st.header("Analysis Options")
        enable_audio_analysis = st.checkbox("Analyze audio energy & silence", value=True)
        enable_transcription = st.checkbox(
            "Transcribe speech (optional Whisper)",
            value=False,
            help="Lazy-loads openai-whisper if installed.",
        )
        enable_ocr = st.checkbox(
            "Detect on-screen text (optional EasyOCR/PaddleOCR)",
            value=False,
            help="Lazy-loads EasyOCR or PaddleOCR if installed.",
        )
        enable_vision = st.checkbox(
            "Run local CLIP/VLM models (optional)",
            value=False,
            help="Requires transformers + torch.",
        )
        whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small"], index=["tiny", "base", "small"].index(WHISPER_MODEL) if WHISPER_MODEL in {"tiny", "base", "small"} else 1)
        max_scenes = st.slider("Max scenes", min_value=5, max_value=MAX_SCENES, value=min(60, MAX_SCENES))

        st.divider()
        st.subheader("Environment Readiness")
        st.write(f"FFprobe: {'✅' if env['ffprobe']['installed'] else '⚠️ Fallback (PyAV)' if env['optional_packages'].get('av') else '❌ Missing'}")
        st.write(f"FFmpeg: {'✅' if env['ffmpeg']['installed'] else '⚠️ Fallback (PyAV)' if env['optional_packages'].get('av') else '❌ Missing'}")
        st.write(f"Compute device: `{env['compute_device']}`")
        if env.get("ffmpeg_install_hint") and not env["optional_packages"].get("av"):
            st.error(env["ffmpeg_install_hint"])

    uploaded = st.file_uploader(
        "Upload a video file",
        type=["mp4", "mov", "mkv", "webm", "m4v", "avi"],
        help=f"Maximum configured upload size: {MAX_UPLOAD_MB} MB",
    )

    col_run, col_demo = st.columns([2, 1])
    run_upload = col_run.button("Analyze Uploaded Video", type="primary", disabled=uploaded is None)
    run_demo = col_demo.button("Try Synthetic Demo Clip")

    if run_upload and uploaded is not None:
        if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File exceeds the configured {MAX_UPLOAD_MB} MB limit.")
            st.stop()
        safe_name = sanitize_filename(uploaded.name)
        run_id = uuid.uuid4().hex[:10]
        run_out = OUTPUT_DIR / f"{Path(safe_name).stem}_{run_id}"
        progress_bar = st.progress(0.0, text="Starting analysis...")
        status_box = st.status("Running VideoX-Ray AI pipeline...", expanded=True)
        try:
            with tempfile.TemporaryDirectory(prefix="videoxray_") as tmp:
                tmp_path = Path(tmp) / safe_name
                _save_upload_streaming(uploaded, tmp_path)
                cfg = AnalysisConfig(
                    enable_audio_analysis=enable_audio_analysis,
                    enable_transcription=enable_transcription,
                    enable_ocr=enable_ocr,
                    enable_vision_models=enable_vision,
                    whisper_model=whisper_model,
                    max_scenes=max_scenes,
                )

                def _cb(_stage: str, pct: float, msg: str) -> None:
                    progress_bar.progress(pct, text=msg)
                    status_box.write(msg)

                report = analyze_video(
                    tmp_path,
                    run_out,
                    config=cfg,
                    progress_callback=_cb,
                    display_name=safe_name,
                )
            status_box.update(label="Analysis complete", state="complete", expanded=False)
            data = report.model_dump()
            md_text = render_markdown_report(report)
            srt_text = render_srt(report)
            (run_out / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
            (run_out / "report.md").write_text(md_text, encoding="utf-8")
            st.session_state["last_report"] = (data, md_text, srt_text)
        except Exception as exc:
            status_box.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"Analysis failed: {exc}")
            shutil.rmtree(run_out, ignore_errors=True)
            st.info("Verify that FFmpeg/FFprobe (or PyAV) is installed and the video file is valid.")

    elif run_demo:
        run_id = uuid.uuid4().hex[:10]
        run_out = OUTPUT_DIR / f"demo_clip_{run_id}"
        demo_path = run_out / "synthetic_demo.mp4"
        progress_bar = st.progress(0.0, text="Generating synthetic demo clip...")
        status_box = st.status("Running synthetic demo analysis...", expanded=True)
        try:
            generate_synthetic_video(demo_path, num_scenes=3, scene_seconds=2.0, include_audio=True)
            cfg = AnalysisConfig(
                enable_audio_analysis=enable_audio_analysis,
                enable_transcription=enable_transcription,
                enable_ocr=enable_ocr,
                enable_vision_models=enable_vision,
                whisper_model=whisper_model,
                max_scenes=max_scenes,
            )
            report = analyze_video(
                demo_path,
                run_out,
                config=cfg,
                progress_callback=lambda _s, p, m: (progress_bar.progress(p, text=m), status_box.write(m)),
                display_name="synthetic_demo.mp4",
            )
            status_box.update(label="Demo analysis complete", state="complete", expanded=False)
            data = report.model_dump()
            md_text = render_markdown_report(report)
            srt_text = render_srt(report)
            (run_out / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
            (run_out / "report.md").write_text(md_text, encoding="utf-8")
            st.session_state["last_report"] = (data, md_text, srt_text)
        except Exception as exc:
            status_box.update(label="Demo failed", state="error", expanded=True)
            st.error(f"Synthetic demo failed: {exc}")

    if "last_report" in st.session_state:
        data, md_text, srt_text = st.session_state["last_report"]
        _render_report(data, md_text, srt_text)


if __name__ == "__main__":
    main()
