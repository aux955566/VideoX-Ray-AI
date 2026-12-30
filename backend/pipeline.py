"""Modular end-to-end analysis pipeline for VideoX-Ray AI."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from backend.analyzers.attention import analyze_attention_heuristics
from backend.analyzers.audio import analyze_audio
from backend.analyzers.editing import analyze_editing
from backend.analyzers.frames import build_contact_sheet, extract_representative_frames
from backend.analyzers.metadata import get_video_metadata
from backend.analyzers.scenes import detect_scenes
from backend.analyzers.visual import analyze_scene_visuals
from backend.blueprint import generate_recreation_blueprint
from backend.config import AnalysisConfig, configure_logging
from backend.models import (
    AudioAnalysis,
    EvidenceItem,
    OcrResult,
    SceneRecord,
    SceneVisualProfile,
    StageStatus,
    TranscriptResult,
    VideoMetadata,
    VideoReport,
    VisionModelResult,
)
from backend.validation import ValidationError, validate_video_file

ProgressCallback = Callable[[str, float, str], None]


def _emit(cb: ProgressCallback | None, stage: str, progress: float, message: str) -> None:
    if cb is not None:
        try:
            cb(stage, max(0.0, min(1.0, progress)), message)
        except Exception:
            pass


def analyze_video(
    video_path: str | Path,
    output_dir: str | Path,
    enable_audio: bool | None = None,
    enable_ocr: bool | None = None,
    *,
    config: AnalysisConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    display_name: str | None = None,
) -> VideoReport:
    """Run the full modular video analysis pipeline and return a typed VideoReport."""
    logger = configure_logging()
    cfg = config or AnalysisConfig()
    run_transcription = cfg.enable_transcription if enable_audio is None else bool(enable_audio)
    run_ocr = cfg.enable_ocr if enable_ocr is None else bool(enable_ocr)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages: list[StageStatus] = []

    # Stage 1: Validate input file
    t0 = time.monotonic()
    _emit(progress_callback, "validation", 0.05, "Validating video file...")
    path = validate_video_file(video_path, max_upload_mb=cfg.max_upload_mb)
    source_name = display_name or path.name
    stages.append(
        StageStatus(
            stage="validation",
            status="completed",
            duration_seconds=round(time.monotonic() - t0, 3),
            message=f"Validated {source_name} ({path.stat().st_size:,} bytes).",
        )
    )

    # Stage 2: Extract technical metadata
    t0 = time.monotonic()
    _emit(progress_callback, "metadata", 0.14, "Reading technical metadata...")
    metadata = get_video_metadata(path, timeout_seconds=cfg.ffprobe_timeout_seconds)
    duration_s = float(metadata.get("duration_seconds") or 0.0)
    if duration_s > cfg.max_video_seconds:
        raise ValidationError(
            f"Video duration ({duration_s:.1f}s) exceeds the configured limit "
            f"({cfg.max_video_seconds}s)."
        )
    meta_engine = metadata.get("metadata_engine", "ffprobe")
    stages.append(
        StageStatus(
            stage="metadata",
            status="completed",
            duration_seconds=round(time.monotonic() - t0, 3),
            message=(
                f"Extracted metadata via {meta_engine}: "
                f"{metadata.get('width')}x{metadata.get('height')}, {duration_s:.2f}s."
            ),
            details={"engine": meta_engine},
        )
    )
    logger.info("Metadata extracted for %s via %s (%.2fs).", source_name, meta_engine, duration_s)

    # Stage 3: Scene detection
    t0 = time.monotonic()
    _emit(progress_callback, "scene_detection", 0.28, "Detecting scenes and transitions...")
    raw_scenes = detect_scenes(
        path,
        threshold=cfg.scene_threshold,
        min_scene_len_seconds=cfg.min_scene_len_seconds,
        fps=float(metadata.get("fps") or 0.0),
        max_scenes=cfg.max_scenes,
    )
    detector_used = raw_scenes[0].get("detector", "unknown") if raw_scenes else "none"
    stages.append(
        StageStatus(
            stage="scene_detection",
            status="completed",
            duration_seconds=round(time.monotonic() - t0, 3),
            message=f"Detected {len(raw_scenes)} scene(s) via {detector_used}.",
            details={"detector": detector_used, "scene_count": len(raw_scenes)},
        )
    )

    # Stage 4: Frame extraction & contact sheet
    t0 = time.monotonic()
    _emit(progress_callback, "frame_extraction", 0.42, "Extracting representative frames...")
    raw_scenes = extract_representative_frames(path, raw_scenes, out_dir / "frames")
    contact_sheet_path: str | None = None
    if cfg.create_contact_sheet:
        try:
            contact_sheet_path = build_contact_sheet(raw_scenes, out_dir / "contact_sheet.jpg")
        except Exception as exc:
            logger.warning("Contact sheet creation failed: %s", exc)
    extracted_count = sum(1 for s in raw_scenes if s.get("representative_frame"))
    stages.append(
        StageStatus(
            stage="frame_extraction",
            status="completed" if extracted_count > 0 else "failed",
            duration_seconds=round(time.monotonic() - t0, 3),
            message=(
                f"Extracted {extracted_count}/{len(raw_scenes)} representative frame(s)"
                + (" and contact sheet." if contact_sheet_path else ".")
            ),
        )
    )

    # Stage 5: Visual style, lighting, composition & camera motion
    t0 = time.monotonic()
    _emit(progress_callback, "visual_analysis", 0.56, "Analyzing lighting, colors, and motion...")
    visual_profiles = analyze_scene_visuals(
        path,
        raw_scenes,
        motion_sample_frames=cfg.motion_sample_frames,
    )
    for scene, profile in zip(raw_scenes, visual_profiles, strict=False):
        scene["visual"] = profile
    stages.append(
        StageStatus(
            stage="visual_analysis",
            status="completed",
            duration_seconds=round(time.monotonic() - t0, 3),
            message=f"Computed color, lighting, composition, and motion profiles for {len(visual_profiles)} scene(s).",
        )
    )

    # Stage 6: Optional vision models (CLIP / local VLM)
    vision_result = VisionModelResult(reason="Disabled by user.")
    if cfg.enable_vision_models:
        t0 = time.monotonic()
        _emit(progress_callback, "vision_models", 0.64, "Running optional local vision models...")
        try:
            from backend.analyzers.vision_models import analyze_with_vision_models

            raw_vision = analyze_with_vision_models(
                raw_scenes,
                clip_model_id=cfg.clip_model_id,
                vlm_model_id=cfg.vlm_model_id,
                device_preference=cfg.device_preference,
            )
            vision_result = VisionModelResult(**raw_vision)
            for scene in raw_scenes:
                summary = vision_result.scene_summaries.get(int(scene["scene_index"])) or {}
                if summary and scene.get("visual"):
                    scene["visual"]["vision_labels"] = summary.get("clip_labels", [])
                    scene["visual"]["vlm_description"] = summary.get("vlm_caption")
            stages.append(
                StageStatus(
                    stage="vision_models",
                    status="completed" if vision_result.available else "unavailable",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=vision_result.reason or "Vision models completed.",
                )
            )
        except Exception as exc:
            logger.warning("Vision model stage failed: %s", exc)
            vision_result = VisionModelResult(available=False, reason=str(exc))
            stages.append(
                StageStatus(
                    stage="vision_models",
                    status="failed",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=f"Vision model stage failed: {exc}",
                )
            )
    else:
        stages.append(
            StageStatus(
                stage="vision_models",
                status="skipped",
                message="Disabled by configuration/user (optional local CLIP/VLM).",
            )
        )

    # Stage 7: Optional speech transcription (Whisper)
    transcript_result = TranscriptResult(reason="Disabled by user.")
    if run_transcription:
        t0 = time.monotonic()
        _emit(progress_callback, "transcription", 0.72, "Transcribing speech (optional Whisper)...")
        try:
            from backend.analyzers.transcription import transcribe_audio

            raw_tr = transcribe_audio(
                path,
                model_name=cfg.whisper_model,
                device_preference=cfg.device_preference,
                scenes=raw_scenes,
                has_audio_stream=int(metadata.get("audio_streams") or 0) > 0,
            )
            transcript_result = TranscriptResult(**raw_tr)
            stages.append(
                StageStatus(
                    stage="transcription",
                    status="completed" if transcript_result.available else "unavailable",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=(
                        f"Transcribed {transcript_result.word_count} words."
                        if transcript_result.available
                        else transcript_result.reason
                    ),
                )
            )
        except Exception as exc:
            logger.warning("Transcription failed: %s", exc)
            transcript_result = TranscriptResult(available=False, reason=str(exc))
            stages.append(
                StageStatus(
                    stage="transcription",
                    status="failed",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=f"Transcription failed: {exc}",
                )
            )
    else:
        stages.append(
            StageStatus(
                stage="transcription",
                status="skipped",
                message="Disabled by user (enable Whisper transcription to extract speech).",
            )
        )

    # Stage 8: Audio signal analysis
    audio_result = AudioAnalysis(reason="Disabled by user.")
    if cfg.enable_audio_analysis:
        t0 = time.monotonic()
        _emit(progress_callback, "audio_analysis", 0.80, "Analyzing audio energy and timing...")
        try:
            tr_dicts = [seg.model_dump() for seg in transcript_result.segments]
            audio_result = analyze_audio(
                path,
                metadata,
                transcript_segments=tr_dicts,
                scenes=raw_scenes,
                timeout_seconds=cfg.ffmpeg_timeout_seconds,
            )
            stages.append(
                StageStatus(
                    stage="audio_analysis",
                    status="completed" if audio_result.available else "unavailable",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=(
                        f"Analyzed audio via {audio_result.engine} (RMS {audio_result.rms_db_mean} dBFS)."
                        if audio_result.available
                        else audio_result.reason
                    ),
                )
            )
        except Exception as exc:
            logger.warning("Audio analysis failed: %s", exc)
            audio_result = AudioAnalysis(available=False, reason=str(exc))
            stages.append(
                StageStatus(
                    stage="audio_analysis",
                    status="failed",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=f"Audio analysis failed: {exc}",
                )
            )
    else:
        stages.append(
            StageStatus(
                stage="audio_analysis",
                status="skipped",
                message="Disabled by user.",
            )
        )

    # Stage 9: Optional OCR text detection
    ocr_result = OcrResult(reason="Disabled by user.")
    if run_ocr:
        t0 = time.monotonic()
        _emit(progress_callback, "ocr", 0.87, "Detecting on-screen text (optional OCR)...")
        try:
            from backend.analyzers.ocr import extract_ocr

            frame_entries = [
                {
                    "frame": s["representative_frame"],
                    "scene_index": s["scene_index"],
                    "timestamp_seconds": round((s["start_seconds"] + s["end_seconds"]) / 2.0, 3),
                }
                for s in raw_scenes
                if s.get("representative_frame")
            ]
            raw_ocr = extract_ocr(
                frame_entries,
                languages=list(cfg.ocr_languages),
                device_preference=cfg.device_preference,
                max_frames=cfg.max_ocr_frames,
            )
            ocr_result = OcrResult(**raw_ocr)
            stages.append(
                StageStatus(
                    stage="ocr",
                    status="completed" if ocr_result.available else "unavailable",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=(
                        f"Detected {len(ocr_result.items)} text region(s) via {ocr_result.engine}."
                        if ocr_result.available
                        else ocr_result.reason
                    ),
                )
            )
        except Exception as exc:
            logger.warning("OCR failed: %s", exc)
            ocr_result = OcrResult(available=False, reason=str(exc))
            stages.append(
                StageStatus(
                    stage="ocr",
                    status="failed",
                    duration_seconds=round(time.monotonic() - t0, 3),
                    message=f"OCR failed: {exc}",
                )
            )
    else:
        stages.append(
            StageStatus(
                stage="ocr",
                status="skipped",
                message="Disabled by user (enable OCR to read visible text).",
            )
        )

    # Attach OCR and transcript excerpts to scenes
    ocr_by_scene: dict[int, list[str]] = {}
    for item in ocr_result.items:
        if item.scene_index is not None:
            ocr_by_scene.setdefault(item.scene_index, []).append(item.text)

    transcript_by_scene: dict[int, list[str]] = {}
    for seg in transcript_result.segments:
        if seg.scene_index is not None:
            transcript_by_scene.setdefault(seg.scene_index, []).append(seg.text)

    # Stage 10: Editing, attention heuristics & recreation blueprint
    _emit(progress_callback, "blueprint", 0.94, "Generating editing stats and recreation blueprint...")
    editing = analyze_editing(raw_scenes, duration_s)
    attention = analyze_attention_heuristics(
        raw_scenes,
        editing,
        audio_result,
        [s.model_dump() for s in transcript_result.segments],
        [o.model_dump() for o in ocr_result.items],
        duration_s,
    )

    scene_records: list[SceneRecord] = []
    for item in raw_scenes:
        idx = int(item["scene_index"])
        vis_raw = item.get("visual") or {}
        visual_obj = SceneVisualProfile(**vis_raw) if vis_raw else None
        ocr_texts = list(dict.fromkeys(ocr_by_scene.get(idx, [])))
        tr_excerpt = " ".join(transcript_by_scene.get(idx, []))

        observations = [
            EvidenceItem(
                kind="observed",
                statement=f"Scene duration is {item['duration_seconds']:.2f}s ({item['start_seconds']:.2f}s–{item['end_seconds']:.2f}s).",
                confidence=0.95,
                evidence=f"Measured by {item.get('detector', 'scene_detector')}.",
            ),
        ]
        if visual_obj:
            observations.append(
                EvidenceItem(
                    kind="observed",
                    statement=(
                        f"Mean brightness {visual_obj.brightness_mean:.1f}/255, "
                        f"contrast std {visual_obj.contrast_std:.1f}, "
                        f"saturation {visual_obj.saturation_mean:.1f}/255."
                    ),
                    confidence=0.98,
                    evidence="Computed directly from extracted representative frame pixels.",
                )
            )
            observations.append(
                EvidenceItem(
                    kind="inferred",
                    statement=(
                        f"Camera motion estimate: {visual_obj.camera_motion_estimate.replace('_', ' ')} "
                        f"(magnitude {visual_obj.motion_magnitude:.2f})."
                    ),
                    confidence=0.58,
                    evidence="Sampled frame-pair motion heuristic; may confuse object motion with camera motion.",
                )
            )
        observations.append(
            EvidenceItem(
                kind="unknown",
                statement="Original editing software, plugins, LUTs, exact fonts, and prompts cannot be recovered from rendered pixels.",
                confidence=1.0,
                evidence="Flattened video exports do not normally embed editable project histories.",
            )
        )

        scene_records.append(
            SceneRecord(
                scene_index=idx,
                start_seconds=float(item["start_seconds"]),
                end_seconds=float(item["end_seconds"]),
                duration_seconds=float(item["duration_seconds"]),
                representative_frame=item.get("representative_frame"),
                transition_in=str(item.get("transition_in") or "unknown"),
                visual=visual_obj,
                ocr_text=ocr_texts,
                transcript_excerpt=tr_excerpt,
                observations=observations,
            )
        )

    blueprint = generate_recreation_blueprint(
        metadata=metadata,
        scenes=scene_records,
        editing=editing,
        audio=audio_result,
        transcript=transcript_result,
        ocr=ocr_result,
    )

    limitations = [
        "Scene boundaries and transition types are algorithmic estimates and may need manual verification.",
        "No actual viewer-retention curve or audience behavior can be inferred from video pixels alone.",
        "Exact original editor, plugins, LUTs, source assets, fonts, camera lenses, and AI prompts cannot be reliably recovered.",
        "Camera-motion estimates cannot always distinguish object movement from physical camera movement.",
    ]
    if meta_engine != "ffprobe":
        limitations.append(
            "Technical metadata was extracted via PyAV fallback because FFprobe was not found on PATH."
        )
    if not transcript_result.available:
        limitations.append(f"Speech transcription was not active: {transcript_result.reason}")
    if not ocr_result.available:
        limitations.append(f"On-screen text OCR was not active: {ocr_result.reason}")
    if not vision_result.available and cfg.enable_vision_models:
        limitations.append(f"Optional vision models were unavailable: {vision_result.reason}")

    has_core_failure = any(s.status == "failed" and s.stage in {"validation", "metadata", "scene_detection"} for s in stages)
    status = "partial" if has_core_failure else "completed"

    report = VideoReport(
        source_name=source_name,
        status=status,
        contact_sheet=contact_sheet_path,
        metadata=VideoMetadata(**{k: v for k, v in metadata.items() if k != "metadata_engine"}).model_dump()
        | {"metadata_engine": meta_engine},
        stages=stages,
        scenes=scene_records,
        editing=editing,
        audio=audio_result,
        transcript=transcript_result,
        ocr=ocr_result,
        vision_models=vision_result,
        attention=attention,
        recreation_blueprint=blueprint,
        limitations=limitations,
    )
    _emit(progress_callback, "done", 1.0, "Analysis complete.")
    return report
