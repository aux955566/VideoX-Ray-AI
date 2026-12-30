"""Pydantic data models for VideoX-Ray AI analysis reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

EvidenceKind = Literal["observed", "inferred", "unknown"]
StageState = Literal["completed", "skipped", "unavailable", "failed"]


class EvidenceItem(BaseModel):
    """A single analytical statement tagged with provenance and confidence."""

    kind: EvidenceKind
    statement: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = ""


class StageStatus(BaseModel):
    """Execution status for one stage of the analysis pipeline."""

    stage: str
    status: StageState
    duration_seconds: float = 0.0
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class AudioStreamInfo(BaseModel):
    """Audio stream technical properties extracted by FFprobe."""

    codec: str | None = None
    channels: int | None = None
    channel_layout: str | None = None
    sample_rate: int | None = None
    bit_rate: int | None = None
    duration_seconds: float | None = None
    language: str | None = None


class VideoMetadata(BaseModel):
    """Container and stream metadata extracted from the source media."""

    filename: str
    duration_seconds: float = 0.0
    format_name: str | None = None
    size_bytes: int = 0
    bit_rate: int = 0
    video_codec: str | None = None
    width: int | None = None
    height: int | None = None
    display_width: int | None = None
    display_height: int | None = None
    rotation_degrees: int = 0
    aspect_ratio: str | None = None
    orientation: str | None = None
    frame_rate: str | None = None
    fps: float = 0.0
    pixel_format: str | None = None
    color_space: str | None = None
    audio_streams: int = 0
    primary_audio: AudioStreamInfo | None = None
    subtitle_streams: int = 0
    metadata_engine: str = "unknown"


class ColorSwatch(BaseModel):
    """Dominant color extracted from a sampled frame."""

    hex: str
    rgb: list[int]
    proportion: float = Field(ge=0.0, le=1.0)


class SceneVisualProfile(BaseModel):
    """Observable and estimated visual metrics for a single scene."""

    brightness_mean: float = 0.0  # 0..255
    contrast_std: float = 0.0
    saturation_mean: float = 0.0  # 0..255
    sharpness_score: float = 0.0
    warmth_score: float = 0.0  # -1 (cool) .. +1 (warm)
    lighting_style: str = "unknown"
    color_palette: list[ColorSwatch] = Field(default_factory=list)
    edge_density: float = 0.0
    subject_zone: str = "unknown"
    composition_note: str = ""
    motion_magnitude: float = 0.0
    motion_variance: float = 0.0
    camera_motion_estimate: str = "unknown"
    camera_angle_note: str = "Cannot be reliably determined from 2D pixels alone."
    zoom_indicator: str = "none_detected"
    style_tags: list[str] = Field(default_factory=list)
    vision_labels: list[dict[str, Any]] = Field(default_factory=list)
    vlm_description: str | None = None
    scene_description: str = ""


class SceneRecord(BaseModel):
    """A single detected scene or shot with metadata, frame path, and evidence."""

    scene_index: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    representative_frame: str | None = None
    transition_in: str = "unknown"
    visual: SceneVisualProfile | None = None
    ocr_text: list[str] = Field(default_factory=list)
    transcript_excerpt: str = ""
    observations: list[EvidenceItem] = Field(default_factory=list)


class TranscriptSegment(BaseModel):
    """Time-aligned speech segment."""

    start: float
    end: float
    text: str
    scene_index: int | None = None


class TranscriptResult(BaseModel):
    """Optional speech transcription result."""

    available: bool = False
    model: str | None = None
    language: str | None = None
    device: str | None = None
    word_count: int = 0
    speaking_rate_wpm: float | None = None
    pause_count: int = 0
    segments: list[TranscriptSegment] = Field(default_factory=list)
    reason: str = ""


class OcrItem(BaseModel):
    """Single detected text region from a sampled video frame."""

    frame: str
    scene_index: int | None = None
    timestamp_seconds: float | None = None
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[list[float]] = Field(default_factory=list)
    position_band: str = "unknown"
    relative_height_pct: float = 0.0
    engine: str = "easyocr"


class OcrResult(BaseModel):
    """Optional on-screen text detection result."""

    available: bool = False
    engine: str | None = None
    frames_scanned: int = 0
    unique_texts: list[str] = Field(default_factory=list)
    typography_note: str = (
        "Exact font family cannot be verified from flattened pixels; position and relative "
        "line height are estimated from OCR bounding boxes."
    )
    items: list[OcrItem] = Field(default_factory=list)
    reason: str = ""


class VisionModelResult(BaseModel):
    """Optional CLIP / local vision-language model analysis result."""

    available: bool = False
    clip_available: bool = False
    clip_model: str | None = None
    vlm_available: bool = False
    vlm_model: str | None = None
    device: str | None = None
    scene_summaries: dict[int, dict[str, Any]] = Field(default_factory=dict)
    reason: str = ""


class EditingAnalysis(BaseModel):
    """Aggregate editing rhythm, cut frequency, and transition estimates."""

    scene_count: int = 0
    cuts_detected: int = 0
    cuts_per_minute: float = 0.0
    average_shot_duration_seconds: float = 0.0
    median_shot_duration_seconds: float = 0.0
    shortest_shot_seconds: float = 0.0
    longest_shot_seconds: float = 0.0
    shot_duration_std_seconds: float = 0.0
    pacing_label: str = "unknown"
    rhythm_note: str = ""
    transition_counts: dict[str, int] = Field(default_factory=dict)
    motion_effects_summary: list[str] = Field(default_factory=list)
    observations: list[EvidenceItem] = Field(default_factory=list)


class EnergyPoint(BaseModel):
    """Compact audio energy timeline sample."""

    time_seconds: float
    rms_db: float


class SilenceSegment(BaseModel):
    """Detected low-energy audio window."""

    start_seconds: float
    end_seconds: float
    duration_seconds: float


class AudioAnalysis(BaseModel):
    """Audio signal characteristics from FFmpeg/NumPy and optional librosa."""

    available: bool = False
    has_audio_stream: bool = False
    engine: str = "none"
    duration_seconds: float = 0.0
    sample_rate: int | None = None
    channels: int | None = None
    rms_db_mean: float | None = None
    peak_db: float | None = None
    dynamic_range_db: float | None = None
    zero_crossing_rate_mean: float | None = None
    silence_ratio: float = 0.0
    silence_segments: list[SilenceSegment] = Field(default_factory=list)
    energy_curve: list[EnergyPoint] = Field(default_factory=list)
    tempo_bpm_estimate: float | None = None
    beat_timestamps: list[float] = Field(default_factory=list)
    onset_burst_timestamps: list[float] = Field(default_factory=list)
    spectral_centroid_hz: float | None = None
    music_sfx_note: str = ""
    voiceover_sync_note: str = ""
    reason: str = ""
    observations: list[EvidenceItem] = Field(default_factory=list)


class AttentionMarker(BaseModel):
    """A heuristic timestamp pointing to a potential attention or retention tactic."""

    category: Literal[
        "hook",
        "pattern_interrupt",
        "visual_change",
        "curiosity_gap",
        "story_progression",
        "emotional_peak_candidate",
        "call_to_action",
    ]
    start_seconds: float
    end_seconds: float
    label: str
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_heuristic: bool = True


class AttentionAnalysis(BaseModel):
    """Heuristic attention/retention observations with explicit caveats."""

    disclaimer: str = (
        "All items in this section are heuristic estimates derived from observable pacing, "
        "visual change, audio energy, OCR, and transcript cues. Actual viewer retention and "
        "audience behavior cannot be determined without platform analytics or audience studies."
    )
    opening_hook_summary: str = ""
    story_structure_estimate: str = ""
    markers: list[AttentionMarker] = Field(default_factory=list)
    observations: list[EvidenceItem] = Field(default_factory=list)


class SceneBlueprint(BaseModel):
    """Actionable recreation guide for a single scene."""

    scene_index: int
    time_range: list[float]
    suggested_duration_seconds: float
    transition_in_suggestion: str
    camera_and_framing: str
    lighting_and_color: str
    text_and_typography: str
    motion_and_effects: str
    audio_and_voiceover: str
    editing_instructions: list[str] = Field(default_factory=list)
    evidence_status: str = "estimate_from_observable_properties"


class RecreationBlueprint(BaseModel):
    """Complete practical blueprint to recreate the video's observable structure and style."""

    overview: str = ""
    target_format: dict[str, Any] = Field(default_factory=dict)
    timeline_summary: list[dict[str, Any]] = Field(default_factory=list)
    scene_instructions: list[SceneBlueprint] = Field(default_factory=list)
    color_grading_direction: list[str] = Field(default_factory=list)
    typography_and_graphics_guidance: list[str] = Field(default_factory=list)
    animation_and_transition_guidance: list[str] = Field(default_factory=list)
    audio_and_music_guidance: list[str] = Field(default_factory=list)
    voiceover_and_subtitle_guidance: list[str] = Field(default_factory=list)
    suggested_free_software_and_assets: list[dict[str, str]] = Field(default_factory=list)
    production_checklist: list[str] = Field(default_factory=list)
    estimation_notice: str = (
        "Original editing software, plugins, fonts, camera settings, LUTs, and prompts are "
        "labeled as estimates where they cannot be verified from the rendered video."
    )


class VideoReport(BaseModel):
    """Top-level report returned by the VideoX-Ray AI pipeline."""

    project: str = "VideoX-Ray AI"
    schema_version: str = "2.0"
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_name: str
    status: str = "completed"
    contact_sheet: str | None = None
    metadata: VideoMetadata | dict[str, Any] = Field(default_factory=dict)
    stages: list[StageStatus] = Field(default_factory=list)
    scenes: list[SceneRecord] = Field(default_factory=list)
    editing: EditingAnalysis = Field(default_factory=EditingAnalysis)
    audio: AudioAnalysis = Field(default_factory=AudioAnalysis)
    transcript: TranscriptResult = Field(default_factory=TranscriptResult)
    ocr: OcrResult = Field(default_factory=OcrResult)
    vision_models: VisionModelResult = Field(default_factory=VisionModelResult)
    attention: AttentionAnalysis = Field(default_factory=AttentionAnalysis)
    recreation_blueprint: RecreationBlueprint = Field(default_factory=RecreationBlueprint)
    limitations: list[str] = Field(default_factory=list)
