"""Optional local CLIP and Vision-Language Model (VLM) adapters.

No model weights are bundled in this repository and no external API calls are made.
When `transformers` and `torch` are installed and enabled explicitly, CLIP provides
zero-shot scene labels and an optional local VLM can generate deeper scene captions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.validation import detect_compute_device

logger = logging.getLogger("videoxray.vision_models")

DEFAULT_ZERO_SHOT_LABELS = [
    "person speaking to camera",
    "outdoor landscape",
    "indoor studio or desk",
    "screen recording or software UI",
    "product close-up",
    "text graphic or title card",
    "action or fast movement",
    "food or cooking",
    "document or diagram",
    "dark night scene",
    "bright daylight scene",
    "animated or illustrated graphic",
]


def analyze_with_vision_models(
    scenes: list[dict[str, Any]],
    *,
    clip_model_id: str = "openai/clip-vit-base-patch32",
    vlm_model_id: str = "",
    device_preference: str = "auto",
    max_frames: int = 30,
) -> dict[str, Any]:
    """Run optional local CLIP zero-shot tagging and/or a configured local VLM."""
    usable = [
        s for s in scenes[:max_frames]
        if s.get("representative_frame") and Path(s["representative_frame"]).is_file()
    ]
    if not usable:
        return {
            "available": False,
            "clip_available": False,
            "vlm_available": False,
            "scene_summaries": {},
            "reason": "No representative frames available for vision models.",
        }

    try:
        import torch  # noqa: F401
        from PIL import Image
        from transformers import pipeline
    except ImportError:
        return {
            "available": False,
            "clip_available": False,
            "vlm_available": False,
            "scene_summaries": {},
            "reason": (
                "Optional vision packages missing. Install with: pip install -e '.[vision]'. "
                "OpenCV/Pillow observable visual analysis remains active."
            ),
        }

    device_name = detect_compute_device(device_preference)
    device_idx = 0 if device_name == "cuda" else -1
    summaries: dict[int, dict[str, Any]] = {}
    clip_ok = False
    vlm_ok = False
    notes: list[str] = []

    if clip_model_id:
        try:
            clf = pipeline(
                "zero-shot-image-classification",
                model=clip_model_id,
                device=device_idx,
            )
            for scene in usable:
                with Image.open(scene["representative_frame"]) as img:
                    preds = clf(img.convert("RGB"), candidate_labels=DEFAULT_ZERO_SHOT_LABELS)
                top = [
                    {"label": str(p["label"]), "score": round(float(p["score"]), 3)}
                    for p in preds[:3]
                ]
                summaries.setdefault(int(scene["scene_index"]), {})["clip_labels"] = top
            clip_ok = True
        except Exception as exc:
            logger.warning("Optional CLIP model failed: %s", exc)
            notes.append(f"CLIP unavailable ({exc}).")

    if vlm_model_id:
        try:
            captioner = pipeline("image-to-text", model=vlm_model_id, device=device_idx)
            for scene in usable:
                with Image.open(scene["representative_frame"]) as img:
                    out = captioner(img.convert("RGB"))
                if out and isinstance(out, list):
                    text = str(out[0].get("generated_text", "")).strip()
                    if text:
                        summaries.setdefault(int(scene["scene_index"]), {})["vlm_caption"] = text
            vlm_ok = True
        except Exception as exc:
            logger.warning("Optional VLM model failed: %s", exc)
            notes.append(f"VLM '{vlm_model_id}' unavailable ({exc}).")
    else:
        notes.append("No VLM_MODEL_ID configured (optional).")

    return {
        "available": clip_ok or vlm_ok,
        "clip_available": clip_ok,
        "clip_model": clip_model_id if clip_ok else None,
        "vlm_available": vlm_ok,
        "vlm_model": vlm_model_id if vlm_ok else None,
        "device": device_name,
        "scene_summaries": summaries,
        "reason": " ".join(notes),
    }
