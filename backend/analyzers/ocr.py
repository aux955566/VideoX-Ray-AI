"""Optional on-screen text detection via EasyOCR or PaddleOCR (lazy-loaded)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

from backend.validation import detect_compute_device

logger = logging.getLogger("videoxray.ocr")


def _to_json_bbox(raw_bbox: Any) -> list[list[float]]:
    """Convert numpy/nested bounding boxes into JSON-serializable float lists."""
    points: list[list[float]] = []
    try:
        for pt in raw_bbox:
            points.append([round(float(pt[0]), 1), round(float(pt[1]), 1)])
    except Exception:
        return []
    return points


def _bbox_geometry(
    bbox: list[list[float]], frame_height: int
) -> tuple[str, float]:
    if not bbox or frame_height <= 0:
        return "unknown", 0.0
    ys = [pt[1] for pt in bbox if len(pt) >= 2]
    if not ys:
        return "unknown", 0.0
    min_y, max_y = min(ys), max(ys)
    center_ratio = ((min_y + max_y) / 2.0) / float(frame_height)
    height_pct = max(0.0, (max_y - min_y) / float(frame_height) * 100.0)
    if center_ratio < 0.33:
        band = "upper"
    elif center_ratio > 0.67:
        band = "lower"
    else:
        band = "center"
    return band, round(height_pct, 2)


def _run_easyocr(
    frame_entries: list[dict[str, Any]],
    languages: list[str],
    use_gpu: bool,
    min_confidence: float,
) -> list[dict[str, Any]]:
    import easyocr

    reader = easyocr.Reader(languages, gpu=use_gpu)
    items: list[dict[str, Any]] = []
    for entry in frame_entries:
        frame_path = str(entry["frame"])
        try:
            with Image.open(frame_path) as im:
                frame_h = im.height
        except Exception:
            frame_h = 0

        for raw_bbox, text, conf in reader.readtext(frame_path):
            cleaned = str(text).strip()
            score = float(conf)
            if not cleaned or score < min_confidence:
                continue
            bbox = _to_json_bbox(raw_bbox)
            band, rel_h = _bbox_geometry(bbox, frame_h)
            items.append(
                {
                    "frame": frame_path,
                    "scene_index": entry.get("scene_index"),
                    "timestamp_seconds": entry.get("timestamp_seconds"),
                    "text": cleaned,
                    "confidence": round(max(0.0, min(1.0, score)), 3),
                    "bbox": bbox,
                    "position_band": band,
                    "relative_height_pct": rel_h,
                    "engine": "easyocr",
                }
            )
    return items


def _run_paddleocr(
    frame_entries: list[dict[str, Any]],
    min_confidence: float,
) -> list[dict[str, Any]]:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    items: list[dict[str, Any]] = []
    for entry in frame_entries:
        frame_path = str(entry["frame"])
        try:
            with Image.open(frame_path) as im:
                frame_h = im.height
        except Exception:
            frame_h = 0

        results = ocr.ocr(frame_path, cls=True) or []
        for page in results:
            if not page:
                continue
            for line in page:
                raw_bbox, text_conf = line
                cleaned = str(text_conf[0]).strip()
                score = float(text_conf[1])
                if not cleaned or score < min_confidence:
                    continue
                bbox = _to_json_bbox(raw_bbox)
                band, rel_h = _bbox_geometry(bbox, frame_h)
                items.append(
                    {
                        "frame": frame_path,
                        "scene_index": entry.get("scene_index"),
                        "timestamp_seconds": entry.get("timestamp_seconds"),
                        "text": cleaned,
                        "confidence": round(max(0.0, min(1.0, score)), 3),
                        "bbox": bbox,
                        "position_band": band,
                        "relative_height_pct": rel_h,
                        "engine": "paddleocr",
                    }
                )
    return items


def extract_ocr(
    frame_paths: list[str | Path] | list[dict[str, Any]],
    *,
    languages: list[str] | None = None,
    device_preference: str = "auto",
    min_confidence: float = 0.25,
    max_frames: int = 60,
) -> dict[str, Any]:
    """Extract on-screen text from sampled frames using EasyOCR or PaddleOCR.

    Accepts either plain file paths or dicts containing {'frame', 'scene_index', 'timestamp_seconds'}.
    """
    entries: list[dict[str, Any]] = []
    for item in frame_paths:
        if isinstance(item, dict):
            path = Path(str(item.get("frame", "")))
            if path.is_file():
                entries.append({**item, "frame": str(path)})
        else:
            path = Path(item)
            if path.is_file():
                entries.append({"frame": str(path), "scene_index": None, "timestamp_seconds": None})

    entries = entries[:max_frames]
    if not entries:
        return {
            "available": False,
            "engine": None,
            "frames_scanned": 0,
            "unique_texts": [],
            "items": [],
            "reason": "No extracted frames were available for OCR.",
        }

    langs = languages or ["en"]
    use_gpu = detect_compute_device(device_preference) == "cuda"

    easyocr_error: str | None = None
    try:
        import easyocr  # noqa: F401

        items = _run_easyocr(entries, langs, use_gpu=use_gpu, min_confidence=min_confidence)
        unique_texts = list(dict.fromkeys(i["text"] for i in items))
        return {
            "available": True,
            "engine": "easyocr",
            "frames_scanned": len(entries),
            "unique_texts": unique_texts,
            "items": items,
            "reason": "",
        }
    except ImportError:
        easyocr_error = "EasyOCR not installed"
    except Exception as exc:
        logger.warning("EasyOCR failed at runtime: %s", exc)
        easyocr_error = f"EasyOCR runtime error: {exc}"

    try:
        import paddleocr  # noqa: F401

        items = _run_paddleocr(entries, min_confidence=min_confidence)
        unique_texts = list(dict.fromkeys(i["text"] for i in items))
        return {
            "available": True,
            "engine": "paddleocr",
            "frames_scanned": len(entries),
            "unique_texts": unique_texts,
            "items": items,
            "reason": "",
        }
    except ImportError:
        return {
            "available": False,
            "engine": None,
            "frames_scanned": 0,
            "unique_texts": [],
            "items": [],
            "reason": (
                f"{easyocr_error}. Install EasyOCR ('pip install -e \".[ocr]\"') or "
                "PaddleOCR ('pip install -e \".[paddleocr]\"')."
            ),
        }
    except Exception as exc:
        logger.warning("PaddleOCR failed at runtime: %s", exc)
        return {
            "available": False,
            "engine": None,
            "frames_scanned": 0,
            "unique_texts": [],
            "items": [],
            "reason": f"{easyocr_error}; PaddleOCR runtime error: {exc}",
        }
