"""Representative frame extraction and annotated contact sheet generation."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("videoxray.frames")


def _format_ts(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    mins, rem_ms = divmod(total_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{mins:02d}:{secs:02d}.{ms // 100}"


def _extract_with_opencv(
    video_path: Path, scenes: list[dict[str, Any]], output: Path
) -> list[dict[str, Any]]:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the uploaded video.")

    results: list[dict[str, Any]] = []
    try:
        for scene in scenes:
            item = dict(scene)
            midpoint = (item["start_seconds"] + item["end_seconds"]) / 2.0
            frame = None
            for target_s in (midpoint, item["start_seconds"] + 0.05, item["start_seconds"]):
                capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, target_s) * 1000.0)
                ok, candidate = capture.read()
                if ok and candidate is not None and candidate.size > 0:
                    frame = candidate
                    break
            if frame is None:
                item["representative_frame"] = None
                results.append(item)
                continue
            target = output / f"scene_{item['scene_index']:04d}.jpg"
            if not cv2.imwrite(str(target), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
                raise RuntimeError(f"Could not write extracted frame: {target}")
            item["representative_frame"] = str(target)
            results.append(item)
    finally:
        capture.release()
    return results


def _extract_with_pyav(
    video_path: Path, scenes: list[dict[str, Any]], output: Path
) -> list[dict[str, Any]]:
    import av

    results: list[dict[str, Any]] = []
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise RuntimeError("No video stream available for frame extraction.")
        stream = container.streams.video[0]
        time_base = float(stream.time_base) if stream.time_base else 1.0 / 30.0

        for scene in scenes:
            item = dict(scene)
            midpoint = (item["start_seconds"] + item["end_seconds"]) / 2.0
            image = _seek_closest_frame(container, stream, time_base, midpoint)
            if image is None:
                image = _seek_closest_frame(container, stream, time_base, item["start_seconds"])
            if image is None:
                item["representative_frame"] = None
                results.append(item)
                continue
            target = output / f"scene_{item['scene_index']:04d}.jpg"
            image.convert("RGB").save(target, format="JPEG", quality=88)
            item["representative_frame"] = str(target)
            results.append(item)
    return results


def _seek_closest_frame(
    container: Any,
    stream: Any,
    time_base: float,
    target_seconds: float,
) -> Image.Image | None:
    try:
        target_pts = max(0, int(target_seconds / time_base))
        container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        best_frame = None
        for frame in container.decode(stream):
            best_frame = frame
            if frame.pts is None:
                break
            t = float(frame.pts * time_base)
            if t >= target_seconds - 0.04:
                break
        return best_frame.to_image() if best_frame is not None else None
    except Exception as exc:
        logger.debug("PyAV frame seek failed at %.2fs: %s", target_seconds, exc)
        return None


def extract_representative_frames(
    video_path: str | Path,
    scenes: list[dict[str, Any]],
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Extract one representative JPEG frame at the midpoint of each detected scene."""
    path = Path(video_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    try:
        import cv2  # noqa: F401
    except ImportError:
        try:
            import av  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "No frame extraction backend available. Install opencv-python-headless or av."
            ) from exc
        return _extract_with_pyav(path, scenes, output)
    return _extract_with_opencv(path, scenes, output)


def build_contact_sheet(
    scenes: list[dict[str, Any]],
    output_path: str | Path,
    *,
    columns: int = 4,
    thumb_width: int = 360,
    max_tiles: int = 40,
) -> str | None:
    """Create a labeled grid contact sheet image from extracted scene thumbnails."""
    usable = [s for s in scenes if s.get("representative_frame") and Path(s["representative_frame"]).is_file()]
    if not usable:
        return None

    selected = usable[:max_tiles]
    with Image.open(selected[0]["representative_frame"]) as sample_img:
        ratio = sample_img.height / max(sample_img.width, 1)
    thumb_height = max(120, min(420, int(round(thumb_width * ratio))))
    cols = max(1, min(columns, len(selected)))
    rows = math.ceil(len(selected) / cols)

    pad = 16
    label_h = 44
    header_h = 48
    canvas_w = pad + cols * (thumb_width + pad)
    canvas_h = header_h + pad + rows * (thumb_height + label_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    title = f"VideoX-Ray AI Contact Sheet - {len(selected)} of {len(usable)} scenes"
    draw.text((pad, 16), title, fill=(235, 240, 248), font=font)

    for idx, scene in enumerate(selected):
        r, c = divmod(idx, cols)
        x = pad + c * (thumb_width + pad)
        y = header_h + pad + r * (thumb_height + label_h + pad)
        draw.rounded_rectangle(
            [x - 2, y - 2, x + thumb_width + 2, y + thumb_height + label_h + 2],
            radius=6,
            fill=(24, 29, 39),
            outline=(52, 62, 78),
            width=1,
        )
        try:
            with Image.open(scene["representative_frame"]) as img:
                tile = img.convert("RGB")
                tile.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
                paste_x = x + (thumb_width - tile.width) // 2
                paste_y = y + (thumb_height - tile.height) // 2
                canvas.paste(tile, (paste_x, paste_y))
        except Exception as exc:
            logger.debug("Skipping contact sheet tile %s: %s", scene.get("scene_index"), exc)
            continue

        line1 = (
            f"Scene {scene['scene_index']:02d}  "
            f"{_format_ts(scene['start_seconds'])} - {_format_ts(scene['end_seconds'])}"
        )
        line2 = f"{scene['duration_seconds']:.2f}s | {scene.get('transition_in', 'cut')}"
        draw.text((x + 8, y + thumb_height + 6), line1, fill=(235, 240, 248), font=font)
        draw.text((x + 8, y + thumb_height + 23), line2, fill=(148, 163, 184), font=font)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="JPEG", quality=90)
    return str(target)
