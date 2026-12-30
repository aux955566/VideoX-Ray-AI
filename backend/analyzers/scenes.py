"""Scene boundary detection with PySceneDetect, OpenCV, and PyAV fallbacks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.config import MAX_SCENES, MIN_SCENE_LEN_SECONDS, SCENE_THRESHOLD

logger = logging.getLogger("videoxray.scenes")


def _rgb_histogram(img: Any, bins: int = 8) -> list[float]:
    """Compute a normalized RGB color histogram from a PIL RGB image."""
    small = img.resize((96, 54))
    hist = small.histogram()
    total = float(96 * 54) or 1.0
    stride = 256 // bins
    out: list[float] = []
    for channel in range(3):
        offset = channel * 256
        for b in range(bins):
            s = sum(hist[offset + b * stride : offset + (b + 1) * stride])
            out.append(s / total)
    return out


def _hist_l1_distance(h1: list[float], h2: list[float]) -> float:
    """Return mean L1 histogram distance scaled to 0..1."""
    return sum(abs(a - b) for a, b in zip(h1, h2, strict=False)) / 6.0


def _mean_luma(img: Any) -> float:
    gray = img.convert("L").resize((48, 27))
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    return sum(pixels) / max(len(pixels), 1)


def _classify_transition(
    prev_luma: float | None,
    curr_luma: float,
    diff_score: float,
    is_first: bool,
) -> str:
    if is_first:
        return "fade_from_black" if curr_luma < 24 else "opening_frame"
    if prev_luma is not None and prev_luma < 20 and curr_luma > 35:
        return "fade_from_black"
    if prev_luma is not None and curr_luma < 20 and prev_luma > 35:
        return "fade_to_black"
    if prev_luma is not None and (curr_luma - prev_luma) > 95:
        return "flash_cut"
    if diff_score >= 0.42:
        return "hard_cut"
    if diff_score >= 0.22:
        return "dissolve_or_soft_cut"
    return "cut"


def _detect_with_pyscenedetect(
    video_path: Path,
    threshold: float,
    min_scene_len_seconds: float,
    fps: float,
) -> list[dict[str, Any]]:
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import ContentDetector

    video = open_video(str(video_path))
    effective_fps = fps if fps > 0 else float(getattr(video, "frame_rate", 24.0) or 24.0)
    min_frames = max(5, int(round(effective_fps * min_scene_len_seconds)))
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_frames))
    manager.detect_scenes(video, show_progress=False)
    scene_list = manager.get_scene_list()

    if not scene_list:
        duration = float(video.duration.get_seconds())
        return [
            {
                "scene_index": 1,
                "start_seconds": 0.0,
                "end_seconds": round(duration, 3),
                "duration_seconds": round(duration, 3),
                "transition_in": "opening_frame",
                "detector": "pyscenedetect",
            }
        ]

    scenes: list[dict[str, Any]] = []
    for index, (start, end) in enumerate(scene_list, start=1):
        start_s = float(start.get_seconds())
        end_s = float(end.get_seconds())
        scenes.append(
            {
                "scene_index": index,
                "start_seconds": round(start_s, 3),
                "end_seconds": round(end_s, 3),
                "duration_seconds": round(max(0.0, end_s - start_s), 3),
                "transition_in": "opening_frame" if index == 1 else "hard_cut",
                "detector": "pyscenedetect",
            }
        )
    return scenes


def _detect_with_opencv(
    video_path: Path,
    threshold: float,
    min_scene_len_seconds: float,
) -> list[dict[str, Any]]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open video for scene detection.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0
    sample_stride = max(1, int(round(fps / 6.0)))  # ~6 samples/sec for speed
    hist_threshold = max(0.18, min(0.75, threshold / 75.0))

    prev_hist = None
    prev_luma: float | None = None
    last_cut = 0.0
    cuts: list[tuple[float, str]] = [(0.0, "opening_frame")]
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_stride == 0:
                t = frame_idx / fps if fps > 0 else 0.0
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                luma = float(hsv[:, :, 2].mean())
                if prev_hist is not None:
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    diff = max(0.0, 1.0 - corr)
                    if diff >= hist_threshold and (t - last_cut) >= min_scene_len_seconds:
                        trans = _classify_transition(prev_luma, luma, diff, is_first=False)
                        cuts.append((t, trans))
                        last_cut = t
                else:
                    cuts[0] = (0.0, _classify_transition(None, luma, 0.0, is_first=True))
                prev_hist = hist
                prev_luma = luma
            frame_idx += 1
        if duration <= 0 and fps > 0:
            duration = frame_idx / fps
    finally:
        cap.release()

    return _cuts_to_scenes(cuts, duration, "opencv_histogram")


def _detect_with_pyav(
    video_path: Path,
    threshold: float,
    min_scene_len_seconds: float,
) -> list[dict[str, Any]]:
    import av

    container = av.open(str(video_path))
    hist_threshold = max(0.18, min(0.65, threshold / 95.0))
    cuts: list[tuple[float, str]] = [(0.0, "opening_frame")]
    prev_hist: list[float] | None = None
    prev_luma: float | None = None
    last_cut = 0.0
    last_sample_t = -1.0
    duration = 0.0

    with container:
        if not container.streams.video:
            raise RuntimeError("No video stream found for scene detection.")
        vs = container.streams.video[0]
        if container.duration is not None and container.duration > 0:
            duration = float(container.duration) / float(av.time_base)
        fps = float(vs.average_rate or vs.guessed_rate or 24.0)
        sample_interval = max(0.08, 1.0 / min(fps, 8.0))
        frame_idx = 0

        for frame in container.decode(vs):
            if frame.pts is not None and frame.time_base is not None:
                t = float(frame.pts * frame.time_base)
            else:
                t = frame_idx / fps
            frame_idx += 1
            if t - last_sample_t < sample_interval:
                continue
            last_sample_t = t

            img = frame.to_image()
            curr_hist = _rgb_histogram(img)
            curr_luma = _mean_luma(img)
            if prev_hist is not None:
                diff = _hist_l1_distance(prev_hist, curr_hist)
                # Also catch strong luminance jumps (e.g., fade to/from black or flashes)
                luma_jump = abs(curr_luma - (prev_luma or curr_luma)) / 255.0
                score = max(diff, luma_jump * 0.9)
                if score >= hist_threshold and (t - last_cut) >= min_scene_len_seconds:
                    trans = _classify_transition(prev_luma, curr_luma, score, is_first=False)
                    cuts.append((t, trans))
                    last_cut = t
            else:
                cuts[0] = (0.0, _classify_transition(None, curr_luma, 0.0, is_first=True))
            prev_hist = curr_hist
            prev_luma = curr_luma

        if duration <= 0 and last_sample_t > 0:
            duration = last_sample_t + sample_interval

    return _cuts_to_scenes(cuts, duration, "pyav_histogram")


def _cuts_to_scenes(
    cuts: list[tuple[float, str]],
    duration: float,
    detector: str,
) -> list[dict[str, Any]]:
    duration = max(0.0, float(duration))
    if not cuts:
        return [
            {
                "scene_index": 1,
                "start_seconds": 0.0,
                "end_seconds": round(duration, 3),
                "duration_seconds": round(duration, 3),
                "transition_in": "opening_frame",
                "detector": detector,
            }
        ]

    scenes: list[dict[str, Any]] = []
    for idx, (start_s, transition) in enumerate(cuts):
        end_s = cuts[idx + 1][0] if idx + 1 < len(cuts) else duration
        if end_s < start_s:
            end_s = start_s
        scenes.append(
            {
                "scene_index": idx + 1,
                "start_seconds": round(start_s, 3),
                "end_seconds": round(end_s, 3),
                "duration_seconds": round(max(0.0, end_s - start_s), 3),
                "transition_in": transition,
                "detector": detector,
            }
        )
    return scenes


def _refine_transitions_pyav(video_path: Path, scenes: list[dict[str, Any]]) -> None:
    """Refine transition_in labels around scene boundaries using luminance/diff probes."""
    if len(scenes) <= 1:
        return
    try:
        import av
    except ImportError:
        return

    try:
        with av.open(str(video_path)) as container:
            vs = container.streams.video[0]
            for scene in scenes[1:40]:  # Cap probes on very long videos
                t = scene["start_seconds"]
                before = _grab_image_at(container, vs, max(0.0, t - 0.12))
                after = _grab_image_at(container, vs, t + 0.05)
                if before is None or after is None:
                    continue
                l_before = _mean_luma(before)
                l_after = _mean_luma(after)
                diff = _hist_l1_distance(_rgb_histogram(before), _rgb_histogram(after))
                scene["transition_in"] = _classify_transition(l_before, l_after, diff, is_first=False)
    except Exception as exc:
        logger.debug("Transition refinement skipped: %s", exc)


def _grab_image_at(container: Any, stream: Any, timestamp_seconds: float) -> Any:
    try:
        target_pts = int(timestamp_seconds / float(stream.time_base))
        container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            return frame.to_image()
    except Exception:
        return None
    return None


def detect_scenes(
    video_path: str | Path,
    *,
    threshold: float = SCENE_THRESHOLD,
    min_scene_len_seconds: float = MIN_SCENE_LEN_SECONDS,
    fps: float = 0.0,
    max_scenes: int = MAX_SCENES,
) -> list[dict[str, Any]]:
    """Detect scene boundaries using PySceneDetect with OpenCV and PyAV fallbacks."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    scenes: list[dict[str, Any]] | None = None

    try:
        scenes = _detect_with_pyscenedetect(path, threshold, min_scene_len_seconds, fps)
        _refine_transitions_pyav(path, scenes)
    except ImportError:
        logger.info("PySceneDetect not installed; falling back to OpenCV/PyAV scene detector.")
    except Exception as exc:
        logger.warning("PySceneDetect failed (%s); attempting fallback detector.", exc)

    if scenes is None:
        try:
            scenes = _detect_with_opencv(path, threshold, min_scene_len_seconds)
        except ImportError:
            logger.info("OpenCV not installed; falling back to PyAV histogram scene detector.")
        except Exception as exc:
            logger.warning("OpenCV scene detection failed (%s); attempting PyAV fallback.", exc)

    if scenes is None:
        try:
            scenes = _detect_with_pyav(path, threshold, min_scene_len_seconds)
        except ImportError as exc:
            raise RuntimeError(
                "No scene detection backend is available. Install pyscenedetect, opencv, or av."
            ) from exc

    if max_scenes > 0 and len(scenes) > max_scenes:
        logger.warning("Detected %d scenes; truncating to MAX_SCENES=%d.", len(scenes), max_scenes)
        scenes = scenes[:max_scenes]
    return scenes
