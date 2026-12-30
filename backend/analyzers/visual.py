"""Visual style, lighting, color palette, composition, and camera-motion analysis.

Works with OpenCV/NumPy when installed, and falls back to Pillow/PyAV for CPU-only
environments without OpenCV. All inferred visual traits are labeled carefully and
no objects or semantic details are fabricated when vision models are unavailable.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageStat

logger = logging.getLogger("videoxray.visual")


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _pixels_of(img: Image.Image) -> list[Any]:
    return list(img.get_flattened_data()) if hasattr(img, "get_flattened_data") else list(img.getdata())


def _extract_palette(img: Image.Image, n_colors: int = 5) -> list[dict[str, Any]]:
    thumb = img.convert("RGB").resize((120, 68))
    quantized = thumb.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette() or []
    counts = quantized.getcolors(maxcolors=120 * 68) or []
    total = float(sum(c for c, _ in counts) or 1)
    counts.sort(key=lambda pair: pair[0], reverse=True)
    swatches: list[dict[str, Any]] = []
    for count, idx in counts[:n_colors]:
        base = idx * 3
        if base + 2 >= len(palette):
            continue
        rgb = (int(palette[base]), int(palette[base + 1]), int(palette[base + 2]))
        swatches.append(
            {
                "hex": _rgb_to_hex(rgb),
                "rgb": list(rgb),
                "proportion": round(count / total, 3),
            }
        )
    return swatches


def _compute_image_metrics(frame_path: Path) -> dict[str, Any]:
    with Image.open(frame_path) as raw:
        img = raw.convert("RGB")
        small = img.resize((256, 144))

        rgb_stat = ImageStat.Stat(small)
        r_mean, g_mean, b_mean = rgb_stat.mean
        gray = small.convert("L")
        gray_stat = ImageStat.Stat(gray)
        brightness = float(gray_stat.mean[0])
        contrast = float(gray_stat.stddev[0])

        hsv = small.convert("HSV")
        sat_mean = float(ImageStat.Stat(hsv).mean[1])

        edges = gray.filter(ImageFilter.FIND_EDGES)
        edge_pixels = _pixels_of(edges)
        edge_density = sum(1 for p in edge_pixels if p > 35) / max(len(edge_pixels), 1)
        sharpness = float(ImageStat.Stat(edges).stddev[0])

        warmth = max(-1.0, min(1.0, (r_mean - b_mean) / 128.0))
        palette = _extract_palette(small, n_colors=5)

        subject_zone, composition_note = _estimate_composition(edges, small)
        lighting_style = _classify_lighting(brightness, contrast, warmth, sat_mean)
        style_tags = _derive_style_tags(brightness, contrast, sat_mean, warmth, edge_density, sharpness)

    return {
        "brightness_mean": round(brightness, 2),
        "contrast_std": round(contrast, 2),
        "saturation_mean": round(sat_mean, 2),
        "sharpness_score": round(sharpness, 2),
        "warmth_score": round(warmth, 3),
        "lighting_style": lighting_style,
        "color_palette": palette,
        "edge_density": round(edge_density, 4),
        "subject_zone": subject_zone,
        "composition_note": composition_note,
        "style_tags": style_tags,
    }


def _estimate_composition(edges: Image.Image, rgb: Image.Image) -> tuple[str, str]:
    """Estimate visual focal zone on a 3x3 rule-of-thirds grid using edge + saturation energy."""
    w, h = 90, 54
    e_img = edges.resize((w, h))
    s_img = rgb.convert("HSV").split()[1].resize((w, h))
    e_px = _pixels_of(e_img)
    s_px = _pixels_of(s_img)

    grid = [[0.0 for _ in range(3)] for _ in range(3)]
    for y in range(h):
        gy = min(2, (y * 3) // h)
        row_off = y * w
        for x in range(w):
            gx = min(2, (x * 3) // w)
            idx = row_off + x
            grid[gy][gx] += 0.65 * e_px[idx] + 0.35 * s_px[idx]

    flat = [
        (grid[r][c], r, c)
        for r in range(3)
        for c in range(3)
    ]
    flat.sort(key=lambda item: item[0], reverse=True)
    total = sum(v for v, _, _ in flat) or 1.0
    top_val, tr, tc = flat[0]
    share = top_val / total

    vert = ["upper", "middle", "lower"][tr]
    horiz = ["left", "center", "right"][tc]
    zone = "center" if (tr == 1 and tc == 1) else f"{vert}-{horiz}"

    if share < 0.14:
        return "balanced-wide", "Visual detail is distributed fairly evenly across the frame."
    if zone == "center":
        return zone, "Highest edge/color detail clusters near the center (subject-centered framing estimate)."
    if tr in (0, 2) or tc in (0, 2):
        return zone, (
            f"Highest visual energy falls in the {zone} cell (off-center framing; consistent with "
            "rule-of-thirds style placement)."
        )
    return zone, f"Highest visual energy falls in the {zone} region."


def _classify_lighting(brightness: float, contrast: float, warmth: float, sat: float) -> str:
    tone = "warm" if warmth > 0.12 else ("cool" if warmth < -0.12 else "neutral")
    if brightness < 65:
        key = "low-key / dark"
    elif brightness > 185:
        key = "high-key / bright"
    else:
        key = "balanced exposure"
    contrast_label = "high-contrast" if contrast > 62 else ("soft/flat" if contrast < 32 else "moderate-contrast")
    if sat < 28:
        tone = "desaturated/monochrome-leaning"
    return f"{key}, {contrast_label}, {tone}"


def _derive_style_tags(
    brightness: float,
    contrast: float,
    sat: float,
    warmth: float,
    edge_density: float,
    sharpness: float,
) -> list[str]:
    tags: list[str] = []
    if sat < 25:
        tags.append("monochrome_or_muted")
    elif sat > 125:
        tags.append("vibrant_color")
    if brightness < 65:
        tags.append("moody_dark")
    elif brightness > 185:
        tags.append("bright_clean")
    if contrast > 65:
        tags.append("high_contrast")
    elif contrast < 30:
        tags.append("low_contrast_flat")
    if warmth > 0.15:
        tags.append("warm_grade")
    elif warmth < -0.15:
        tags.append("cool_grade")
    if edge_density < 0.04:
        tags.append("minimalist_or_clean_bg")
    elif edge_density > 0.20:
        tags.append("high_detail_busy")
    if sharpness < 16:
        tags.append("soft_focus_or_blur")
    return tags


def _sample_scene_gray_frames_pyav(
    video_path: Path,
    start_s: float,
    end_s: float,
    sample_count: int,
) -> list[tuple[int, int, list[float]]]:
    """Sample small grayscale buffers (width, height, floats) across a scene with PyAV."""
    import av

    if end_s - start_s <= 0.12 or sample_count < 2:
        return []

    w, h = 64, 36
    timestamps = [
        start_s + (end_s - start_s) * (i + 0.5) / sample_count
        for i in range(sample_count)
    ]
    samples: list[tuple[int, int, list[float]]] = []
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else 1.0 / 30.0
        for ts in timestamps:
            try:
                pts = max(0, int(ts / tb))
                container.seek(pts, stream=stream, backward=True, any_frame=False)
                for frame in container.decode(stream):
                    gray = frame.to_image().convert("L").resize((w, h))
                    samples.append((w, h, [float(p) for p in _pixels_of(gray)]))
                    break
            except Exception:
                continue
    return samples


def _estimate_motion_opencv(
    video_path: Path,
    start_s: float,
    end_s: float,
    sample_count: int,
) -> dict[str, Any]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    samples = []
    try:
        timestamps = [
            start_s + (end_s - start_s) * (i + 0.5) / sample_count
            for i in range(sample_count)
        ]
        for ts in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                small = cv2.resize(frame, (160, 90))
                samples.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()

    if len(samples) < 2:
        return {}

    dx_list: list[float] = []
    dy_list: list[float] = []
    mag_list: list[float] = []
    radial_list: list[float] = []
    h, w = samples[0].shape
    ys, xs = np.mgrid[0:h, 0:w]
    cx, cy = w / 2.0, h / 2.0
    rx = xs - cx
    ry = ys - cy
    rnorm = np.sqrt(rx * rx + ry * ry) + 1e-5

    for a, b in zip(samples, samples[1:], strict=False):
        flow = cv2.calcOpticalFlowFarneback(
            a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        fx, fy = flow[..., 0], flow[..., 1]
        mag = np.sqrt(fx * fx + fy * fy)
        dx_list.append(float(np.median(fx)))
        dy_list.append(float(np.median(fy)))
        mag_list.append(float(np.mean(mag)))
        radial = (fx * rx + fy * ry) / rnorm
        radial_list.append(float(np.mean(radial)))

    avg_mag = sum(mag_list) / len(mag_list)
    mean_dx = sum(dx_list) / len(dx_list)
    mean_dy = sum(dy_list) / len(dy_list)
    mean_rad = sum(radial_list) / len(radial_list)
    variance = sum((m - avg_mag) ** 2 for m in mag_list) / len(mag_list)

    return _classify_motion(avg_mag, variance, mean_dx, mean_dy, mean_rad)


def _estimate_motion_block_match(
    samples: list[tuple[int, int, list[float]]]
) -> dict[str, Any]:
    """Lightweight CPU block-shift + radial energy motion estimator without OpenCV."""
    if len(samples) < 2:
        return {}

    diffs: list[float] = []
    dxs: list[float] = []
    dys: list[float] = []
    radials: list[float] = []

    for (w, h, a), (_, _, b) in zip(samples, samples[1:], strict=False):
        mean_abs_diff = sum(abs(x - y) for x, y in zip(a, b, strict=False)) / max(len(a), 1)
        diffs.append(mean_abs_diff / 12.0)  # Normalize roughly onto optical-flow scale

        # Coarse global translation search (-3..3 pixels) on central patch
        best_err = float("inf")
        best_dx, best_dy = 0, 0
        margin = 4
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                err = 0.0
                count = 0
                for y in range(margin, h - margin, 3):
                    row_a = y * w
                    row_b = (y + dy) * w
                    for x in range(margin, w - margin, 3):
                        err += abs(a[row_a + x] - b[row_b + x + dx])
                        count += 1
                avg_err = err / max(count, 1)
                if avg_err < best_err:
                    best_err = avg_err
                    best_dx, best_dy = dx, dy
        dxs.append(float(best_dx))
        dys.append(float(best_dy))

        # Approximate zoom by comparing frame-pair edge spread variance vs center
        center_a = _region_mean_abs_grad(a, w, h, w // 4, 3 * w // 4, h // 4, 3 * h // 4)
        center_b = _region_mean_abs_grad(b, w, h, w // 4, 3 * w // 4, h // 4, 3 * h // 4)
        outer_a = max(0.1, _region_mean_abs_grad(a, w, h, 0, w, 0, h) - center_a * 0.25)
        outer_b = max(0.1, _region_mean_abs_grad(b, w, h, 0, w, 0, h) - center_b * 0.25)
        scale_shift = (outer_b / outer_a) - 1.0
        if abs(scale_shift) > 0.08:
            radials.append(scale_shift * 2.0)
        else:
            radials.append(0.0)

    avg_mag = sum(diffs) / len(diffs)
    mean_dx = sum(dxs) / len(dxs)
    mean_dy = sum(dys) / len(dys)
    mean_rad = sum(radials) / len(radials)
    variance = sum((m - avg_mag) ** 2 for m in diffs) / len(diffs)
    return _classify_motion(avg_mag, variance, mean_dx, mean_dy, mean_rad)


def _region_mean_abs_grad(
    pixels: list[float], w: int, h: int, x0: int, x1: int, y0: int, y1: int
) -> float:
    total = 0.0
    count = 0
    for y in range(max(0, y0), min(h - 1, y1), 2):
        row = y * w
        for x in range(max(0, x0), min(w - 1, x1), 2):
            total += abs(pixels[row + x + 1] - pixels[row + x]) + abs(
                pixels[row + w + x] - pixels[row + x]
            )
            count += 1
    return total / max(count, 1)


def _classify_motion(
    avg_mag: float,
    variance: float,
    mean_dx: float,
    mean_dy: float,
    mean_rad: float,
) -> dict[str, Any]:
    if avg_mag < 0.35:
        camera_motion = "static_or_locked"
        zoom = "none_detected"
    elif abs(mean_rad) > 0.55 and abs(mean_rad) > max(abs(mean_dx), abs(mean_dy)) * 0.85:
        camera_motion = "push_in_candidate" if mean_rad > 0 else "pull_out_candidate"
        zoom = "zoom_in_candidate" if mean_rad > 0 else "zoom_out_candidate"
    elif abs(mean_dx) > 0.85 and abs(mean_dx) >= abs(mean_dy) * 1.25:
        camera_motion = "pan_right_candidate" if mean_dx < 0 else "pan_left_candidate"
        zoom = "none_detected"
    elif abs(mean_dy) > 0.85 and abs(mean_dy) >= abs(mean_dx) * 1.25:
        camera_motion = "tilt_down_candidate" if mean_dy < 0 else "tilt_up_candidate"
        zoom = "none_detected"
    elif avg_mag > 3.2:
        camera_motion = "high_motion_or_handheld"
        zoom = "possible_dynamic_reframe"
    elif variance > 1.8:
        camera_motion = "variable_motion"
        zoom = "none_detected"
    else:
        camera_motion = "gentle_motion"
        zoom = "none_detected"

    return {
        "motion_magnitude": round(avg_mag, 3),
        "motion_variance": round(math.sqrt(max(0.0, variance)), 3),
        "camera_motion_estimate": camera_motion,
        "zoom_indicator": zoom,
    }


def _build_scene_description(profile: dict[str, Any], duration: float) -> str:
    pal = profile.get("color_palette") or []
    lead_colors = ", ".join(s["hex"] for s in pal[:3]) if pal else "unavailable"
    return (
        f"{duration:.2f}s shot with {profile.get('lighting_style', 'unknown lighting')}; "
        f"focal detail concentrated in the {profile.get('subject_zone', 'unknown')} zone; "
        f"dominant palette {lead_colors}; estimated camera motion: "
        f"{profile.get('camera_motion_estimate', 'unknown')}."
    )


def analyze_scene_visuals(
    video_path: str | Path,
    scenes: list[dict[str, Any]],
    *,
    motion_sample_frames: int = 5,
) -> list[dict[str, Any]]:
    """Compute observable color, lighting, composition, and motion profiles per scene."""
    path = Path(video_path)
    use_cv2 = False
    try:
        import cv2  # noqa: F401

        use_cv2 = True
    except ImportError:
        use_cv2 = False

    has_av = False
    if not use_cv2:
        try:
            import av  # noqa: F401

            has_av = True
        except ImportError:
            has_av = False

    profiles: list[dict[str, Any]] = []
    # Cap expensive motion sampling for very long videos with hundreds of scenes
    motion_scene_cap = 80
    for idx, scene in enumerate(scenes):
        frame_file = scene.get("representative_frame")
        if frame_file and Path(frame_file).is_file():
            metrics = _compute_image_metrics(Path(frame_file))
        else:
            metrics = {
                "brightness_mean": 0.0,
                "contrast_std": 0.0,
                "saturation_mean": 0.0,
                "sharpness_score": 0.0,
                "warmth_score": 0.0,
                "lighting_style": "unknown",
                "color_palette": [],
                "edge_density": 0.0,
                "subject_zone": "unknown",
                "composition_note": "No representative frame was extracted for this scene.",
                "style_tags": [],
            }

        motion: dict[str, Any] = {}
        if idx < motion_scene_cap and motion_sample_frames >= 2:
            try:
                if use_cv2:
                    motion = _estimate_motion_opencv(
                        path, scene["start_seconds"], scene["end_seconds"], motion_sample_frames
                    )
                elif has_av:
                    samples = _sample_scene_gray_frames_pyav(
                        path, scene["start_seconds"], scene["end_seconds"], motion_sample_frames
                    )
                    motion = _estimate_motion_block_match(samples)
            except Exception as exc:
                logger.debug("Motion analysis failed for scene %s: %s", scene.get("scene_index"), exc)

        profile = {
            **metrics,
            "motion_magnitude": motion.get("motion_magnitude", 0.0),
            "motion_variance": motion.get("motion_variance", 0.0),
            "camera_motion_estimate": motion.get("camera_motion_estimate", "unknown"),
            "zoom_indicator": motion.get("zoom_indicator", "none_detected"),
            "camera_angle_note": (
                "Exact lens focal length and camera angle cannot be verified from 2D pixels alone."
            ),
            "vision_labels": [],
            "vlm_description": None,
        }
        profile["scene_description"] = _build_scene_description(profile, scene["duration_seconds"])
        profiles.append(profile)
    return profiles
