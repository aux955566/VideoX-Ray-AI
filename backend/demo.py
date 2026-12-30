"""Synthetic demo video generator (no copyrighted media required).

Creates a short multi-scene MP4 with distinct visual scenes (solid gradients, geometric
motion, brightness shifts) plus an optional synthesized audio track (tone bursts + silence).
Uses FFmpeg when available; falls back to PyAV + Pillow when FFmpeg CLI is not installed.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _draw_scene_frame(
    width: int,
    height: int,
    scene_idx: int,
    local_progress: float,
    total_progress: float,
) -> Image.Image:
    palettes = [
        ((18, 28, 52), (56, 189, 248), "SCENE 1: HOOK"),
        ((60, 22, 24), (251, 146, 60), "SCENE 2: SETUP"),
        ((16, 48, 38), (52, 211, 153), "SCENE 3: REVEAL"),
    ]
    bg, accent, label = palettes[scene_idx % len(palettes)]
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Subtle animated accent rectangle / moving subject to test optical flow & pan motion
    box_w = int(width * 0.22)
    box_h = int(height * 0.28)
    if scene_idx == 0:
        cx = int(width * (0.25 + 0.50 * local_progress))
        cy = height // 2
    elif scene_idx == 1:
        # Simulate push-in / growing shape
        scale = 0.65 + 0.7 * local_progress
        box_w = int(box_w * scale)
        box_h = int(box_h * scale)
        cx, cy = width // 2, height // 2
    else:
        cx = width // 2
        cy = int(height * (0.35 + 0.30 * math.sin(local_progress * math.pi)))

    draw.rounded_rectangle(
        [cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2],
        radius=16,
        fill=accent,
    )

    # Subtle top bar & progress strip
    draw.rectangle([0, height - 10, int(width * total_progress), height], fill=accent)
    font = ImageFont.load_default()
    draw.text((28, 24), f"VideoX-Ray AI Synthetic Clip - {label}", fill=(241, 245, 249), font=font)
    draw.text((28, 46), "Generated locally for testing (no copyrighted media)", fill=(180, 194, 212), font=font)
    return img


def generate_synthetic_video(
    output_path: str | Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    scene_seconds: float = 2.0,
    num_scenes: int = 3,
    include_audio: bool = True,
) -> Path:
    """Create a deterministic synthetic multi-scene MP4 test clip."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    total_duration = scene_seconds * num_scenes

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        inputs: list[str] = []
        filter_parts: list[str] = []
        colors = ["#121c34", "#9a3412", "#d9f99d", "#1e293b"]
        for i in range(num_scenes):
            c = colors[i % len(colors)]
            inputs.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c={c}:s={width}x{height}:d={scene_seconds}:r={fps}",
                ]
            )
            filter_parts.append(f"[{i}:v]")
        filter_str = "".join(filter_parts) + f"concat=n={num_scenes}:v=1:a=0[v]"
        cmd = [ffmpeg, "-y", *inputs]
        if include_audio:
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency=440:duration={total_duration}",
                    "-filter_complex",
                    filter_str,
                    "-map",
                    "[v]",
                    "-map",
                    f"{num_scenes}:a",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(out),
                ]
            )
        else:
            cmd.extend(
                [
                    "-filter_complex",
                    filter_str,
                    "-map",
                    "[v]",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(out),
                ]
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and out.is_file() and out.stat().st_size > 0:
            return out

    # PyAV + Pillow fallback (works cleanly when ffmpeg binary isn't installed)
    import av

    frames_per_scene = max(6, int(round(fps * scene_seconds)))
    total_frames = frames_per_scene * num_scenes

    with av.open(str(out), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"preset": "ultrafast", "crf": "23", "g": str(max(12, fps))}

        astream = None
        sample_rate = 16_000
        if include_audio:
            astream = container.add_stream("aac", rate=sample_rate)
            astream.layout = "mono"

        for idx in range(total_frames):
            scene_idx = idx // frames_per_scene
            local_p = (idx % frames_per_scene) / max(1, frames_per_scene - 1)
            total_p = idx / max(1, total_frames - 1)
            img = _draw_scene_frame(width, height, scene_idx, local_p, total_p)
            frame = av.VideoFrame.from_image(img)
            for packet in vstream.encode(frame):
                container.mux(packet)

        for packet in vstream.encode():
            container.mux(packet)

        if astream is not None:
            total_samples = int(round(total_duration * sample_rate))
            chunk_size = 1024
            cursor = 0
            while cursor < total_samples:
                n = min(chunk_size, total_samples - cursor)
                t0 = cursor / float(sample_rate)
                # Alternate loud tones (scene 0 & 2) with near-silence gap (middle)
                pcm_vals = []
                for k in range(n):
                    t = t0 + k / float(sample_rate)
                    if 2.2 <= t <= 3.3:
                        amp = 0.0
                    elif t < 2.2:
                        amp = 0.35 * math.sin(2.0 * math.pi * 440.0 * t)
                    else:
                        amp = 0.60 * math.sin(2.0 * math.pi * 587.33 * t)
                    pcm_vals.append(max(-32767, min(32767, int(amp * 32767))))
                pcm_bytes = struct.pack(f"<{n}h", *pcm_vals)
                aframe = av.AudioFrame(format="s16", layout="mono", samples=n)
                aframe.sample_rate = sample_rate
                aframe.pts = cursor
                aframe.time_base = Fraction(1, sample_rate)
                aframe.planes[0].update(pcm_bytes)
                for packet in astream.encode(aframe):
                    container.mux(packet)
                cursor += n
            for packet in astream.encode():
                container.mux(packet)

    return out
