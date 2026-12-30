"""Command-line interface for VideoX-Ray AI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.config import OUTPUT_DIR, WHISPER_MODEL, AnalysisConfig
from backend.demo import generate_synthetic_video
from backend.pipeline import analyze_video
from backend.reporting import render_markdown_report, render_srt
from backend.validation import check_environment


def _print_progress(stage: str, progress: float, message: str) -> None:
    pct = int(round(progress * 100))
    print(f"[{pct:3d}%] {stage}: {message}", flush=True)


def _cmd_analyze(args: argparse.Namespace) -> int:
    output = Path(args.output)
    run_dir = Path(args.work_dir) if args.work_dir else output.parent
    cfg = AnalysisConfig(
        enable_audio_analysis=not args.no_audio_analysis,
        enable_transcription=args.audio,
        enable_ocr=args.ocr,
        enable_vision_models=args.vision,
        whisper_model=args.whisper_model,
        max_scenes=args.max_scenes,
        create_contact_sheet=not args.no_contact_sheet,
    )

    try:
        report = analyze_video(
            args.video,
            run_dir,
            enable_audio=args.audio,
            enable_ocr=args.ocr,
            config=cfg,
            progress_callback=_print_progress if args.verbose else None,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"JSON report saved to {output}")

    md_path = Path(args.markdown) if args.markdown else output.with_suffix(".md")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Markdown report saved to {md_path}")

    srt_content = render_srt(report)
    if srt_content:
        srt_path = output.with_suffix(".srt")
        srt_path.write_text(srt_content, encoding="utf-8")
        print(f"SRT subtitles saved to {srt_path}")

    if report.contact_sheet:
        print(f"Contact sheet saved to {report.contact_sheet}")
    return 0


def _cmd_check(_args: argparse.Namespace) -> int:
    env = check_environment()
    print(json.dumps(env, indent=2))
    return 0


def _cmd_demo_clip(args: argparse.Namespace) -> int:
    out = Path(args.output)
    try:
        path = generate_synthetic_video(
            out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            scene_seconds=args.scene_seconds,
            num_scenes=args.scenes,
            include_audio=not args.no_audio,
        )
    except Exception as exc:
        print(f"Error creating demo clip: {exc}", file=sys.stderr)
        return 1
    print(f"Synthetic demo clip saved to {path}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "FastAPI/Uvicorn web extras are not installed. "
            "Run 'streamlit run frontend/app.py' or install 'pip install -e \".[web]\"'.",
            file=sys.stderr,
        )
        return 1
    print(f"Starting VideoX-Ray AI web server on http://{args.host}:{args.port}")
    uvicorn.run("backend.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videoxray",
        description="VideoX-Ray AI — local-first video analysis and recreation blueprint tool.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze a local video file.")
    p_analyze.add_argument("video", help="Path to the input video file.")
    p_analyze.add_argument("--output", default=str(OUTPUT_DIR / "report.json"), help="JSON output path.")
    p_analyze.add_argument("--markdown", default=None, help="Optional Markdown report path.")
    p_analyze.add_argument("--work-dir", default=None, help="Directory for extracted frames/contact sheet.")
    p_analyze.add_argument("--audio", action="store_true", help="Enable optional Whisper speech transcription.")
    p_analyze.add_argument("--ocr", action="store_true", help="Enable optional EasyOCR/PaddleOCR text detection.")
    p_analyze.add_argument("--vision", action="store_true", help="Enable optional local CLIP/VLM vision models.")
    p_analyze.add_argument("--whisper-model", default=WHISPER_MODEL, help="Whisper model name (tiny/base/small/...).")
    p_analyze.add_argument("--max-scenes", type=int, default=200, help="Maximum scenes to keep.")
    p_analyze.add_argument("--no-audio-analysis", action="store_true", help="Skip audio energy/silence analysis.")
    p_analyze.add_argument("--no-contact-sheet", action="store_true", help="Skip contact sheet image generation.")
    p_analyze.add_argument("--verbose", action="store_true", help="Print live pipeline progress.")
    p_analyze.set_defaults(func=_cmd_analyze)

    p_check = sub.add_parser("check", help="Inspect FFmpeg, compute device, and optional package availability.")
    p_check.set_defaults(func=_cmd_check)

    p_demo = sub.add_parser("demo-clip", help="Generate a synthetic copyright-free multi-scene MP4 for testing.")
    p_demo.add_argument("--output", default=str(OUTPUT_DIR / "demo_clip.mp4"))
    p_demo.add_argument("--width", type=int, default=640)
    p_demo.add_argument("--height", type=int, default=360)
    p_demo.add_argument("--fps", type=int, default=24)
    p_demo.add_argument("--scenes", type=int, default=3)
    p_demo.add_argument("--scene-seconds", type=float, default=2.0)
    p_demo.add_argument("--no-audio", action="store_true")
    p_demo.set_defaults(func=_cmd_demo_clip)

    p_serve = sub.add_parser("serve", help="Start the local FastAPI web interface (zero-Streamlit alternative).")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
