"""Optional FastAPI local web server for VideoX-Ray AI.

Provides a zero-Streamlit local web studio (`videoxray serve`) with chunked file
uploads, live background job progress polling, safe artifact serving, and
JSON/Markdown/SRT report downloads.
"""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from backend.config import MAX_UPLOAD_MB, OUTPUT_DIR, ROOT_DIR, AnalysisConfig
from backend.demo import generate_synthetic_video
from backend.pipeline import analyze_video
from backend.reporting import render_markdown_report, render_srt
from backend.validation import check_environment, sanitize_filename

logger = logging.getLogger("videoxray.server")

app = FastAPI(title="VideoX-Ray AI", version="0.2.0")

STATIC_DIR = ROOT_DIR / "frontend" / "web"
RUNS_DIR = OUTPUT_DIR / "web_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _job_artifact_url(job_id: str, abs_path: str | None) -> str | None:
    if not abs_path:
        return None
    p = Path(abs_path).resolve()
    run_root = (RUNS_DIR / job_id).resolve()
    try:
        rel = p.relative_to(run_root)
    except ValueError:
        return None
    return f"/api/jobs/{job_id}/files/{rel.as_posix()}"


def _serialize_report_for_web(job_id: str, report_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(report_dict)
    out["contact_sheet_url"] = _job_artifact_url(job_id, out.get("contact_sheet"))
    scenes = []
    for scene in out.get("scenes", []):
        s_copy = dict(scene)
        s_copy["representative_frame_url"] = _job_artifact_url(
            job_id, s_copy.get("representative_frame")
        )
        scenes.append(s_copy)
    out["scenes"] = scenes
    return out


def _run_job(
    job_id: str,
    video_path: Path,
    run_dir: Path,
    display_name: str,
    config: AnalysisConfig,
    cleanup_video: bool,
) -> None:
    def _progress(stage: str, progress: float, message: str) -> None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is not None:
                job["stage"] = stage
                job["progress"] = round(progress, 3)
                job["message"] = message

    try:
        report = analyze_video(
            video_path,
            run_dir,
            config=config,
            progress_callback=_progress,
            display_name=display_name,
        )
        report_json = report.model_dump_json(indent=2)
        md_text = render_markdown_report(report)
        srt_text = render_srt(report)
        (run_dir / "report.json").write_text(report_json, encoding="utf-8")
        (run_dir / "report.md").write_text(md_text, encoding="utf-8")
        if srt_text:
            (run_dir / "subtitles.srt").write_text(srt_text, encoding="utf-8")

        web_report = _serialize_report_for_web(job_id, report.model_dump())
        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "status": "completed",
                    "progress": 1.0,
                    "stage": "done",
                    "message": "Analysis complete.",
                    "report": web_report,
                    "markdown": md_text,
                    "has_srt": bool(srt_text),
                }
            )
    except Exception as exc:
        logger.exception("Web analysis job %s failed", job_id)
        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "status": "failed",
                    "stage": "error",
                    "message": str(exc),
                    "error": str(exc),
                }
            )
    finally:
        if cleanup_video and video_path.exists():
            try:
                video_path.unlink()
            except OSError:
                pass


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "environment": check_environment()}


@app.post("/api/analyze")
async def api_analyze(
    file: Annotated[UploadFile, File()],
    enable_audio_analysis: bool = Form(True),
    enable_transcription: bool = Form(False),
    enable_ocr: bool = Form(False),
    enable_vision_models: bool = Form(False),
    whisper_model: str = Form("base"),
    max_scenes: int = Form(80),
) -> dict[str, Any]:
    safe_name = sanitize_filename(file.filename or "upload.mp4")
    job_id = uuid.uuid4().hex[:12]
    run_dir = RUNS_DIR / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    input_path = run_dir / f"input_{safe_name}"

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with input_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the configured {MAX_UPLOAD_MB} MB limit.",
                    )
                out.write(chunk)
        if written == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    except HTTPException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc
    finally:
        await file.close()

    cfg = AnalysisConfig(
        enable_audio_analysis=enable_audio_analysis,
        enable_transcription=enable_transcription,
        enable_ocr=enable_ocr,
        enable_vision_models=enable_vision_models,
        whisper_model=whisper_model.strip() or "base",
        max_scenes=max(1, min(200, int(max_scenes))),
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "source_name": safe_name,
            "status": "running",
            "progress": 0.02,
            "stage": "queued",
            "message": "Upload received; starting analysis...",
            "report": None,
            "markdown": "",
            "has_srt": False,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, input_path, run_dir, safe_name, cfg, True),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "source_name": safe_name}


@app.post("/api/demo")
def api_demo(
    enable_audio_analysis: bool = Form(True),
    enable_transcription: bool = Form(False),
    enable_ocr: bool = Form(False),
    enable_vision_models: bool = Form(False),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    run_dir = RUNS_DIR / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    demo_path = run_dir / "synthetic_demo.mp4"
    try:
        generate_synthetic_video(demo_path, num_scenes=3, scene_seconds=2.0, include_audio=True)
    except Exception as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Could not generate demo clip: {exc}") from exc

    cfg = AnalysisConfig(
        enable_audio_analysis=enable_audio_analysis,
        enable_transcription=enable_transcription,
        enable_ocr=enable_ocr,
        enable_vision_models=enable_vision_models,
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "source_name": "synthetic_demo.mp4",
            "status": "running",
            "progress": 0.05,
            "stage": "queued",
            "message": "Synthetic demo created; starting analysis...",
            "report": None,
            "markdown": "",
            "has_srt": False,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, demo_path, run_dir, "synthetic_demo.mp4", cfg, True),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "source_name": "synthetic_demo.mp4"}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict[str, Any]:
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.get("/api/jobs/{job_id}/export/json")
def api_export_json(job_id: str) -> FileResponse:
    target = (RUNS_DIR / job_id / "report.json").resolve()
    if not job_id.isalnum() or not target.is_file():
        raise HTTPException(status_code=404, detail="JSON report not found.")
    return FileResponse(target, media_type="application/json", filename="videoxray_report.json")


@app.get("/api/jobs/{job_id}/export/markdown")
def api_export_markdown(job_id: str) -> PlainTextResponse:
    target = (RUNS_DIR / job_id / "report.md").resolve()
    if not job_id.isalnum() or not target.is_file():
        raise HTTPException(status_code=404, detail="Markdown report not found.")
    return PlainTextResponse(
        target.read_text(encoding="utf-8"),
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="videoxray_report.md"'},
    )


@app.get("/api/jobs/{job_id}/export/srt")
def api_export_srt(job_id: str) -> PlainTextResponse:
    target = (RUNS_DIR / job_id / "subtitles.srt").resolve()
    if not job_id.isalnum() or not target.is_file():
        raise HTTPException(status_code=404, detail="SRT subtitles not available for this job.")
    return PlainTextResponse(
        target.read_text(encoding="utf-8"),
        media_type="text/plain",
        headers={"Content-Disposition": 'attachment; filename="videoxray_subtitles.srt"'},
    )


@app.get("/api/jobs/{job_id}/files/{rel_path:path}")
def api_job_file(job_id: str, rel_path: str) -> FileResponse:
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    run_root = (RUNS_DIR / job_id).resolve()
    target = (run_root / rel_path).resolve()
    try:
        target.relative_to(run_root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Forbidden path.") from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target)


@app.get("/")
def root_index() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        return JSONResponse({"error": "Web frontend assets missing."}, status_code=404)
    return FileResponse(index)


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
