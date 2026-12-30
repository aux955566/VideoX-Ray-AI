"""End-to-end pipeline, CLI, and FastAPI server integration tests."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn

from backend.config import AnalysisConfig
from backend.pipeline import analyze_video
from backend.server import app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _multipart_upload(url: str, field_name: str, file_path: Path, fields: dict[str, str]) -> dict:
    boundary = "----VideoXRayTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode()
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
        f"Content-Type: video/mp4\r\n\r\n".encode()
    )
    parts.append(file_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_pipeline_end_to_end(synthetic_video: Path, tmp_path: Path) -> None:
    events: list[tuple[str, float, str]] = []
    cfg = AnalysisConfig(
        enable_audio_analysis=True,
        enable_transcription=False,
        enable_ocr=False,
        enable_vision_models=False,
        create_contact_sheet=True,
        motion_sample_frames=4,
    )
    report = analyze_video(
        synthetic_video,
        tmp_path / "run",
        config=cfg,
        progress_callback=lambda s, p, m: events.append((s, p, m)),
    )
    assert report.status == "completed"
    assert len(report.scenes) >= 3
    assert report.contact_sheet is not None and Path(report.contact_sheet).is_file()
    assert report.audio.available is True
    assert report.editing.cuts_detected >= 2
    assert len(report.recreation_blueprint.scene_instructions) == len(report.scenes)
    assert events and events[-1][1] == 1.0
    dumped = json.loads(report.model_dump_json())
    assert dumped["source_name"] == synthetic_video.name


def test_cli_check_demo_and_analyze(tmp_path: Path) -> None:
    chk = subprocess.run(
        [sys.executable, "-m", "backend.cli", "check"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(chk.stdout)
    assert "core_packages" in parsed

    clip = tmp_path / "cli_demo.mp4"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "demo-clip",
            "--output",
            str(clip),
            "--scenes",
            "2",
            "--scene-seconds",
            "1.5",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert clip.is_file()

    out_json = tmp_path / "out" / "report.json"
    subprocess.run(
        [sys.executable, "-m", "backend.cli", "analyze", str(clip), "--output", str(out_json)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.is_file()
    assert out_json.with_suffix(".md").is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "completed"


def test_fastapi_endpoints_and_security(synthetic_video: Path) -> None:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"{base}/api/health", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
            assert json.loads(resp.read().decode())["status"] == "ok"

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert "VideoX-Ray AI" in resp.read().decode("utf-8")

        try:
            urllib.request.urlopen(f"{base}/api/jobs/bad-id/files/../secret", timeout=5)
            raise AssertionError("Expected HTTP 400 or 404 on traversal path")
        except urllib.error.HTTPError as err:
            assert err.code in {400, 404}

        created = _multipart_upload(
            f"{base}/api/analyze",
            "file",
            synthetic_video,
            {
                "enable_audio_analysis": "true",
                "enable_transcription": "false",
                "enable_ocr": "false",
            },
        )
        job_id = created["job_id"]

        job = None
        for _ in range(60):
            with urllib.request.urlopen(f"{base}/api/jobs/{job_id}", timeout=5) as resp:
                job = json.loads(resp.read().decode())
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.2)

        assert job is not None and job["status"] == "completed"
        assert job["report"]["source_name"] == synthetic_video.name
        with urllib.request.urlopen(f"{base}/api/jobs/{job_id}/export/json", timeout=5) as resp:
            assert resp.status == 200
        with urllib.request.urlopen(f"{base}/api/jobs/{job_id}/export/markdown", timeout=5) as resp:
            assert b"Recreation Blueprint" in resp.read()
        cs_url = job["report"]["contact_sheet_url"]
        with urllib.request.urlopen(f"{base}{cs_url}", timeout=5) as resp:
            assert resp.status == 200
    finally:
        server.should_exit = True
        thread.join(timeout=5)
