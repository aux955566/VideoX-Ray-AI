"""Tests for Pydantic report schema models."""

import json

import pytest
from pydantic import ValidationError

from backend.models import EvidenceItem, VideoReport


def test_evidence_confidence_validation() -> None:
    item = EvidenceItem(kind="observed", statement="A cut was detected.", confidence=0.9)
    assert item.confidence == 0.9

    with pytest.raises(ValidationError):
        EvidenceItem(kind="observed", statement="Bad confidence", confidence=1.5)


def test_report_defaults_and_roundtrip() -> None:
    report = VideoReport(source_name="sample.mp4")
    assert report.status == "completed"
    assert report.scenes == []
    assert report.transcript.available is False
    assert report.ocr.available is False
    assert report.schema_version == "2.0"

    raw = report.model_dump_json()
    parsed = json.loads(raw)
    rehydrated = VideoReport.model_validate(parsed)
    assert rehydrated.source_name == "sample.mp4"
