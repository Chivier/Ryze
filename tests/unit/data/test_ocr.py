"""Behavioral contracts for OXR parsing and failure propagation."""

import json
from pathlib import Path

import httpx
import pytest
import respx

from ryze.core.task import TaskStatus
from ryze.data.ocr import PDFOCRProcessor


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-1.4\n%%EOF")
    return path


@pytest.fixture
def oxr_payload():
    return {
        "code": 0,
        "message": "success",
        "warnings": [],
        "data": {
            "task_id": "parse-1",
            "error": None,
            "result": {
                "file_name": "document.pdf",
                "outputs": {
                    "markdown": "# 科学\n\n$x_i * y$\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```python\nx_y = 2 * 3\n```",
                    "json": {"pages": [{"page_num": 0, "blocks": [{"type": "Formula", "content": "$x_i * y$", "bbox": [1, 2, 3, 4]}]}]},
                },
            },
            "metadata": {"page_num": 1, "file_type": ".pdf"},
        },
    }


@respx.mock
def test_preserves_structured_document(pdf, tmp_path, oxr_payload):
    respx.post("http://oxr.test/v1/parse/sync").respond(json=oxr_payload)
    result = PDFOCRProcessor({"base_url": "http://oxr.test/v1/"}).process_pdf(str(pdf), str(tmp_path / "parsed"))
    outputs = oxr_payload["data"]["result"]["outputs"]
    assert Path(result["output_path"]).read_text() == outputs["markdown"]
    assert json.loads(Path(result["json_path"]).read_text()) == outputs["json"]
    assert result["page_count"] == 1


@pytest.mark.parametrize("payload", [
    {"code": 1137, "message": "Model unavailable", "data": None},
    {"code": 0, "data": {"error": "Page failed"}},
    {"code": 0, "data": {"result": {"outputs": {"markdown": "", "json": {"pages": []}}}}},
    {"code": 0, "data": {"result": {"outputs": {"markdown": "hello"}}}},
])
@respx.mock
def test_invalid_parse_cannot_succeed_or_write_artifacts(pdf, tmp_path, payload):
    respx.post("http://oxr.test/v1/parse/sync").respond(json=payload)
    output = tmp_path / "parsed"
    task = PDFOCRProcessor({"base_url": "http://oxr.test/v1"}).as_task(str(pdf), str(output))
    result = task.run()
    assert result.status == TaskStatus.FAILED
    assert not output.exists()


@respx.mock
def test_transport_failure_is_not_empty_success(pdf, tmp_path):
    respx.post("http://oxr.test/v1/parse/sync").mock(side_effect=httpx.ReadTimeout("Model timed out"))
    task = PDFOCRProcessor({"base_url": "http://oxr.test/v1"}).as_task(str(pdf), str(tmp_path / "parsed"))
    result = task.run()
    assert result.status == TaskStatus.FAILED
    assert "timed out" in result.error
