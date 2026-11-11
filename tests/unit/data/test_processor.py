"""Data orchestration regressions: failures and artifact isolation."""

import json
from pathlib import Path

import pytest
import respx

from ryze.data.processor import RyzeDataProcessor


@pytest.fixture
def processor(tmp_path):
    return RyzeDataProcessor({
        "ocr": {"base_url": "http://oxr.test/v1"},
        "output_base": str(tmp_path / "output"),
        "dataset": {"min_text_length": 10},
    })


@respx.mock
def test_same_document_runs_do_not_mix_or_overwrite_artifacts(processor, tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF")
    markdown = "# Paper\n\nThis scientific document describes an important experiment. Its results are reproducible."
    respx.post("http://oxr.test/v1/parse/sync").respond(json={
        "code": 0,
        "data": {
            "error": None,
            "result": {"outputs": {"markdown": markdown, "json": {"pages": [{"blocks": []}]}}},
            "metadata": {"page_num": 1},
        },
    })
    first = processor.process_single_pdf(str(pdf))
    second = processor.process_single_pdf(str(pdf))
    assert first["output_dir"] != second["output_dir"]
    for result in (first, second):
        assert Path(result["ocr_result"]["output_path"]).read_text() == markdown
        train = json.loads(Path(result["dataset_result"]["train_path"]).read_text())
        assert train[0]["input"] == markdown
        log = json.loads((Path(result["output_dir"]) / "processing_log.json").read_text())
        assert log["dataset_result"]["train_samples"] == 1


@respx.mock
def test_batch_reports_model_failure_without_generating_dataset(processor, tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF")
    respx.post("http://oxr.test/v1/parse/sync").respond(json={
        "code": 1137, "message": "Layout model unavailable", "data": None,
    })
    results = processor.process_batch([str(pdf)])
    assert results[0]["status"] == "failed"
    assert "Layout model unavailable" in results[0]["error"]
    assert list((tmp_path / "output").rglob("*_train.json")) == []
