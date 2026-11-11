"""PDF parsing through an independently deployed OXR document service."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import httpx

from ..config import OCRConfig

if TYPE_CHECKING:
    from ..core.task import RyzeTask

logger = logging.getLogger(__name__)


class PDFOCRProcessor:
    """Upload PDFs to OXR and preserve its Markdown and structured layout output."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = OCRConfig.model_validate(config or {})

    def process_pdf(self, pdf_path: str, output_dir: str) -> Dict[str, Any]:
        """Parse a PDF; transport, API, and invalid-output failures propagate."""
        pdf = Path(pdf_path)
        if not pdf.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf}")

        logger.info("Parsing PDF with OXR: %s", pdf)
        # OXR requires repeated output_formats form fields, not a JSON body.
        # Do not follow redirects: the upload may contain private documents.
        with httpx.Client(timeout=self.config.timeout, follow_redirects=False) as client:
            with pdf.open("rb") as source:
                response = client.post(
                    f"{self.config.base_url.rstrip('/')}/parse/sync",
                    data={
                        "api_key": self.config.api_key,
                        "output_formats": ["markdown", "json"],
                        "element_formats": json.dumps({"image": "none", "table": "markdown"}),
                    },
                    files={"file": (pdf.name, source, "application/pdf")},
                )
            response.raise_for_status()
            payload = response.json()

        if not isinstance(payload, dict) or payload.get("code") != 0:
            message = payload.get("message", "Invalid response") if isinstance(payload, dict) else "Invalid response"
            raise RuntimeError(f"OXR parsing failed: {message}")
        data = payload.get("data")
        if not isinstance(data, dict) or data.get("error"):
            raise RuntimeError(f"OXR parsing failed: {data.get('error') if isinstance(data, dict) else 'Missing data'}")
        result = data.get("result")
        outputs = result.get("outputs") if isinstance(result, dict) else None
        if not isinstance(outputs, dict):
            raise ValueError("OXR response is missing result.outputs")
        markdown = outputs.get("markdown")
        document = outputs.get("json")
        if not isinstance(markdown, str) or not markdown.strip():
            raise ValueError("OXR returned no Markdown content")
        if not isinstance(document, dict) or not isinstance(document.get("pages"), list):
            raise ValueError("OXR response is missing JSON layout pages")

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        markdown_path = directory / f"{pdf.stem}.md"
        json_path = directory / f"{pdf.stem}.json"
        markdown_path.write_text(markdown, encoding="utf-8")
        json_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "pdf_path": str(pdf),
            "output_path": str(markdown_path),
            "markdown_dir": str(directory),
            "json_path": str(json_path),
            "page_count": len(document["pages"]),
            "metadata": data.get("metadata", {}),
            "warnings": payload.get("warnings", []),
            "status": "success",
        }

    def as_task(self, pdf_path: str = "", output_dir: str = "./output/markdown") -> RyzeTask:
        """Create a RyzeTask wrapper for this processor."""
        from ..core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType

        processor = self

        class OCRTask(RyzeTask):
            def __init__(self, pdf_path: str, output_dir: str):
                super().__init__(
                    task_type=TaskType.OCR,
                    inputs={"pdf_path": pdf_path, "output_dir": output_dir},
                    name=f"OXR: {Path(pdf_path).name}" if pdf_path else "OXR Parsing",
                )

            def resource_requirements(self) -> ResourceRequirement:
                return ResourceRequirement(gpu_count=0, memory_gb=2.0, estimated_duration_s=60)

            def validate_inputs(self) -> bool:
                p = self.inputs.get("pdf_path", "")
                return bool(p)

            def execute(self, inputs: dict) -> TaskResult:
                pdf = inputs.get("pdf_path", self.inputs.get("pdf_path", ""))
                out = inputs.get("output_dir", self.inputs.get("output_dir", "./output/markdown"))
                result = processor.process_pdf(pdf, out)
                if result.get("status") == "success":
                    return TaskResult(
                        status=TaskStatus.COMPLETED,
                        output=result,
                        artifacts=[result["output_path"], result["json_path"]],
                    )
                return TaskResult(status=TaskStatus.FAILED, error="OCR processing failed", output=result)

        return OCRTask(pdf_path, output_dir)
