"""SFT Dataset Generator for Ryze Data Module"""
from __future__ import annotations

import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..core.task import RyzeTask

logger = logging.getLogger(__name__)


class SFTDatasetGenerator:
    """Generate SFT (Supervised Fine-Tuning) dataset from markdown OCR results"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.instruction_templates = self.config.get('instruction_templates', self._get_default_templates())
        self.min_text_length = self.config.get('min_text_length', 50)
        self.max_text_length = self.config.get('max_text_length', 2048)
        if self.min_text_length < 1 or self.max_text_length < self.min_text_length:
            raise ValueError("Text lengths must satisfy 1 <= min_text_length <= max_text_length")
        if not self.instruction_templates:
            raise ValueError("At least one instruction template is required")

    def _get_default_templates(self) -> List[str]:
        """Default instruction templates"""
        return [
            "Please summarize the following text:",
            "Extract the key points from this document:",
            "What is the main topic of this text?",
            "Identify the important information in this passage:",
            "Provide a brief overview of the following content:",
            "List the main conclusions from this text:",
            "What are the key findings mentioned in this document?",
            "Summarize the following in your own words:",
            "Extract the most important facts from this text:",
            "What is the central message of this document?"
        ]

    def chunk_text(self, text: str, chunk_size: int = 1024) -> List[str]:
        """Bound chunks by characters, retaining Markdown and unspaced CJK text."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        chunks = []
        remaining = text.strip()
        while remaining:
            end = min(chunk_size, len(remaining))
            if end < len(remaining):
                # Prefer a natural boundary without producing tiny chunks.
                boundary = max(remaining.rfind("\n", end // 2, end), remaining.rfind(" ", end // 2, end))
                if boundary > 0:
                    end = boundary
            chunk = remaining[:end].strip()
            if len(chunk) >= self.min_text_length:
                chunks.append(chunk)
            remaining = remaining[end:].lstrip()
        return chunks

    def generate_qa_pairs(self, text: str) -> List[Dict[str, str]]:
        """Generate question-answer pairs from text"""
        qa_pairs = []
        chunks = self.chunk_text(text, self.max_text_length)

        for chunk in chunks:
            # Skip chunks that are too short
            if len(chunk) < self.min_text_length:
                continue

            # Generate instruction-response pairs
            instruction = random.choice(self.instruction_templates)

            # Rule-based extractive targets, not LLM-generated QA answers.
            response = self._generate_response(chunk, instruction)

            qa_pairs.append({
                "instruction": instruction,
                "input": chunk,
                "output": response
            })

        return qa_pairs

    def _generate_response(self, text: str, instruction: str) -> str:
        """Create an extractive target using sentence selection or truncation."""

        sentences = text.split('.')
        sentences = [s.strip() for s in sentences if s.strip()]

        if "summarize" in instruction.lower():
            # Take first and last sentences as summary
            if len(sentences) >= 2:
                return f"{sentences[0]}. {sentences[-1]}."
            else:
                return sentences[0] if sentences else text[:200]

        elif "key points" in instruction.lower() or "important information" in instruction.lower():
            # Extract first few sentences
            key_points = sentences[:3] if len(sentences) >= 3 else sentences
            return " ".join(key_points)

        elif "main topic" in instruction.lower():
            # Return first sentence as main topic
            return sentences[0] if sentences else text[:200]

        else:
            # Default: return a shortened version
            return text[:500] if len(text) > 500 else text

    def process_markdown_file(self, markdown_path: str) -> List[Dict[str, str]]:
        """Process a single markdown file to generate dataset"""
        with open(markdown_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # OXR Markdown carries formulas, code, tables, and identifiers. Removing
        # '*' or '_' corrupts their meaning; pass the content through unchanged.

        return self.generate_qa_pairs(content)

    def create_dataset(self, markdown_dir: str, output_path: str) -> Dict[str, Any]:
        """Create SFT dataset from all markdown files in directory"""
        all_qa_pairs = []
        processed_files = 0

        markdown_files = list(Path(markdown_dir).glob("*.md"))

        for md_file in markdown_files:
            logger.info(f"Processing markdown file: {md_file}")
            qa_pairs = self.process_markdown_file(str(md_file))
            all_qa_pairs.extend(qa_pairs)
            processed_files += 1

        if not all_qa_pairs:
            raise ValueError("No training samples generated from Markdown documents")

        # Split into train/validation sets
        random.shuffle(all_qa_pairs)
        split_idx = max(1, int(len(all_qa_pairs) * 0.9))
        train_data = all_qa_pairs[:split_idx]
        val_data = all_qa_pairs[split_idx:]

        # Save datasets
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        train_path = str(output.with_name(f"{output.stem}_train.json"))
        val_path = str(output.with_name(f"{output.stem}_val.json"))

        with open(train_path, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)

        with open(val_path, 'w', encoding='utf-8') as f:
            json.dump(val_data, f, ensure_ascii=False, indent=2)

        metadata = {
            'processed_files': processed_files,
            'total_qa_pairs': len(all_qa_pairs),
            'train_samples': len(train_data),
            'val_samples': len(val_data),
            'timestamp': datetime.now().isoformat(),
            'train_path': train_path,
            'val_path': val_path
        }

        # Save metadata
        metadata_path = str(output.with_name(f"{output.stem}_metadata.json"))
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        return metadata

    def as_task(self, markdown_dir: str = "", output_path: str = "") -> RyzeTask:
        """Create a RyzeTask wrapper for this generator."""
        from ..core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType

        generator = self

        class DatasetGenTask(RyzeTask):
            def __init__(self, markdown_dir: str, output_path: str):
                super().__init__(
                    task_type=TaskType.DATASET_GEN,
                    inputs={"markdown_dir": markdown_dir, "dataset_output_path": output_path},
                    name="Dataset Generation",
                )

            def resource_requirements(self) -> ResourceRequirement:
                return ResourceRequirement(gpu_count=0, memory_gb=1.0, estimated_duration_s=30)

            def validate_inputs(self) -> bool:
                return True  # Inputs may come from upstream task

            def execute(self, inputs: dict) -> TaskResult:
                md_dir = inputs.get("markdown_dir") or self.inputs["markdown_dir"]
                if not md_dir:
                    source = Path(inputs.get("output_path", ""))
                    md_dir = str(source.parent) if source.suffix == ".md" else str(source)
                out = inputs.get("dataset_output_path") or self.inputs["dataset_output_path"]
                if not out:
                    out = str(Path(md_dir).parent / "dataset" / "dataset.json")
                metadata = generator.create_dataset(md_dir, out)
                return TaskResult(
                    status=TaskStatus.COMPLETED,
                    output={
                        **metadata,
                        "val_path": metadata["val_path"] if metadata["val_samples"] else None,
                    },
                    artifacts=[metadata.get("train_path", ""), metadata.get("val_path", "")],
                )

        return DatasetGenTask(markdown_dir, output_path)
