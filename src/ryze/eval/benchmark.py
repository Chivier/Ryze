"""Benchmark Runner for Model Evaluation"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Run standardized benchmarks for model evaluation"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.benchmarks_dir = self.config.get('benchmarks_dir', './benchmarks')

    def load_benchmark(self, benchmark_name: str) -> Dict[str, List[Dict[str, Any]]]:
        """Load an existing benchmark; never substitute synthetic evaluation data."""
        benchmark_path = os.path.join(self.benchmarks_dir, f"{benchmark_name}.json")
        with open(benchmark_path, 'r', encoding='utf-8') as f:
            return json.load(f)


    def prepare_prompts(self, benchmark_data: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Prepare prompts from benchmark data"""
        prompts = []

        for item in benchmark_data:
            instruction = item.get('instruction', '')
            input_text = item.get('input', '')

            if input_text:
                prompt = f"{instruction}\n\nInput: {input_text}\n\nResponse:"
            else:
                prompt = f"{instruction}\n\nResponse:"

            prompts.append({
                'id': item.get('id', ''),
                'prompt': prompt,
                'expected_output': item.get('expected_output', ''),
                'category': item.get('category', 'general'),
                'instruction': instruction,
                'input': input_text
            })

        return prompts

    def run_benchmark(self, benchmark_name: str, model_outputs: Dict[str, str]) -> Dict[str, Any]:
        """Run evaluation on a benchmark"""
        # Load benchmark
        benchmark_data = self.load_benchmark(benchmark_name)

        results = {
            'benchmark_name': benchmark_name,
            'timestamp': datetime.now().isoformat(),
            'results_by_split': {}
        }

        # Process each split (test, validation, etc.)
        for split_name, split_data in benchmark_data.items():
            split_results = []

            for item in split_data:
                item_id = item.get('id', '')
                expected = item.get('expected_output', '')
                model_output = model_outputs.get(item_id, '')

                result = {
                    'id': item_id,
                    'category': item.get('category', 'general'),
                    'expected_output': expected,
                    'model_output': model_output,
                    'instruction': item.get('instruction', ''),
                    'input': item.get('input', '')
                }

                split_results.append(result)

            results['results_by_split'][split_name] = split_results

        return results

    def get_available_benchmarks(self) -> List[str]:
        """List benchmark files without creating synthetic datasets."""
        return sorted(file.stem for file in Path(self.benchmarks_dir).glob("*.json"))

    def create_custom_benchmark(self, name: str, data: Dict[str, List[Dict[str, Any]]]):
        """Create a custom benchmark"""
        benchmark_path = os.path.join(self.benchmarks_dir, f"{name}.json")

        # Validate data structure
        required_fields = ['instruction', 'input', 'expected_output']
        for split_name, split_data in data.items():
            for item in split_data:
                for field in required_fields:
                    if field not in item:
                        raise ValueError(f"Missing required field '{field}' in item {item.get('id', 'unknown')}")

        # Save benchmark
        os.makedirs(self.benchmarks_dir, exist_ok=True)
        with open(benchmark_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Created custom benchmark: {name}")

        return benchmark_path
