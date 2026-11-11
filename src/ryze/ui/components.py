"""Gradio UI Components"""
import logging
import os
from datetime import datetime

import gradio as gr

from ..config import RyzeConfig
from ..data import RyzeDataProcessor
from ..eval import RyzeEvaluator
from ..rl import RyzeRLTrainer, RyzeSFTTrainer

logger = logging.getLogger(__name__)


def _file_path(value):
    """Normalize Gradio filepath strings, FileData and legacy upload objects."""
    if isinstance(value, (str, os.PathLike)):
        return os.fspath(value)
    if isinstance(value, dict):
        path = value.get('path') or value.get('name')
    else:
        path = getattr(value, 'path', None) or getattr(value, 'name', None)
    if not path:
        raise ValueError("Uploaded file has no local path")
    return os.fspath(path)


class DataTab:
    """Data processing tab component"""

    def __init__(self, config=None):
        self.config = RyzeConfig().data_processing.model_dump()
        for key, value in (config or {}).items():
            if key in ('ocr', 'dataset'):
                self.config[key].update(value)
            else:
                self.config[key] = value
        self.processor = None

    def create_interface(self) -> gr.Column:
        """Create the data processing interface"""
        with gr.Column():
            gr.Markdown("## 📄 PDF Processing & Dataset Generation")
            gr.Markdown("Powered by [SoMark OXR](https://github.com/SoMarkAI/OXR).")

            with gr.Row():
                pdf_input = gr.File(
                    label="Upload PDF File",
                    file_types=[".pdf"],
                    type="filepath"
                )
                batch_input = gr.File(
                    label="Upload Multiple PDFs (Batch)",
                    file_types=[".pdf"],
                    file_count="multiple",
                    type="filepath"
                )

            with gr.Row():
                ocr_base_url = gr.Textbox(
                    value=self.config['ocr']['base_url'],
                    label="OXR Service URL"
                )
                ocr_api_key = gr.Textbox(
                    value=self.config['ocr']['api_key'],
                    label="OXR API Key",
                    type="password"
                )
                ocr_timeout = gr.Number(
                    value=self.config['ocr']['timeout'],
                    label="OXR Timeout (seconds)",
                    minimum=0.1
                )

            process_btn = gr.Button("🚀 Process PDF(s)", variant="primary")

            with gr.Row():
                ocr_output = gr.Textbox(
                    label="OCR Output (Markdown)",
                    lines=10,
                    max_lines=20
                )
                dataset_output = gr.JSON(
                    label="Generated Dataset Info"
                )

            status_output = gr.Textbox(label="Processing Status", lines=3)

            # Define processing function
            def process_pdfs(single_pdf, batch_pdfs, base_url, api_key, timeout):
                try:
                    uploads = batch_pdfs or ([single_pdf] if single_pdf else [])
                    if not uploads:
                        return "", {}, "Error: No PDF file(s) provided"
                    if not isinstance(uploads, (list, tuple)):
                        uploads = [uploads]
                    pdf_paths = [_file_path(upload) for upload in uploads]
                    config = {
                        **self.config,
                        'ocr': {
                            'base_url': base_url,
                            'api_key': api_key,
                            'timeout': timeout
                        }
                    }
                    processor = RyzeDataProcessor(config)
                    self.processor = processor
                    if batch_pdfs:
                        results = processor.process_batch(pdf_paths)
                    else:
                        results = [processor.process_single_pdf(pdf_paths[0])]
                    if not results:
                        return "", {}, "Processing failed: No results returned"

                    successful = []
                    errors = []
                    for index, result in enumerate(results):
                        name = os.path.basename(result.get('pdf_path') or pdf_paths[index])
                        if result.get('status') != 'success':
                            details = result.get('details') or {}
                            error = details.get('error') or result.get('error', 'Unknown error')
                            errors.append(f"{name}: {error}")
                        elif result.get('dataset_result', {}).get('train_samples') == 0:
                            errors.append(f"{name}: No training samples generated")
                        else:
                            successful.append(result)

                    dataset_info = {
                        'processed_files': len(results),
                        'successful_files': len(successful),
                        'failed_files': len(errors),
                        'results': results
                    }
                    if errors:
                        status = (
                            f"Processing failed for {len(errors)} of {len(results)} PDF file(s); "
                            f"{len(successful)} succeeded.\n" + "\n".join(errors)
                        )
                    else:
                        status = f"Successfully processed {len(successful)} PDF file(s)"
                    if not successful:
                        return "", dataset_info, status

                    first_result = successful[0]
                    dataset_info['output_directory'] = first_result['output_dir']
                    dataset_info['dataset_stats'] = first_result['dataset_result']
                    with open(first_result['ocr_result']['output_path'], 'r', encoding='utf-8') as f:
                        ocr_text = f.read(5000)
                    return ocr_text, dataset_info, status

                except Exception as e:
                    logger.error(f"Processing failed: {str(e)}")
                    return "", {}, f"Error: {str(e)}"

            # Connect the processing function
            process_btn.click(
                fn=process_pdfs,
                inputs=[pdf_input, batch_input, ocr_base_url, ocr_api_key, ocr_timeout],
                outputs=[ocr_output, dataset_output, status_output]
            )

        return gr.Column()


class TrainingTab:
    """Training tab component"""

    def __init__(self, config=None):
        self.sft_config = dict((config or {}).get('sft', {}))
        self.rl_config = dict((config or {}).get('rl', {}))
        self.sft_trainer = None
        self.rl_trainer = None

    def create_interface(self) -> gr.Column:
        """Create the training interface"""
        with gr.Column():
            gr.Markdown("## 🚂 Model Training")

            with gr.Tab("SFT Training"):
                with gr.Row():
                    sft_train_data = gr.Textbox(
                        label="Training Data Path",
                        placeholder="Path to training JSON file"
                    )
                    sft_val_data = gr.Textbox(
                        label="Validation Data Path (Optional)",
                        placeholder="Path to validation JSON file"
                    )

                with gr.Row():
                    sft_model_name = gr.Dropdown(
                        choices=[
                            "microsoft/phi-2",
                            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                            "facebook/opt-125m",
                            "custom"
                        ],
                        value=self.sft_config.get('model_name', 'microsoft/phi-2'),
                        label="Base Model",
                        allow_custom_value=True,
                    )
                    custom_model_path = gr.Textbox(
                        label="Custom Model Path",
                        placeholder="Path to custom model",
                        visible=False
                    )

                with gr.Row():
                    sft_epochs = gr.Slider(1, 10, value=self.sft_config.get('num_epochs', 3), step=1, label="Epochs")
                    sft_batch_size = gr.Slider(1, 32, value=self.sft_config.get('batch_size', 8), step=1, label="Batch Size")
                    sft_lr = gr.Number(value=self.sft_config.get('learning_rate', 5e-5), label="Learning Rate")

                sft_train_btn = gr.Button("🎯 Start SFT Training", variant="primary")

                sft_output = gr.Textbox(label="SFT Training Results", lines=10)
                sft_model_path_output = gr.Textbox(label="Trained Model Path")

                # RL dataset generation
                gr.Markdown("### Generate RL Dataset from SFT Model")
                with gr.Row():
                    rl_gen_model_path = gr.Textbox(
                        label="SFT Model Path",
                        placeholder="Path to trained SFT model"
                    )
                    rl_gen_input_data = gr.Textbox(
                        label="Input Data Path",
                        placeholder="Path to input JSON file"
                    )

                rl_gen_btn = gr.Button("🔄 Generate RL Dataset")
                rl_gen_output = gr.Textbox(label="RL Dataset Generation Results", lines=5)

            with gr.Tab("RL Training"):
                with gr.Row():
                    rl_model_path = gr.Textbox(
                        label="SFT Model Path",
                        placeholder="Path to SFT model for RL training"
                    )
                    rl_data_path = gr.Textbox(
                        label="RL Dataset Path",
                        placeholder="Path to RL training data"
                    )

                with gr.Row():
                    rl_epochs = gr.Slider(1, 10, value=self.rl_config.get('num_epochs', 3), step=1, label="Epochs")
                    rl_batch_size = gr.Slider(1, 16, value=self.rl_config.get('batch_size', 4), step=1, label="Batch Size")
                    rl_lr = gr.Number(value=self.rl_config.get('learning_rate', 1e-5), label="Learning Rate")

                with gr.Row():
                    ppo_epochs = gr.Slider(1, 10, value=self.rl_config.get('ppo_epochs', 4), step=1, label="PPO Epochs")
                    clip_ratio = gr.Number(value=self.rl_config.get('clip_ratio', 0.2), label="Clip Ratio")

                rl_train_btn = gr.Button("🚀 Start RL Training", variant="primary")
                rl_output = gr.Textbox(label="RL Training Results", lines=10)
                rl_model_path_output = gr.Textbox(label="RL Model Path")

            # Define training functions
            def toggle_custom_model(model_name):
                return gr.update(visible=(model_name == "custom"))

            def train_sft(train_path, val_path, model_name, custom_path, epochs, batch_size, lr):
                try:
                    model_to_use = custom_path if model_name == "custom" else model_name

                    config = {
                        **self.sft_config,
                        'model_name': model_to_use,
                        'num_epochs': epochs,
                        'batch_size': batch_size,
                        'learning_rate': lr
                    }

                    self.sft_trainer = RyzeSFTTrainer(config)
                    results = self.sft_trainer.train(train_path, val_path or None)

                    output_text = f"""SFT Training Completed!

Model: {model_to_use}
Training Loss: {results['training_loss']:.4f}
Total Steps: {results['training_steps']}
Output Directory: {results['run_output_dir']}
Model Saved At: {results['model_save_path']}
"""
                    return output_text, results['model_save_path']

                except Exception as e:
                    logger.error(f"SFT training failed: {str(e)}")
                    return f"Training failed: {str(e)}", ""

            def generate_rl_dataset(sft_model, input_data):
                try:
                    if not self.sft_trainer:
                        self.sft_trainer = RyzeSFTTrainer(self.sft_config)

                    output_path = f"./rl_datasets/rl_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    results = self.sft_trainer.generate_rl_dataset(sft_model, input_data, output_path)
                    if not results.get('num_samples'):
                        return "Generation failed: No samples generated"

                    return f"Generated {results['num_samples']} samples\nSaved to: {results['output_path']}"

                except Exception as e:
                    logger.error(f"RL dataset generation failed: {str(e)}")
                    return f"Generation failed: {str(e)}"

            def train_rl(model_path, data_path, epochs, batch_size, lr, ppo_epochs_val, clip_ratio_val):
                try:
                    config = {
                        **self.rl_config,
                        'num_epochs': epochs,
                        'batch_size': batch_size,
                        'learning_rate': lr,
                        'ppo_epochs': ppo_epochs_val,
                        'clip_ratio': clip_ratio_val
                    }

                    self.rl_trainer = RyzeRLTrainer(config)
                    results = self.rl_trainer.train(model_path, data_path)

                    # Format training stats
                    final_stats = results['training_stats'][-1] if results['training_stats'] else {}
                    output_text = f"""RL Training Completed!

Final Loss: {final_stats.get('avg_loss', 0):.4f}
Final Reward: {final_stats.get('avg_reward', 0):.4f}
Output Directory: {results['run_output_dir']}
Model Saved At: {results['final_model_path']}
"""
                    return output_text, results['final_model_path']

                except Exception as e:
                    logger.error(f"RL training failed: {str(e)}")
                    return f"Training failed: {str(e)}", ""

            # Connect functions
            sft_model_name.change(
                fn=toggle_custom_model,
                inputs=[sft_model_name],
                outputs=[custom_model_path]
            )

            sft_train_btn.click(
                fn=train_sft,
                inputs=[
                    sft_train_data, sft_val_data, sft_model_name,
                    custom_model_path, sft_epochs, sft_batch_size, sft_lr
                ],
                outputs=[sft_output, sft_model_path_output]
            )

            rl_gen_btn.click(
                fn=generate_rl_dataset,
                inputs=[rl_gen_model_path, rl_gen_input_data],
                outputs=[rl_gen_output]
            )

            rl_train_btn.click(
                fn=train_rl,
                inputs=[
                    rl_model_path, rl_data_path, rl_epochs,
                    rl_batch_size, rl_lr, ppo_epochs, clip_ratio
                ],
                outputs=[rl_output, rl_model_path_output]
            )

        return gr.Column()


class EvaluationTab:
    """Evaluation tab component"""

    def __init__(self, config=None):
        self.config = dict(config or {})
        self.evaluator = None

    def create_interface(self) -> gr.Column:
        """Create the evaluation interface"""
        with gr.Column():
            gr.Markdown("## 📊 Model Evaluation")

            with gr.Tab("Single Model Evaluation"):
                with gr.Row():
                    eval_model_path = gr.Textbox(
                        label="Model Path",
                        placeholder="Path to model to evaluate"
                    )
                    benchmark_name = gr.Dropdown(
                        choices=["general_qa", "summarization", "custom"],
                        value="general_qa",
                        label="Benchmark"
                    )

                with gr.Row():
                    temperature = gr.Slider(0, 1, value=self.config.get('temperature', 0.7), step=0.1, label="Temperature")
                    do_sample = gr.Checkbox(value=self.config.get('do_sample', False), label="Do Sample")
                    max_tokens = gr.Number(value=self.config.get('max_new_tokens', 256), minimum=1, precision=0, label="Max New Tokens")

                eval_btn = gr.Button("📈 Evaluate Model", variant="primary")

                with gr.Row():
                    metrics_output = gr.JSON(label="Evaluation Metrics")
                    sample_outputs = gr.Dataframe(
                        label="Sample Outputs",
                        headers=["Instruction", "Expected", "Generated"]
                    )

                eval_status = gr.Textbox(label="Evaluation Status", lines=3)

            with gr.Tab("Model Comparison"):
                models_input = gr.Textbox(
                    label="Model Paths (one per line)",
                    lines=4,
                    placeholder="Path to model 1\nPath to model 2\n..."
                )
                comp_benchmark = gr.Dropdown(
                    choices=["general_qa", "summarization", "custom"],
                    value="general_qa",
                    label="Benchmark for Comparison"
                )

                compare_btn = gr.Button("🔍 Compare Models", variant="primary")
                comparison_output = gr.Dataframe(
                    label="Comparison Results",
                    headers=["Model", "BLEU", "ROUGE-1", "ROUGE-L", "Exact Match"]
                )
                comparison_status = gr.Textbox(label="Comparison Status")

            # Define evaluation functions
            def evaluate_single_model(model_path, benchmark, temp, sample, max_tok):
                try:
                    config = {
                        **self.config,
                        'temperature': temp,
                        'do_sample': sample,
                        'max_new_tokens': max_tok
                    }

                    self.evaluator = RyzeEvaluator(config)
                    results = self.evaluator.evaluate_model(model_path, benchmark)

                    # Extract metrics
                    test_results = results['results_by_split'].get('test')
                    if not test_results or not test_results.get('num_examples'):
                        return {}, [], "Evaluation failed: No test examples available"
                    metrics = test_results.get('metrics', {})

                    # Prepare sample outputs
                    samples = []
                    detailed_results = test_results.get('detailed_results', [])[:5]
                    for res in detailed_results:
                        samples.append([
                            res['instruction'][:50] + "...",
                            res['expected_output'][:100] + "...",
                            res['model_output'][:100] + "..."
                        ])

                    status = f"Evaluation completed for {os.path.basename(model_path)}"

                    return metrics, samples, status

                except Exception as e:
                    logger.error(f"Evaluation failed: {str(e)}")
                    return {}, [], f"Evaluation failed: {str(e)}"

            def compare_models(model_paths_text, benchmark):
                try:
                    model_paths = [p.strip() for p in model_paths_text.split('\n') if p.strip()]

                    if len(model_paths) < 2:
                        return [], "Please provide at least 2 model paths for comparison"

                    if not self.evaluator:
                        self.evaluator = RyzeEvaluator(self.config)

                    comparison_results = self.evaluator.compare_models(model_paths, benchmark)

                    # Format results for dataframe
                    comparison_data = []
                    for model_name, model_results in comparison_results['models'].items():
                        test_metrics = model_results['results_by_split']['test']['metrics']
                        row = [
                            model_name,
                            f"{test_metrics.get('bleu', 0):.4f}",
                            f"{test_metrics.get('rouge-1', 0):.4f}",
                            f"{test_metrics.get('rouge-l', 0):.4f}",
                            f"{test_metrics.get('exact_match', 0):.4f}"
                        ]
                        comparison_data.append(row)

                    return comparison_data, "Model comparison completed"

                except Exception as e:
                    logger.error(f"Model comparison failed: {str(e)}")
                    return [], f"Comparison failed: {str(e)}"

            # Connect functions
            eval_btn.click(
                fn=evaluate_single_model,
                inputs=[eval_model_path, benchmark_name, temperature, do_sample, max_tokens],
                outputs=[metrics_output, sample_outputs, eval_status]
            )

            compare_btn.click(
                fn=compare_models,
                inputs=[models_input, comp_benchmark],
                outputs=[comparison_output, comparison_status]
            )

        return gr.Column()
