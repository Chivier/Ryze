"""Main Gradio Application"""
import logging
import os
from typing import Any, Dict, Optional

import gradio as gr

from .components import DataTab, EvaluationTab, TrainingTab

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RyzeGradioApp:
    """Main Gradio application for Ryze pipeline"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        if self.config.get('cluster', {}).get('mode', 'local') != 'local':
            raise ValueError("Distributed UI execution requires an unavailable remote task transport")
        self.ui_config = self.config.get('ui', {})
        self.title = self.ui_config.get('title', 'Ryze-ACL Pipeline')
        self.theme = self.ui_config.get('theme', 'default')

        # Initialize tabs
        self.data_tab = DataTab(self.config.get('data_processing'))
        self.training_tab = TrainingTab(self.config.get('training'))
        self.evaluation_tab = EvaluationTab(self.config.get('evaluation'))

    def create_interface(self) -> gr.Blocks:
        """Create the main Gradio interface"""
        with gr.Blocks(title=self.title) as app:
            # Header
            gr.Markdown("""
            # 🚀 Ryze-ACL Pipeline

            A comprehensive pipeline for PDF OCR, dataset generation, model training (SFT + RL), and evaluation.

            ## Features:
            - 📄 **Data Processing**: Convert PDF to Markdown using OCR and generate SFT datasets
            - 🎯 **SFT Training**: Supervised Fine-Tuning for language models
            - 🔄 **RL Training**: Reinforcement Learning with PPO
            - 📊 **Evaluation**: Comprehensive model evaluation with multiple metrics
            """)

            # Create tabs
            with gr.Tabs():
                with gr.Tab("📄 Data Processing"):
                    self.data_tab.create_interface()

                with gr.Tab("🚂 Model Training"):
                    self.training_tab.create_interface()

                with gr.Tab("📊 Evaluation"):
                    self.evaluation_tab.create_interface()

                with gr.Tab("ℹ️ About"):
                    gr.Markdown("""
                    ## About Ryze-ACL

                    This pipeline integrates three main modules:

                    ### 1. Ryze Data Module
                    - **Input**: PDF files
                    - **Processing**: OXR service (`POST /parse/sync`) to Markdown and JSON
                    - **Output**: Markdown files and SFT datasets

                    ### 2. Ryze RL Module
                    - **SFT Training**: Fine-tune language models on generated datasets
                    - **RL Training**: Further optimize models using PPO algorithm
                    - **Dataset Generation**: Create RL datasets from SFT outputs

                    ### 3. Ryze Eval Module
                    - **Metrics**: BLEU, ROUGE, Exact Match, Diversity metrics
                    - **Benchmarks**: General QA, Summarization, Custom benchmarks
                    - **Comparison**: Compare multiple models side-by-side

                    ### Quick Start Guide

                    1. **Process PDFs**: Upload PDF files in the Data Processing tab
                    2. **Train SFT Model**: Use generated datasets to train an SFT model
                    3. **Generate RL Dataset**: Create RL training data from SFT model
                    4. **Train with RL**: Further optimize the model using RL
                    5. **Evaluate**: Test model performance on benchmarks

                    ### Requirements
                    - CUDA-capable GPU recommended for training
                    - A running OXR service for PDF processing (default `http://127.0.0.1:8000/v1`)
                    - Sufficient disk space for model checkpoints

                    ### Configuration
                    All outputs are saved in organized directories:
                    - `./output/` - OCR and dataset outputs
                    - `./sft_outputs/` - SFT training results
                    - `./rl_outputs/` - RL training results
                    - `./eval_outputs/` - Evaluation results
                    """)

                with gr.Tab("⚙️ Settings"):
                    gr.Markdown("## Pipeline Settings")
                    gr.Markdown("Set `CUDA_VISIBLE_DEVICES` and `HF_HOME` before starting the app to select GPUs and model cache.")

                    with gr.Row():
                        output_base = gr.Textbox(
                            label="Base Output Directory",
                            value=self.data_tab.config['output_base'],
                            info="Output directory for subsequent PDF processing"
                        )
                        log_level = gr.Dropdown(
                            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                            value="INFO",
                            label="Logging Level"
                        )

                    save_settings_btn = gr.Button("Apply Settings")
                    settings_status = gr.Textbox(label="Status", lines=2)

                    def save_settings(output_dir, log_lvl):
                        try:
                            # Update logging level
                            logging.getLogger().setLevel(getattr(logging, log_lvl))

                            # Create directories if they don't exist
                            os.makedirs(output_dir, exist_ok=True)

                            self.data_tab.config['output_base'] = output_dir
                            return "Settings applied to subsequent PDF processing."

                        except Exception as e:
                            return f"Failed to save settings: {str(e)}"

                    save_settings_btn.click(
                        fn=save_settings,
                        inputs=[output_base, log_level],
                        outputs=[settings_status]
                    )

            # Footer
            gr.Markdown("""
            ---
            **Ryze Pipeline** | Version 0.3.0 | [Powered by SoMark OXR](https://github.com/SoMarkAI/OXR)
            """)

        return app

    def launch(self, **kwargs):
        """Launch the Gradio app"""
        app = self.create_interface()

        # Default launch parameters
        launch_params = {
            'theme': self.theme,
            'server_name': '0.0.0.0',
            'server_port': 7860,
            'share': False,
            'inbrowser': True
        }
        server_config = self.ui_config.get('server', {})
        for key, value in server_config.items():
            launch_key = {'host': 'server_name', 'port': 'server_port'}.get(key, key)
            launch_params[launch_key] = value

        # Update with any provided parameters
        launch_params.update(kwargs)

        logger.info(f"Launching Ryze-ACL Pipeline on port {launch_params['server_port']}")
        app.launch(**launch_params)


def main():
    """Main entry point"""
    app = RyzeGradioApp()
    app.launch()


if __name__ == "__main__":
    main()
