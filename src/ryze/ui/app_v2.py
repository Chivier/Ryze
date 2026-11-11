"""Main Gradio Application with LoRA Support"""
import logging
import os
from typing import Any, Dict, Optional

import gradio as gr

from .components_v2 import DataTabV2, EvaluationTabV2, TrainingTabV2

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RyzeGradioAppV2:
    """Main Gradio application for Ryze pipeline with LoRA support"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        if self.config.get('cluster', {}).get('mode', 'local') != 'local':
            raise ValueError("Distributed UI execution requires an unavailable remote task transport")
        self.ui_config = self.config.get('ui', {})
        self.title = self.ui_config.get('title', 'Ryze-ACL Pipeline v2')
        self.theme = self.ui_config.get('theme', 'default')

        # Initialize tabs
        self.data_tab = DataTabV2(self.config.get('data_processing'))
        self.training_tab = TrainingTabV2(self.config.get('training'))
        self.evaluation_tab = EvaluationTabV2(self.config.get('evaluation'))

    def create_interface(self) -> gr.Blocks:
        """Create the main Gradio interface"""
        with gr.Blocks(title=self.title) as app:
            # Header
            gr.Markdown("""
            # 🚀 Ryze-ACL Pipeline v2

            A comprehensive pipeline for PDF OCR, dataset generation, and two-stage LoRA training (SFT + GRPO).

            ## 🔥 New Features:
            - **LoRA Training**: Efficient parameter-efficient fine-tuning
            - **GRPO**: Group Relative Policy Optimization for better performance
            - **Stage-wise Merging**: SFT and GRPO LoRA adapters are merged sequentially
            - **Quantization Support**: 4-bit and 8-bit training for reduced memory usage

            ## 📚 Training Workflow:
            1. **Data Processing**: PDF → OCR → Markdown → SFT Dataset
            2. **Stage 1 - SFT LoRA**: Supervised fine-tuning with LoRA → Merge to base
            3. **Stage 2 - GRPO LoRA**: Policy optimization on merged model → Final merge
            4. **Evaluation**: Test the final model on benchmarks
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
                    ## About Ryze-ACL v2

                    This updated pipeline implements a two-stage training approach with LoRA:
                    PDF parsing uses the OXR service (`POST /parse/sync`) to produce Markdown and JSON.
                    Configure the service URL, API key and request timeout in the Data Processing tab.


                    ### 🎯 Stage 1: SFT LoRA Training
                    - **Purpose**: Initial supervised fine-tuning on your dataset
                    - **Method**: LoRA (Low-Rank Adaptation) for efficient training
                    - **Output**: LoRA adapter + optional merged model

                    ### 🚀 Stage 2: GRPO Training
                    - **Purpose**: Further optimization using group-relative rewards
                    - **Method**: GRPO with LoRA on the SFT-merged model
                    - **Output**: Final LoRA adapter + merged model

                    ### 🔧 Key Features

                    #### LoRA Configuration
                    - **r**: Rank of adaptation (higher = more parameters)
                    - **alpha**: Scaling factor for LoRA
                    - **dropout**: Regularization for LoRA layers

                    #### GRPO Settings
                    - **Samples per Prompt**: Generate multiple responses for comparison
                    - **Temperature**: Control randomness in generation
                    - **KL Coefficient**: Balance between improvement and staying close to SFT

                    ### 📊 Memory Optimization
                    - **4-bit Quantization**: ~4x memory reduction
                    - **8-bit Quantization**: ~2x memory reduction
                    - **Gradient Checkpointing**: Trade computation for memory

                    ### 🔄 Merging Strategy
                    1. Train SFT LoRA on base model
                    2. Merge SFT LoRA → Create SFT-merged model
                    3. Train GRPO LoRA on SFT-merged model
                    4. Merge GRPO LoRA → Create final model

                    ### 📁 Output Structure
                    ```
                    sft_lora_outputs/
                    ├── sft_lora_<timestamp>/
                    │   ├── lora_adapter/     # LoRA weights
                    │   ├── merged_model/     # Merged model (optional)
                    │   └── training_results.json

                    grpo_outputs/
                    ├── grpo_lora_<timestamp>/
                    │   ├── final_lora_adapter/
                    │   ├── merged_model/     # Final model
                    │   ├── value_head.pt     # Value network
                    │   └── training_results.json
                    ```

                    ### 🎓 Recommended Settings

                    **For Small Models (< 3B params):**
                    - SFT LoRA: r=16, alpha=32
                    - GRPO LoRA: r=8, alpha=16
                    - No quantization needed

                    **For Medium Models (3B-7B params):**
                    - SFT LoRA: r=32, alpha=64
                    - GRPO LoRA: r=16, alpha=32
                    - Consider 8-bit quantization

                    **For Large Models (> 7B params):**
                    - SFT LoRA: r=64, alpha=128
                    - GRPO LoRA: r=32, alpha=64
                    - Use 4-bit quantization
                    """)

                with gr.Tab("⚙️ Settings"):
                    gr.Markdown("## Pipeline Settings")
                    gr.Markdown("Set `CUDA_VISIBLE_DEVICES` and `HF_HOME` before starting the app to select GPUs and model cache. LoRA training uses PEFT.")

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
            **Ryze Pipeline v2** | Version 0.3.0 | [Powered by SoMark OXR](https://github.com/SoMarkAI/OXR)

            Built with ❤️ using Hugging Face Transformers, PEFT, and Gradio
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

        logger.info(f"Launching Ryze-ACL Pipeline v2 on port {launch_params['server_port']}")
        app.launch(**launch_params)


def main():
    """Main entry point"""
    app = RyzeGradioAppV2()
    app.launch()


if __name__ == "__main__":
    main()
