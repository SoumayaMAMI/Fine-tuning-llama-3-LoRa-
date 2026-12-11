# Fine-tuning Llama 3.2 with LoRA

This project fine-tunes `unsloth/Llama-3.2-3B-Instruct` on recipe data, then compares the base model with its LoRA adapters. It includes notebooks for data preparation, LoRA/QLoRA training, evaluation, and a Gradio demo.

## Requirements

- **Google Colab with a GPU T4 runtime** for LoRA/QLoRA training.
- **Internet access** to install notebook dependencies and download the base model.
- **Hugging Face access** to `unsloth/Llama-3.2-3B-Instruct`. Accept the model terms and authenticate if Hugging Face requests it.
- **A GitHub token only for training workflows that publish checkpoints or adapters.** It needs repository Contents read/write access. Enter it when prompted; never put the token in a notebook, README, or commit.
- **For local Gradio use:** Python 3.11 is recommended, along with the packages in [`gradio-demo-template/requirements.txt`](gradio-demo-template/requirements.txt). A CUDA GPU is recommended for inference; CPU mode may be very slow.

Install the shared notebook dependencies in a Colab GPU runtime with `!pip install -r requirements.txt`. Some notebooks also install task-specific packages in their own setup cells. The root requirements file is for the notebook workflows, not for local Windows installation; it leaves PyTorch to Colab so its CUDA-enabled build is preserved. The Gradio app has a separate [`requirements.txt`](gradio-demo-template/requirements.txt). Run the notebooks in Colab, preferably in a fresh runtime for each training run. Training requires a CUDA GPU; data preparation does not. Keep the existing `dataset_splits/` and `lora_adapters/` folders if you want to use the published data and adapters without generating them again.

## Workflow

1. Run [`Data_preparation.ipynb`](Data_preparation.ipynb) only when creating or updating the cleaned data and reproducible train/validation/test splits.
2. Run [`LoRA_training.ipynb`](LoRA_training.ipynb) in a fresh GPU runtime to train the title-and-ingredients adapter (v1).
3. Optionally run [`LoRA_training_title_only.ipynb`](LoRA_training_title_only.ipynb) in a fresh GPU runtime to train the title-only adapter (v2).
4. Use [`Recipe_LoRA_Evaluation.ipynb`](Recipe_LoRA_Evaluation.ipynb) or [`Recipe_LoRA_Evaluation_v1_v2.ipynb`](Recipe_LoRA_Evaluation_v1_v2.ipynb) to compare the base model and adapters. The QLoRA notebooks provide a separate QLoRA experiment.

The evaluation and training notebooks are independent workflows; the optional baseline notebooks [`Model_loading.ipynb`](Model_loading.ipynb) and [`lora_implementation.ipynb`](lora_implementation.ipynb) are not prerequisites for training.

## Run the Gradio app locally

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\gradio-demo-template\requirements.txt
.\.venv\Scripts\python.exe .\gradio-demo-template\app.py
```

Open the local URL printed by Gradio, normally `http://127.0.0.1:7860`. Stop the app with `Ctrl+C`. The v2 option is available only if its adapter has been trained and is present in `lora_adapters/`. To run the demo in Colab and receive a share URL, use [`gradio-demo-template/demo.ipynb`](gradio-demo-template/demo.ipynb); the URL is temporary and works only while the app is running.

