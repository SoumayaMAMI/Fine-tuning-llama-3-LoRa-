# Recipe Lab Gradio demo

This folder contains both a static HTML/CSS preview and a Gradio app connected to the repository's base model and LoRA adapter.

## Start the app after installation

Open **Anaconda Prompt** each time you want to run the app, then enter:

```powershell
conda activate recipe-lab
cd /d C:\Users\ELITEBOOK\Documents\GitHub\Fine-tuning-llama-3-LoRa-
python .\gradio-demo-template\app.py
```

Open the local URL printed by Gradio (normally `http://127.0.0.1:7860`). Stop the app with `Ctrl+C`.

The commands above assume the `recipe-lab` environment and packages have already been installed. For a first-time setup, run these once in **Anaconda Prompt**:

```powershell
conda create -n recipe-lab python=3.11 -y
conda activate recipe-lab
cd /d C:\Users\ELITEBOOK\Documents\GitHub\Fine-tuning-llama-3-LoRa-
python -m pip install -r .\gradio-demo-template\requirements.txt
```

## Run from Google Colab

In Colab, select a GPU runtime, then clone or update the repository and install dependencies. Launch with sharing enabled so Colab prints a browser-accessible Gradio URL:

```python
%cd /content/Fine-tuning-llama-3-LoRa-
!git pull origin main
!pip install -r gradio-demo-template/requirements.txt
!GRADIO_SHARE=1 python gradio-demo-template/app.py
```

Open the `https://....gradio.live` URL printed in the output, not the `127.0.0.1` URL. The share link is temporary and anyone who has it can access the running demo; stop the Colab cell when finished.

The app loads `unsloth/Llama-3.2-3B-Instruct` and lets you choose between two prompt/adapter styles:

- **Title + ingredients (v1):** uses the existing adapter at `lora_adapters/recipe-lora-3b-instruct` and requires an ingredient list.
- **Title only (v2):** uses the separately trained adapter at `lora_adapters/recipe-lora-3b-instruct-v2-title-only`; it becomes available only after `LoRA_training_title_only.ipynb` has been run and the adapter published.

The base and selected LoRA answers use the same formatted prompt. Model loading is deferred until the first comparison. After publishing v2, pull the updated repository and restart the app.

The interface includes a clear/reset button, generation status, and a feedback section that saves the selected preference and optional comment to `gradio_feedback.csv` in the project root. Keep this file out of the demo's public adapter folder if it contains comments you do not want to publish.

The Llama checkpoint may require accepting its Hugging Face terms. If Hugging Face asks you to authenticate, sign in with `hf auth login` or set an `HF_TOKEN` environment variable in your terminal before launching the app. Do not put access tokens in this folder or commit them.

A CUDA-capable GPU is recommended. Without one, the app uses CPU and generation can be very slow; available memory must also be sufficient to load the 3B model. The adapter is loaded from the local repository, so keep the `lora_adapters` folder in place.

## Interface features

- Two selectable training-style cards; the ingredients box hides itself in title-only (v2) mode.
- One-click quick picks, a **Surprise me** button, **Enter** in the title box to compare, and **Start over** to reset everything.
- Side-by-side result cards with word / ingredient / step counts, **Copy this answer** buttons, and **Download comparison (.md)**.
- One-tap voting plus optional comment (still saved to `gradio_feedback.csv`).
- Responsive layout for tablets and phones.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Gradio app: model code, event handlers and page layout |
| `gradio_theme.css` | All visual styling (colours, cards, buttons, responsive rules). Edit the tokens in section 1 to re-theme the app |
| `index.html`, `styles.css`, `app.js` | Static preview that reuses `gradio_theme.css` and simulates the flow with sample answers |

Keep `gradio_theme.css` in the same folder as `app.py`; the app reads it at start-up.

## Static preview

Open `index.html` in a browser to try the design without a model. It is not connected to model inference; run `app.py` for the working Gradio interface.
