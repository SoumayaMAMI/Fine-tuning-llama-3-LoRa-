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

For a separate **Start app** and **Stop app** control, use the matching cells in `demo.ipynb`. The direct command above runs in the foreground; in that case, stop it with **Runtime → Interrupt execution** in Colab.

The app loads `unsloth/Llama-3.2-3B-Instruct` and lets you choose between two prompt/adapter styles:

- **Title + ingredients (v1):** uses the existing adapter at `lora_adapters/recipe-lora-3b-instruct` and requires an ingredient list.
- **Title only (v2):** uses the separately trained adapter at `lora_adapters/recipe-lora-3b-instruct-v2-title-only`; it becomes available only after `LoRA_training_title_only.ipynb` has been run and the adapter published.

The base and selected LoRA answers use the same formatted prompt. Model loading is deferred until the first comparison. After publishing v2, pull the updated repository and restart the app.

The interface includes a clear/reset button, generation status, and a feedback section that saves the selected preference and optional comment to `gradio_feedback.csv` in the project root. Keep this file out of the demo's public adapter folder if it contains comments you do not want to publish.

The Llama checkpoint may require accepting its Hugging Face terms. If Hugging Face asks you to authenticate, sign in with `hf auth login` or set an `HF_TOKEN` environment variable in your terminal before launching the app. Do not put access tokens in this folder or commit them.

A CUDA-capable GPU is recommended. Without one, the app uses CPU and generation can be very slow; available memory must also be sufficient to load the 3B model. The adapter is loaded from the local repository, so keep the `lora_adapters` folder in place.

## Interface features

- Three selectable training styles: title plus ingredients (LoRA v1), title only (LoRA v2), and title plus ingredients (QLoRA). The ingredients box hides itself in title-only (v2) mode.
- Quick-pick recipes, a **Surprise me** button, **Enter** in the title box to compare, and **Start over** to reset everything.
- The **Design 2 Cookbook** layout: editorial hero, full-width sections with red headings, rounded side-by-side answer cards, and a verdict section. **Orange is the base model and purple is the selected adapter**, matching the human-evaluation colour code.
- An "At a glance" chart comparing words, ingredient lines and steps, plus **Copy answer** buttons and **Download comparison**.
- One-tap voting with an optional comment (still saved to `gradio_feedback.csv`).
- Responsive layout for tablets and phones. The page always renders in its light design.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Gradio app: model code, event handlers and page layout |
| `gradio_theme.css` | Design 2 Cookbook styling shared by the live app and static preview |
| `assets/hero.jpg` | The kitchen photo used in the hero. Replace it with another image to change the look |
| `index.html`, `styles.css`, `app.js` | Static preview that reuses `gradio_theme.css` and simulates the flow with sample answers |

Keep `gradio_theme.css` and the `assets` folder next to `app.py`; the app reads them at start-up. Fraunces and Inter load from Google Fonts, so an internet connection is needed to see them; without one the page falls back to Georgia and system fonts.

## Static preview

Open `index.html` in a browser to try the design without a model. It is not connected to model inference; run `app.py` for the working Gradio interface.
