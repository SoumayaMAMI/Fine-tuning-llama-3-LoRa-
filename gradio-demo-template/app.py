import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "unsloth/Llama-3.2-3B-Instruct"
ADAPTER_PATH = Path(__file__).resolve().parents[1] / "lora_adapters" / "recipe-lora-3b-instruct"
MAX_NEW_TOKENS = 768

CSS = """
:root { --ink:#20352c; --green:#2f6349; --green-dark:#244b38; --muted:#748078; --paper:#f4f3ed; --line:#e6e5dc; }
body { background:#f4f3ed!important; }
.gradio-container { max-width:1240px!important; padding:0 34px 28px!important; background:#f4f3ed!important; color:var(--ink)!important; font-family:"Segoe UI",Arial,sans-serif!important; }
.gradio-container * { box-sizing:border-box; }
.topline { display:flex; justify-content:space-between; align-items:center; padding:20px 2px; border-bottom:1px solid #e2e1d8; color:#7c857d; font-size:10px; font-weight:600; letter-spacing:1.2px; }
.brand { display:flex; align-items:center; gap:9px; color:var(--ink); font-size:18px; font-weight:700; letter-spacing:-.7px; }
.brand:before { content:"R"; display:grid; width:30px; height:30px; place-items:center; border-radius:10px 10px 10px 3px; background:var(--green); color:#fff; font-family:Georgia,serif; font-size:18px; }
.hero { position:relative; display:flex; justify-content:space-between; align-items:center; gap:24px; min-height:225px; padding:33px 0 37px; overflow:hidden; }
.hero:after { content:""; position:absolute; z-index:0; top:17px; right:43px; width:150px; height:150px; border:1px solid #e9d8bd; border-radius:50%; background:radial-gradient(circle at 40% 36%,#f4dfbb,#ebc991 75%); box-shadow:0 12px 36px #a67d4a19; }
.hero > div:first-child { position:relative; z-index:1; }
.eyebrow { margin:0 0 13px; color:var(--green); font-size:10px; font-weight:700; letter-spacing:1.5px; }
.hero h1 { margin:0; color:var(--ink); font-family:Georgia,"Times New Roman",serif; font-size:clamp(40px,5.2vw,62px); font-weight:400; line-height:.98; letter-spacing:-1.8px; }
.hero h1 em { color:var(--green); font-weight:400; }
.hero p { max-width:510px; margin:14px 0 0; color:#68756c; font-size:13px; line-height:1.75; }
.hero-mark { position:relative; z-index:1; display:grid; width:150px; height:150px; flex:0 0 150px; place-items:center; color:#557b53; font-family:Georgia,serif; font-size:48px; }
.panel { padding:22px!important; border:1px solid var(--line)!important; border-radius:16px!important; background:#fffefa!important; box-shadow:0 10px 30px #253c2c08!important; }
.panel-title h3 { margin:0 0 5px!important; color:var(--ink)!important; font-family:Georgia,"Times New Roman",serif!important; font-size:22px!important; font-weight:400!important; }
.panel-subtitle p { margin:0 0 16px!important; color:var(--muted)!important; font-size:11px!important; }
.panel label span, .panel label { color:#44564a!important; font-size:10px!important; font-weight:700!important; letter-spacing:.45px; }
.panel textarea, .panel input { border:1px solid #deded3!important; border-radius:10px!important; background:#fff!important; color:var(--ink)!important; font-size:12px!important; line-height:1.65!important; box-shadow:none!important; }
.panel textarea:focus, .panel input:focus { border-color:#7e9d80!important; box-shadow:0 0 0 3px #7194761f!important; }
.panel textarea::placeholder { color:#9ba198!important; }
.panel .examples-holder { margin-top:5px!important; }
.panel .examples-holder button { border:1px solid #e7e6dd!important; border-radius:8px!important; background:#fbfaf6!important; color:#58665c!important; font-size:10px!important; text-align:left!important; }
.panel .examples-holder button:hover { border-color:#b6c8b3!important; background:#f5f8f2!important; }
.panel button.primary { min-height:45px!important; border:0!important; border-radius:10px!important; background:var(--green)!important; color:#fff!important; font-size:12px!important; font-weight:600!important; box-shadow:0 6px 15px #2f634929!important; }
.panel button.primary:hover { background:var(--green-dark)!important; transform:translateY(-1px); }
.panel .result-grid { gap:12px!important; }
.panel .result-card { padding:13px!important; border:1px solid #e8e7df!important; border-radius:12px!important; background:#fff!important; }
.panel .result-card .model-heading { margin:0 0 3px!important; padding:0!important; color:var(--green)!important; font-family:Georgia,"Times New Roman",serif!important; font-size:18px!important; }
.panel .result-card .model-note { margin:0 0 14px!important; color:#8a9289!important; font-size:9px!important; }
.panel .result-card textarea { min-height:300px!important; background:#fff!important; }
.panel .fine-print { margin:14px 0 0!important; color:#858d83!important; font-size:10px!important; line-height:1.65!important; }
.footer { padding:18px 2px 6px; color:#858d83; font-size:9px; font-weight:600; letter-spacing:1px; }
@media (max-width:760px) {
  .gradio-container { padding:0 18px 20px!important; }
  .hero { min-height:190px; padding:26px 0; }
  .hero:after { top:35px; right:-8px; width:100px; height:100px; opacity:.72; }
  .hero-mark { width:100px; height:100px; flex-basis:100px; font-size:32px; }
  .panel { padding:16px!important; }
}
@media (max-width:560px) {
  .topline > span:last-child { max-width:145px; text-align:right; font-size:8px; line-height:1.5; }
  .hero { min-height:180px; }
  .hero h1 { font-size:39px; }
  .hero p { max-width:300px; font-size:12px; }
  .hero-mark { display:none; }
  .panel .result-card textarea { min-height:220px!important; }
}
"""


@lru_cache(maxsize=1)
def load_model_and_tokenizer():
    if not ADAPTER_PATH.is_dir():
        raise FileNotFoundError(
            f"LoRA adapter directory was not found: {ADAPTER_PATH}. "
            "Run this app from the project checkout that contains lora_adapters/."
        )

    hf_token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, token=hf_token)
    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=dtype,
        device_map={"": "cuda:0" if has_cuda else "cpu"},
        token=hf_token,
    )
    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False,
    )
    model.eval()
    return model, tokenizer


def generate_answer(model, tokenizer, prompt, use_adapter):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_device = model.get_input_embeddings().weight.device
    if input_device.type == "meta":
        raise RuntimeError(
            "The model input embeddings are on the meta device. "
            "Restart the app after ensuring the model fits in available memory."
        )
    inputs = {name: tensor.to(input_device) for name, tensor in inputs.items()}

    with torch.inference_mode():
        if use_adapter:
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        else:
            with model.disable_adapter():
                output = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )

    prompt_length = inputs["input_ids"].shape[1]
    answer = tokenizer.decode(
        output[0, prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    if not answer:
        raise ValueError("The model returned an empty answer.")
    return answer


def compare_models(prompt, progress=gr.Progress()):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a recipe request or choose an example first.")

    progress(0, desc="Loading the model (only needed the first time)...")
    model, tokenizer = load_model_and_tokenizer()
    progress(0.15, desc="Generating the base model answer...")
    base_answer = generate_answer(model, tokenizer, prompt.strip(), use_adapter=False)
    progress(0.58, desc="Generating the Recipe LoRA answer...")
    lora_answer = generate_answer(model, tokenizer, prompt.strip(), use_adapter=True)
    progress(1, desc="Comparison ready")
    return base_answer, lora_answer


with gr.Blocks(title="Recipe Lab — Base vs LoRA") as demo:
    gr.HTML(
        """
        <div class="topline">
          <span class="brand">recipe lab</span>
          <span>LLAMA 3.2 · RECIPE FINE-TUNING &nbsp; / &nbsp; LIVE MODEL</span>
        </div>
        <div class="hero">
          <div>
            <div class="eyebrow">A LITTLE MODEL TASTE TEST</div>
            <h1>Same ingredients.<br><em>Different training.</em></h1>
            <p>Give both models the same recipe request and compare the original Llama with your recipe-tuned LoRA adapter.</p>
          </div>
          <div class="hero-mark" aria-hidden="true">✳</div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=270):
            with gr.Group(elem_classes="panel"):
                gr.Markdown("### Your recipe brief", elem_classes="panel-title")
                gr.Markdown(
                    "For a fair comparison, use the recipe-title and ingredients format used in training.",
                    elem_classes="panel-subtitle",
                )
                prompt = gr.Textbox(
                    label="YOUR RECIPE REQUEST",
                    placeholder=(
                        "Create the recipe 'Chicken, Rice, and Tomato Casserole'. "
                        "Use these ingredients:\n- chicken breast\n- rice\n- tomatoes"
                    ),
                    lines=5,
                    max_lines=8,
                    max_length=500,
                )
                gr.Examples(
                    examples=[
                        [
                            "Create the recipe 'Toffee Brickle'. Use these ingredients:\n"
                            "- unsalted soda crackers\n- 3/4 c. packed brown sugar\n"
                            "- 2 sticks butter\n- 12 oz. bag chocolate chips"
                        ],
                        [
                            "Create the recipe 'Chocolate Fudge'. Use these ingredients:\n"
                            "- 1/2 c. margarine\n- 1 tall can evaporated milk\n"
                            "- 4 c. sugar\n- 32 marshmallows\n- 4 sq. baking chocolate\n"
                            "- 9 oz. bar milk chocolate\n- 12 oz. pkg. semi-sweet chocolate\n"
                            "- 1 Tbsp. vanilla\n- 2 c. chopped nuts"
                        ],
                        [
                            "Create the recipe 'Creole Green Beans'. Use these ingredients:\n"
                            "- 1 green pepper, chopped\n- 1 onion, chopped\n"
                            "- 2 Tbsp. bacon drippings\n- 1 Tbsp. flour\n- 1 tsp. salt\n"
                            "- 1 tsp. sugar\n- dash of paprika\n- 1 (16 oz.) can tomatoes\n"
                            "- 1 (16 oz.) can green peas"
                        ],
                    ],
                    inputs=prompt,
                    label="Need a starting point?",
                )
                compare_button = gr.Button("Compare the models  ↗", variant="primary")
                gr.Markdown(
                    "The first request may take longer while the model downloads and loads. "
                    "Both answers are generated from the same prompt.",
                    elem_classes="fine-print",
                )

        with gr.Column(scale=2, min_width=330):
            with gr.Group(elem_classes="panel"):
                gr.Markdown("### Two takes on your recipe", elem_classes="panel-title")
                gr.Markdown("SAME PROMPT · SIDE-BY-SIDE COMPARISON", elem_classes="panel-subtitle")
                with gr.Row(elem_classes="result-grid"):
                    with gr.Column(elem_classes="result-card"):
                        gr.Markdown("BASE MODEL", elem_classes="model-heading")
                        gr.Markdown("Llama 3.2 · original", elem_classes="model-note")
                        base_output = gr.Textbox(
                            label="",
                            lines=18,
                            max_lines=24,
                            interactive=False,
                            placeholder="The original model’s recipe will appear here.",
                        )
                    with gr.Column(elem_classes="result-card"):
                        gr.Markdown("RECIPE LoRA", elem_classes="model-heading")
                        gr.Markdown("Llama 3.2 · fine-tuned", elem_classes="model-note")
                        lora_output = gr.Textbox(
                            label="",
                            lines=18,
                            max_lines=24,
                            interactive=False,
                            placeholder="Your recipe-tuned model’s answer will appear here.",
                        )
                gr.Markdown(
                    "The adapter is applied to the same base model; it does not train again when you click compare.",
                    elem_classes="fine-print",
                )

    compare_button.click(
        fn=compare_models,
        inputs=prompt,
        outputs=[base_output, lora_output],
        api_name="compare_recipes",
    )
    gr.HTML('<div class="footer">RECIPE LAB &nbsp; / &nbsp; A MODEL COMPARISON DEMO</div>')


if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes"}
    demo.queue().launch(share=share, css=CSS, theme=gr.themes.Base())
