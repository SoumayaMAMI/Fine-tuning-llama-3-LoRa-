import os
import csv
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "unsloth/Llama-3.2-3B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INGREDIENTS_ADAPTER_PATH = PROJECT_ROOT / "lora_adapters" / "recipe-lora-3b-instruct"
TITLE_ONLY_ADAPTER_PATH = PROJECT_ROOT / "lora_adapters" / "recipe-lora-3b-instruct-v2-title-only"
INGREDIENTS_STYLE = "Title + ingredients (v1)"
TITLE_ONLY_STYLE = "Title only (v2)"
MAX_NEW_TOKENS = 768

CSS = """
:root { --ink:#20352c; --green:#2f6349; --green-dark:#244b38; --green-soft:#edf3eb; --orange:#d4774c; --muted:#68776d; --paper:#f6f4ed; --line:#e5e3d8; }
body, .gradio-container { background:var(--paper)!important; color:var(--ink)!important; font-family:"Segoe UI",Arial,sans-serif!important; }
.gradio-container { width:min(1180px,100%)!important; max-width:1180px!important; margin:0 auto!important; padding:18px 28px 30px!important; }
.topline { display:flex; justify-content:space-between; align-items:center; height:58px; border-bottom:1px solid rgba(32,53,44,.10); color:#7b877e; font-size:10px; font-weight:700; letter-spacing:1.15px; }
.brand-wrap { display:flex; align-items:center; gap:9px; color:var(--ink); }
.brand-mark { display:grid!important; width:30px!important; height:30px!important; place-items:center!important; border-radius:9px 9px 9px 3px; background:var(--green)!important; color:#fff!important; font-family:Georgia,serif!important; }
.hero { display:flex; justify-content:space-between; align-items:center; min-height:220px; gap:30px; border-bottom:1px solid var(--line); }
.hero-copy { max-width:650px; }
.eyebrow { margin:0 0 12px; color:var(--green); font-size:10px; font-weight:700; letter-spacing:1.4px; }
.hero h1 { margin:0; color:var(--ink); font-family:Georgia,"Times New Roman",serif; font-size:clamp(42px,5vw,62px); font-weight:400; line-height:.98; letter-spacing:-1.5px; }
.hero h1 em { color:var(--green); }
.hero p { max-width:560px; margin:12px 0 0; color:var(--muted); font-size:13px; line-height:1.7; }
.hero-art { width:145px; height:145px; flex:0 0 145px; border:1px solid rgba(212,119,76,.28); border-radius:50%; background:radial-gradient(circle at 42% 38%,#f5dfb9,#edcda1 70%,#e8c38f); box-shadow:0 12px 35px rgba(181,135,80,.12); position:relative; }
.hero-art:before,.hero-art:after { content:""; position:absolute; width:52px; height:25px; border-radius:100% 0 100% 0; background:#668d64; }
.hero-art:before { left:22px; top:35px; transform:rotate(-35deg); }
.hero-art:after { right:18px; bottom:32px; transform:rotate(140deg); background:#829b69; }
.workspace { padding-top:20px!important; }
.panel { padding:20px!important; border:1px solid var(--line)!important; border-radius:14px!important; background:#fffefa!important; box-shadow:0 12px 32px rgba(32,53,44,.04)!important; }
.panel-title h3 { margin:0 0 5px!important; color:var(--ink)!important; font-family:Georgia,"Times New Roman",serif!important; font-size:21px!important; font-weight:400!important; }
.panel-subtitle p { margin:0 0 15px!important; color:var(--muted)!important; font-size:11px!important; line-height:1.55!important; }
.panel label { color:#46584c!important; font-size:10px!important; font-weight:700!important; letter-spacing:.45px; }
.panel input, .panel textarea { border:1px solid #dfe3da!important; border-radius:9px!important; background:#fff!important; color:#25372d!important; font-size:12px!important; line-height:1.6!important; box-shadow:none!important; }
.panel textarea:disabled, .panel textarea[disabled] { background:#fff!important; color:#25372d!important; opacity:1!important; -webkit-text-fill-color:#25372d!important; }
.panel input:focus, .panel textarea:focus { border-color:#73977b!important; box-shadow:0 0 0 3px rgba(66,120,78,.12)!important; }
.panel textarea::placeholder { color:#909a91!important; opacity:1!important; }
.panel button.primary { min-height:44px!important; border:0!important; border-radius:9px!important; background:var(--green)!important; color:#fff!important; font-size:12px!important; font-weight:700!important; }
.panel button.primary:hover { background:#244b38!important; }
.panel button.secondary { min-height:42px!important; border:1px solid #dfe3da!important; border-radius:9px!important; background:#fff!important; color:#536458!important; font-size:11px!important; font-weight:700!important; }
.style-note { padding:10px 12px; border-radius:8px; background:#f0f4ed; color:#49624e; font-size:10px; line-height:1.55; }
.generation-status { margin:0 0 12px!important; padding:9px 12px!important; border:1px solid #dfe7dc!important; border-radius:9px!important; background:var(--green-soft)!important; color:#49624e!important; font-size:10px!important; }
.result-grid { gap:12px!important; }
.result-card { min-width:0!important; padding:14px!important; border:1px solid var(--line)!important; border-radius:11px!important; background:#fff!important; }
.model-heading p { margin:0 0 3px!important; color:var(--green)!important; font-family:Georgia,"Times New Roman",serif!important; font-size:17px!important; font-weight:600!important; }
.model-note p { margin:0 0 10px!important; color:var(--muted)!important; font-size:10px!important; }
.result-card textarea { min-height:280px!important; background:#fff!important; color:#25372d!important; -webkit-text-fill-color:#25372d!important; }
.fine-print p { color:#7c877d!important; font-size:10px!important; line-height:1.6!important; }
.footer { padding:16px 0 0; border-top:1px solid var(--line); color:#7c877d; font-size:9px; font-weight:600; letter-spacing:1px; }
@media (max-width:760px) {
  .gradio-container { padding:14px 16px 24px!important; }
  .hero { padding:25px 0; }
  .hero-art { width:78px!important; height:78px!important; flex-basis:78px!important; }
  .panel { padding:15px!important; }
  .result-grid { flex-direction:column!important; }
}
@media (max-width:520px) {
  .topline > span:last-child { max-width:140px; text-align:right; line-height:1.5; }
  .hero-art { display:none!important; }
  .hero h1 { font-size:39px; }
  .result-card textarea { min-height:210px!important; }
}
"""


@lru_cache(maxsize=1)
def load_model_and_tokenizer():
    if not INGREDIENTS_ADAPTER_PATH.is_dir():
        raise FileNotFoundError(
            f"LoRA adapter directory was not found: {INGREDIENTS_ADAPTER_PATH}. "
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
        str(INGREDIENTS_ADAPTER_PATH),
        adapter_name="ingredients_v1",
        is_trainable=False,
    )
    available_adapters = {"ingredients_v1"}
    if TITLE_ONLY_ADAPTER_PATH.is_dir():
        model.load_adapter(
            str(TITLE_ONLY_ADAPTER_PATH),
            adapter_name="title_only_v2",
            is_trainable=False,
        )
        available_adapters.add("title_only_v2")
    model.eval()
    return model, tokenizer, available_adapters


def generate_answer(model, tokenizer, prompt, adapter_name=None):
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
        if adapter_name is None:
            with model.disable_adapter():
                output = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )
        else:
            model.set_adapter(adapter_name)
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


def build_prompt(recipe_title, ingredients, style):
    title = (recipe_title or "").strip()
    if not title:
        raise gr.Error("Enter a recipe title.")
    if style == INGREDIENTS_STYLE:
        ingredient_text = (ingredients or "").strip()
        if not ingredient_text:
            raise gr.Error("Add ingredients for the original training style.")
        return (
            f"Create the recipe '{title}'. Use these ingredients:\n"
            f"{ingredient_text}"
        ), "ingredients_v1"
    if style == TITLE_ONLY_STYLE:
        return (
            f"Create a complete recipe for '{title}'. Choose suitable ingredients, "
            "include quantities, and provide clear step-by-step directions."
        ), "title_only_v2"
    raise gr.Error("Choose one of the available training styles.")


def compare_models(recipe_title, ingredients, style, progress=gr.Progress()):
    prompt, adapter_name = build_prompt(recipe_title, ingredients, style)
    if adapter_name == "title_only_v2" and not TITLE_ONLY_ADAPTER_PATH.is_dir():
        raise gr.Error(
            "The title-only v2 adapter is not published in the project yet. "
            "Run LoRA_training_title_only.ipynb, publish its adapter, then update the Colab checkout."
        )
    progress(0, desc="Loading the model (only needed the first time)...")
    model, tokenizer, available_adapters = load_model_and_tokenizer()
    if adapter_name not in available_adapters:
        raise gr.Error(f"The selected adapter '{adapter_name}' was not loaded. Restart the app after updating adapters.")
    progress(0.15, desc="Generating the base model answer...")
    base_answer = generate_answer(model, tokenizer, prompt, adapter_name=None)
    progress(0.58, desc="Generating the selected LoRA answer...")
    lora_answer = generate_answer(model, tokenizer, prompt, adapter_name=adapter_name)
    progress(1, desc="Comparison ready")
    status = (
        '<div class="generation-status">'
        "<strong>Comparison ready.</strong> Both answers used the same prompt and are displayed below."
        "</div>"
    )
    return base_answer, lora_answer, status


def clear_comparison():
    return INGREDIENTS_STYLE, "", "", "", "", (
        '<div class="generation-status">'
        "Enter a recipe title and compare the models."
        "</div>"
    )


def save_feedback(choice, comment):
    if not choice:
        return "Choose which answer you prefer before sending feedback."
    feedback_path = PROJECT_ROOT / "gradio_feedback.csv"
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    exists = feedback_path.is_file()
    with feedback_path.open("a", encoding="utf-8", newline="") as feedback_file:
        writer = csv.DictWriter(feedback_file, fieldnames=["choice", "comment"])
        if not exists:
            writer.writeheader()
        writer.writerow({"choice": choice, "comment": (comment or "").strip()})
    return "Thanks - your preference and comment were saved."


with gr.Blocks(title="Recipe Lab — Base vs LoRA") as demo:
    gr.HTML(
        """
        <div class="topline">
          <span class="brand-wrap"><span class="brand-mark">R</span><strong>recipe lab</strong></span>
          <span>LLAMA 3.2 · RECIPE FINE-TUNING</span>
        </div>
        <div class="hero">
          <div class="hero-copy">
            <div class="eyebrow">A LITTLE MODEL TASTE TEST</div>
            <h1>One recipe.<br><em>Two model answers.</em></h1>
            <p>Compare the original model with a recipe-tuned LoRA. Try the title-and-ingredients style or the title-only style, and tell us which answer is more useful.</p>
          </div>
          <div class="hero-art" aria-hidden="true"></div>
        </div>
        """
    )

    with gr.Row(elem_classes="workspace"):
        with gr.Column(scale=1, min_width=270):
            with gr.Group(elem_classes="panel"):
                gr.Markdown("### Choose a training style", elem_classes="panel-title")
                gr.Markdown("The chosen adapter uses the matching prompt format.", elem_classes="panel-subtitle")
                training_style = gr.Dropdown(
                    choices=[INGREDIENTS_STYLE, TITLE_ONLY_STYLE],
                    value=INGREDIENTS_STYLE,
                    label="PROMPT / ADAPTER",
                )
                recipe_title = gr.Textbox(
                    label="RECIPE TITLE",
                    placeholder="e.g. Chicken, Rice, and Tomato Casserole",
                    max_length=150,
                )
                ingredients = gr.Textbox(
                    label="INGREDIENTS (required for v1; ignored for v2)",
                    placeholder="- chicken breast\n- rice\n- tomatoes",
                    lines=5,
                    max_lines=8,
                    max_length=1500,
                )
                gr.Examples(
                    examples=[
                        [
                            "Toffee Brickle",
                            "- unsalted soda crackers\n- 3/4 c. packed brown sugar\n"
                            "- 2 sticks butter\n- 12 oz. bag chocolate chips",
                            INGREDIENTS_STYLE,
                        ],
                        [
                            "Chocolate Fudge",
                            "- 1/2 c. margarine\n- 1 tall can evaporated milk\n"
                            "- 4 c. sugar\n- 32 marshmallows\n- 4 sq. baking chocolate\n"
                            "- 9 oz. bar milk chocolate\n- 12 oz. pkg. semi-sweet chocolate\n"
                            "- 1 Tbsp. vanilla\n- 2 c. chopped nuts",
                            INGREDIENTS_STYLE,
                        ],
                        [
                            "Chicken, Rice, and Tomato Casserole",
                            "",
                            TITLE_ONLY_STYLE,
                        ],
                    ],
                    inputs=[recipe_title, ingredients, training_style],
                    label="Need a starting point?",
                )
                gr.Markdown(
                    '<div class="style-note">Title-only mode needs the v2 adapter. Train and publish it with '
                    '<code>LoRA_training_title_only.ipynb</code> before selecting that mode.</div>'
                )
                compare_button = gr.Button("Compare both models", variant="primary")
                clear_button = gr.Button("Clear comparison", elem_classes="secondary")
                gr.Markdown(
                    "The model loads on the first request. The two answers use exactly the same formatted prompt.",
                    elem_classes="fine-print",
                )

        with gr.Column(scale=2, min_width=330):
            with gr.Group(elem_classes="panel"):
                gr.Markdown("### Base vs selected LoRA", elem_classes="panel-title")
                gr.Markdown("Both answers are generated from the selected training style.", elem_classes="panel-subtitle")
                generation_status = gr.HTML(
                    '<div class="generation-status">Enter a recipe title and compare the models.</div>'
                )
                with gr.Row(elem_classes="result-grid"):
                    with gr.Column(elem_classes="result-card"):
                        gr.Markdown("Base model", elem_classes="model-heading")
                        gr.Markdown("Llama 3.2 · original", elem_classes="model-note")
                        base_output = gr.Textbox(
                            label="BASE ANSWER",
                            lines=15,
                            max_lines=22,
                            interactive=False,
                            placeholder="The original model’s recipe will appear here.",
                        )
                    with gr.Column(elem_classes="result-card"):
                        gr.Markdown("Selected LoRA", elem_classes="model-heading")
                        gr.Markdown("Adapter for the selected prompt style", elem_classes="model-note")
                        lora_output = gr.Textbox(
                            label="LORA ANSWER",
                            lines=15,
                            max_lines=22,
                            interactive=False,
                            placeholder="The selected adapter’s recipe will appear here.",
                        )
                gr.Markdown("### Which answer is better?", elem_classes="panel-title")
                with gr.Row():
                    feedback_choice = gr.Radio(
                        choices=["Base model", "LoRA adapter", "Both good", "Neither good"],
                        label="Your preference",
                    )
                    feedback_comment = gr.Textbox(
                        label="What could be improved?",
                        placeholder="Optional - mention missing ingredients, unclear steps, or a better result...",
                        lines=3,
                        max_length=500,
                    )
                feedback_button = gr.Button("Send feedback", elem_classes="secondary")
                feedback_status = gr.Markdown()
                gr.Markdown(
                    "Switch between v1 (title + ingredients) and v2 (title only) above. Each option uses the same base checkpoint.",
                    elem_classes="fine-print",
                )

    compare_button.click(
        fn=compare_models,
        inputs=[recipe_title, ingredients, training_style],
        outputs=[base_output, lora_output, generation_status],
        api_name="compare_recipes",
    )
    clear_button.click(
        fn=clear_comparison,
        inputs=[],
        outputs=[
            training_style,
            recipe_title,
            ingredients,
            base_output,
            lora_output,
            generation_status,
        ],
    )
    feedback_button.click(
        fn=save_feedback,
        inputs=[feedback_choice, feedback_comment],
        outputs=[feedback_status],
    )
    gr.HTML('<div class="footer">RECIPE LAB &nbsp; / &nbsp; A MODEL COMPARISON DEMO</div>')


if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes"}
    demo.queue().launch(share=share, css=CSS, theme=gr.themes.Base())
