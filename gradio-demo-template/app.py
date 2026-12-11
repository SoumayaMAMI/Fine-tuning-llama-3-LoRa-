import csv
import os
import random
import re
import tempfile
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

# All visual styling lives in gradio_theme.css (same folder as this file).
CSS = (Path(__file__).with_name("gradio_theme.css")).read_text(encoding="utf-8")

# Ready-made recipes for the quick-pick buttons: (button label, title, ingredients, style)
QUICK_PICKS = [
    ("🍫 Toffee Brickle", "Toffee Brickle",
     "- unsalted soda crackers\n- 3/4 c. packed brown sugar\n- 2 sticks butter\n- 12 oz. bag chocolate chips",
     INGREDIENTS_STYLE),
    ("🍬 Chocolate Fudge", "Chocolate Fudge",
     "- 1/2 c. margarine\n- 1 tall can evaporated milk\n- 4 c. sugar\n- 32 marshmallows\n"
     "- 4 sq. baking chocolate\n- 9 oz. bar milk chocolate\n- 12 oz. pkg. semi-sweet chocolate\n"
     "- 1 Tbsp. vanilla\n- 2 c. chopped nuts",
     INGREDIENTS_STYLE),
    ("🍅 Chicken Rice Casserole", "Chicken, Rice, and Tomato Casserole", "", TITLE_ONLY_STYLE),
    ("🍝 Garlic Shrimp Pasta", "Lemon Garlic Shrimp Pasta", "", TITLE_ONLY_STYLE),
]

COPY_JS = """(text) => {
  const show = (m) => {
    let t = document.querySelector('.rl-float');
    if (!t) { t = document.createElement('div'); t.className = 'rl-float'; document.body.appendChild(t); }
    t.textContent = m; t.classList.add('on');
    clearTimeout(window.__rlToast); window.__rlToast = setTimeout(() => t.classList.remove('on'), 2400);
  };
  if (!text || !text.trim()) { show('Nothing to copy yet - compare the models first.'); return; }
  navigator.clipboard.writeText(text).then(
    () => show('Copied to clipboard ✓'),
    () => show('Copy failed - select the text and press Ctrl+C.')
  );
}"""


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



# ----------------------------------------------------------------------------
# Small HTML helpers used by the interface
# ----------------------------------------------------------------------------
def status_html(message, kind="idle"):
    return f'<div class="rl-status {kind}"><span>{message}</span></div>'


def style_note_html(style):
    if style == TITLE_ONLY_STYLE:
        if TITLE_ONLY_ADAPTER_PATH.is_dir():
            return ('<div class="rl-note"><strong>Title only.</strong> The model invents the ingredients, '
                    'quantities and steps from just a recipe name.</div>')
        return ('<div class="rl-note warn"><strong>v2 adapter not found.</strong> Train and publish it with '
                '<code>LoRA_training_title_only.ipynb</code>, then restart the app.</div>')
    return ('<div class="rl-note"><strong>Title + ingredients.</strong> The original training format - '
            'give a name and the ingredients you have.</div>')


def card_head_html(kind, name, subtitle, tag):
    icon = "B" if kind == "base" else "L"
    return (f'<div class="rl-card-head"><div class="rl-icon">{icon}</div>'
            f'<div><span class="rl-tag">{tag}</span><h3>{name}</h3><p>{subtitle}</p></div></div>')


def stats_html(text=""):
    text = text or ""
    words = len(text.split())
    ingredient_lines = len(re.findall(r"^\s*[-*•]\s+\S", text, flags=re.M))
    steps = len(re.findall(r"^\s*\d+[.)]\s+\S", text, flags=re.M))

    def chip(value, label):
        return f"<span><b>{value if text else '–'}</b> {label}</span>"

    return ('<div class="rl-stats">' + chip(words, "words") + chip(ingredient_lines, "ingredient lines")
            + chip(steps, "steps") + "</div>")


def export_comparison(title, style, base_answer, lora_answer):
    content = (f"# Recipe Lab comparison: {title}\n\nTraining style: {style}\n\n"
               f"## Base model\n\n{base_answer}\n\n## Recipe LoRA\n\n{lora_answer}\n")
    handle = tempfile.NamedTemporaryFile("w", suffix=".md", prefix="recipe-lab-", delete=False, encoding="utf-8")
    with handle:
        handle.write(content)
    return handle.name


# ----------------------------------------------------------------------------
# Event handlers
# ----------------------------------------------------------------------------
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
    return (
        base_answer,
        lora_answer,
        status_html("<strong>Comparison ready.</strong> Both answers used the same prompt - read them side by side, "
                    "then vote below.", "ready"),
        stats_html(base_answer),
        stats_html(lora_answer),
        gr.DownloadButton(value=export_comparison(recipe_title, style, base_answer, lora_answer), interactive=True),
    )


def clear_comparison():
    return (
        INGREDIENTS_STYLE, "", "", "", "",
        status_html("Pick a recipe below or type your own, then press <strong>Compare both models</strong>."),
        stats_html(), stats_html(),
        gr.DownloadButton(value=None, interactive=False),
        None, "", "",
    )


def on_style_change(style):
    return gr.update(visible=(style == INGREDIENTS_STYLE)), style_note_html(style)


def make_picker(title, ingredients, style):
    def pick():
        return title, ingredients, style
    return pick


def surprise_me():
    _, title, ingredients, style = random.choice(QUICK_PICKS)
    return title, ingredients, style


def save_feedback(choice, comment):
    if not choice:
        return '<div class="rl-thanks warn">Choose which answer you prefer before sending feedback.</div>', gr.update(), gr.update()
    feedback_path = PROJECT_ROOT / "gradio_feedback.csv"
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    exists = feedback_path.is_file()
    with feedback_path.open("a", encoding="utf-8", newline="") as feedback_file:
        writer = csv.DictWriter(feedback_file, fieldnames=["choice", "comment"])
        if not exists:
            writer.writeheader()
        writer.writerow({"choice": choice, "comment": (comment or "").strip()})
    return '<div class="rl-thanks">Thank you! Your preference and comment were saved.</div>', None, ""


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
HEADER_HTML = """
<div class="rl-topbar">
  <span class="rl-brand"><span class="rl-brand-mark">R</span>recipe<em>lab</em></span>
  <div class="rl-badges">
    <span class="rl-badge">LLAMA 3.2 · 3B</span>
    <span class="rl-badge">LoRA FINE-TUNING</span>
    <span class="rl-badge live">LIVE DEMO</span>
  </div>
</div>
<div class="rl-hero">
  <div>
    <div class="rl-eyebrow">A LITTLE MODEL TASTE TEST</div>
    <h1>One recipe.<br><em>Two model answers.</em></h1>
    <p>Compare the original model with a recipe-tuned LoRA on the very same prompt, then tell us which answer you would actually cook from.</p>
  </div>
  <div class="rl-steps">
    <div class="rl-step"><b>1</b>Choose a style</div>
    <div class="rl-step"><b>2</b>Name your recipe</div>
    <div class="rl-step"><b>3</b>Compare answers</div>
    <div class="rl-step"><b>4</b>Cast your vote</div>
  </div>
</div>
"""

LORA_EXPLAINER = (
    "**A LoRA is a small set of learned adjustments** added on top of a frozen base model. Instead of retraining "
    "billions of weights, only a few million new ones are trained on recipe examples - like handing a talented "
    "general cook a recipe book to practise from.\n\n"
    "- **Base model**: Llama 3.2 3B Instruct, exactly as released.\n"
    "- **v1 adapter**: trained on *title + ingredients → recipe*.\n"
    "- **v2 adapter**: trained on *title only → full recipe*.\n\n"
    "Both answers use the same formatted prompt and greedy decoding, so any difference you see comes from the training."
)

with gr.Blocks(title="Recipe Lab — Base vs LoRA") as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=False):
        # ---- Left: the brief ------------------------------------------------
        with gr.Column(scale=4, min_width=320, elem_classes=["rl-panel", "rl-side"]):
            gr.HTML('<div class="rl-title"><b>01</b><div><h2>Your recipe brief</h2>'
                    "<p>Everything you need, in one place.</p></div></div>")

            training_style = gr.Radio(
                choices=[INGREDIENTS_STYLE, TITLE_ONLY_STYLE],
                value=INGREDIENTS_STYLE,
                label="Training style",
                elem_classes="rl-styles",
            )
            style_note = gr.HTML(style_note_html(INGREDIENTS_STYLE))
            recipe_title = gr.Textbox(
                label="Recipe title",
                placeholder="e.g. Chicken, Rice, and Tomato Casserole",
                max_length=150,
            )
            ingredients = gr.Textbox(
                label="Ingredients (one per line)",
                placeholder="- chicken breast\n- rice\n- tomatoes",
                lines=5,
                max_lines=8,
                max_length=1500,
            )

            gr.HTML('<p class="rl-label">Need a starting point?</p>')
            with gr.Row(elem_classes="rl-chips"):
                pick_buttons = [gr.Button(label, elem_classes="rl-chip", size="sm") for label, *_ in QUICK_PICKS]
                surprise_button = gr.Button("🎲 Surprise me", elem_classes="rl-chip", size="sm")

            compare_button = gr.Button("Compare both models  ↗", variant="primary", elem_classes="rl-cta")
            clear_button = gr.Button("↺  Start over", elem_classes="rl-ghost")
            gr.HTML('<p class="rl-label" style="text-transform:none;letter-spacing:0;font-weight:500">'
                    "Tip: press <strong>Enter</strong> in the title box to compare. "
                    "The model loads on the first request.</p>")

        # ---- Right: the results ---------------------------------------------
        with gr.Column(scale=9, min_width=420):
            with gr.Column(elem_classes="rl-panel"):
                gr.HTML('<div class="rl-title"><b>02</b><div><h2>Base vs selected LoRA</h2>'
                        "<p>Both answers come from the same prompt.</p></div></div>")
                generation_status = gr.HTML(
                    status_html("Pick a recipe on the left or type your own, then press "
                                "<strong>Compare both models</strong>.")
                )
                with gr.Row(equal_height=True, elem_classes="rl-result-row"):
                    with gr.Column(elem_classes="rl-card", min_width=300):
                        gr.HTML(card_head_html("base", "Base model", "Llama 3.2 · original", "STARTING POINT"))
                        base_stats = gr.HTML(stats_html())
                        base_output = gr.Markdown(value="", line_breaks=True, elem_classes=["rl-answer", "rl-base-answer"])
                        copy_base = gr.Button("⧉  Copy this answer", elem_classes="rl-ghost")
                    with gr.Column(elem_classes=["rl-card", "lora"], min_width=300):
                        gr.HTML(card_head_html("lora", "Selected LoRA", "Adapter for the chosen style", "FINE-TUNED"))
                        lora_stats = gr.HTML(stats_html())
                        lora_output = gr.Markdown(value="", line_breaks=True, elem_classes=["rl-answer", "rl-lora-answer"])
                        copy_lora = gr.Button("⧉  Copy this answer", elem_classes="rl-ghost")
                download_button = gr.DownloadButton("⬇  Download comparison (.md)", value=None,
                                                    interactive=False, elem_classes="rl-ghost")

            with gr.Column(elem_classes=["rl-panel", "rl-feedback"]):
                gr.HTML('<div class="rl-title"><b>03</b><div><h2>Which answer is better?</h2>'
                        "<p>One tap helps us improve the adapters.</p></div></div>")
                feedback_choice = gr.Radio(
                    choices=["Base model", "LoRA adapter", "Both good", "Neither good"],
                    label="Your preference",
                    elem_classes="rl-vote",
                )
                feedback_comment = gr.Textbox(
                    label="What could be improved? (optional)",
                    placeholder="Missing ingredients, unclear steps, a better result...",
                    lines=2,
                    max_length=500,
                )
                feedback_button = gr.Button("Send feedback", elem_classes="rl-ghost")
                feedback_status = gr.HTML()

    with gr.Accordion("What’s a LoRA, and what am I comparing?", open=False, elem_classes="rl-explainer"):
        gr.Markdown(LORA_EXPLAINER)
    gr.HTML('<div class="rl-footer"><span>RECIPE LAB &nbsp;/&nbsp; A MODEL COMPARISON DEMO</span>'
            "<span>Built for learning, served with curiosity.</span></div>")

    # ---- Wiring ---------------------------------------------------------------
    compare_outputs = [base_output, lora_output, generation_status, base_stats, lora_stats, download_button]
    gr.on(
        triggers=[compare_button.click, recipe_title.submit],
        fn=compare_models,
        inputs=[recipe_title, ingredients, training_style],
        outputs=compare_outputs,
        api_name="compare_recipes",
    )
    training_style.change(on_style_change, inputs=training_style, outputs=[ingredients, style_note], show_progress="hidden")
    for button, (_, title, ings, style) in zip(pick_buttons, QUICK_PICKS):
        button.click(make_picker(title, ings, style), outputs=[recipe_title, ingredients, training_style],
                     show_progress="hidden")
    surprise_button.click(surprise_me, outputs=[recipe_title, ingredients, training_style], show_progress="hidden")
    clear_button.click(
        clear_comparison,
        outputs=[training_style, recipe_title, ingredients, base_output, lora_output, generation_status,
                 base_stats, lora_stats, download_button, feedback_choice, feedback_comment, feedback_status],
        show_progress="hidden",
    )
    copy_base.click(fn=None, inputs=[base_output], js=COPY_JS)
    copy_lora.click(fn=None, inputs=[lora_output], js=COPY_JS)
    feedback_button.click(save_feedback, inputs=[feedback_choice, feedback_comment],
                          outputs=[feedback_status, feedback_choice, feedback_comment], show_progress="hidden")


if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes"}
    demo.queue().launch(share=share, css=CSS, theme=gr.themes.Base())
