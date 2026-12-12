import base64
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
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

BASE_MODEL_NAME = "unsloth/Llama-3.2-3B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INGREDIENTS_ADAPTER_PATH = PROJECT_ROOT / "lora_adapters" / "recipe-lora-3b-instruct"
TITLE_ONLY_ADAPTER_PATH = PROJECT_ROOT / "lora_adapters" / "recipe-lora-3b-instruct-v2-title-only"
QLORA_ADAPTER_PATH = PROJECT_ROOT / "recipe_qlora_instruct_adapter"  # optional, for comparison with a quantized instruct adapter
INGREDIENTS_STYLE = "Title + ingredients (v1)"
TITLE_ONLY_STYLE = "Title only (v2)"
QLORA_STYLE = "Title + ingredients (QLoRA)"
MAX_NEW_TOKENS = 768
REPETITION_PENALTY = 1.1
MAX_INGREDIENT_LINES = 20
TITLE_ONLY_MARKER = "Choose suitable ingredients"
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1)
GREEDY = dict(do_sample=False)
BULLET = re.compile(r"^\s*[-*•]\s+(.*\S)\s*$")
END_MARKERS = ("directions", "instructions", "method:")

# All visual styling lives in gradio_theme.css (same folder as this file).
_HERE = Path(__file__).parent
CSS = (_HERE / "gradio_theme.css").read_text(encoding="utf-8")
_PHOTO = _HERE / "assets" / "hero.jpg"
if _PHOTO.is_file():  # embed the photo so it works locally, on Colab and on share links
    _data = base64.b64encode(_PHOTO.read_bytes()).decode("ascii")
    CSS = CSS.replace('url("assets/hero.jpg")', f'url("data:image/jpeg;base64,{_data}")')

# Ready-made recipes for the quick-pick buttons: (button label, title, ingredients, style)
QUICK_PICKS = [
    ("Toffee Brickle", "Toffee Brickle",
     "- unsalted soda crackers\n- 3/4 c. packed brown sugar\n- 2 sticks butter\n- 12 oz. bag chocolate chips",
     INGREDIENTS_STYLE),
    ("Chocolate Fudge", "Chocolate Fudge",
     "- 1/2 c. margarine\n- 1 tall can evaporated milk\n- 4 c. sugar\n- 32 marshmallows\n"
     "- 4 sq. baking chocolate\n- 9 oz. bar milk chocolate\n- 12 oz. pkg. semi-sweet chocolate\n"
     "- 1 Tbsp. vanilla\n- 2 c. chopped nuts",
     INGREDIENTS_STYLE),
    ("Chicken rice casserole", "Chicken, Rice, and Tomato Casserole", "", TITLE_ONLY_STYLE),
    ("Lemon garlic shrimp pasta", "Lemon Garlic Shrimp Pasta", "", TITLE_ONLY_STYLE),
    ("Hot Chocolate", "Hot Chocolate",
     "- 1 cup milk\n- 2 tbsp cocoa powder\n- 1 tbsp sugar\n- 1 tsp vanilla extract\n- Whipped cream for topping",
     QLORA_STYLE),
]

# Recipe Lab is designed as a light page; stop Gradio from switching to its own dark mode.
FORCE_LIGHT_JS = """() => {
  const light = () => { if (document.body.classList.contains('dark')) document.body.classList.remove('dark'); };
  light();
  new MutationObserver(light).observe(document.body, { attributes: true, attributeFilter: ['class'] });
}"""

COPY_JS = """(text) => {
  const show = (m) => {
    let t = document.querySelector('.rl-float');
    if (!t) { t = document.createElement('div'); t.className = 'rl-float'; document.body.appendChild(t); }
    t.textContent = m; t.classList.add('on');
    clearTimeout(window.__rlToast); window.__rlToast = setTimeout(() => t.classList.remove('on'), 2400);
  };
  if (!text || !text.trim()) { show('Nothing to copy yet - compare the models first.'); return; }
  navigator.clipboard.writeText(text).then(
    () => show('Copied to clipboard'),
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
    if QLORA_ADAPTER_PATH.is_dir():
        model.load_adapter(
            str(QLORA_ADAPTER_PATH),
            adapter_name="qlora_v1",
            is_trainable=False,
        )
        available_adapters.add("qlora_v1")
    model.eval()
    return model, tokenizer, available_adapters


def is_runaway_list(text, max_items=MAX_INGREDIENT_LINES):
    """True when the ingredient list is clearly looping or far too long."""
    if any(marker in text.lower() for marker in END_MARKERS):
        return False
    items = []
    for line in text.split("\n")[:-1]:  # ignore the unfinished last line
        match = BULLET.match(line)
        if match:
            items.append(match.group(1).lower())
    return len(items) > max_items or len(items) - len(set(items)) >= 2


def repair_runaway(text, keep=10):
    """Keep the title and the first distinct ingredients, then open the directions."""
    head, items, seen = [], [], set()
    for line in text.split("\n"):
        match = BULLET.match(line)
        if match:
            key = match.group(1).lower()
            if key not in seen and len(items) < keep:
                seen.add(key)
                items.append(line.rstrip())
        elif not items:
            head.append(line.rstrip())
    return "\n".join(head).rstrip() + "\n" + "\n".join(items) + "\n\nDirections:\n1."


class RunawayListStop(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length, check_every=8):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.check_every = check_every
        self.triggered = False

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[1] - self.prompt_length
        if not self.triggered and generated % self.check_every == 0:
            text = self.tokenizer.decode(
                input_ids[0, self.prompt_length:], skip_special_tokens=True
            )
            self.triggered = is_runaway_list(text)
        return torch.full(
            (input_ids.shape[0],), self.triggered, dtype=torch.bool, device=input_ids.device
        )


def generate_answer(model, tokenizer, prompt, adapter_name=None):
    title_only = TITLE_ONLY_MARKER in prompt
    gen_kwargs = SAMPLING if title_only else GREEDY
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    input_device = model.get_input_embeddings().weight.device
    if input_device.type == "meta":
        raise RuntimeError(
            "The model input embeddings are on the meta device. "
            "Restart the app after ensuring the model fits in available memory."
        )

    def run(prefix=""):
        encoded = tokenizer(prompt_text + prefix, add_special_tokens=False, return_tensors="pt")
        encoded = {name: tensor.to(input_device) for name, tensor in encoded.items()}
        start = encoded["input_ids"].shape[1]
        guard = RunawayListStop(tokenizer, start) if (title_only and not prefix) else None
        output = model.generate(
            **encoded,
            max_new_tokens=MAX_NEW_TOKENS,
            stopping_criteria=StoppingCriteriaList([guard]) if guard else None,
            **gen_kwargs,
        )
        text = tokenizer.decode(
            output[0, start:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return text, bool(guard and guard.triggered)

    with torch.inference_mode():
        if adapter_name is None:
            adapter_context = model.disable_adapter()
        else:
            model.set_adapter(adapter_name)
            adapter_context = contextlib.nullcontext()
        with adapter_context:
            answer, runaway = run()
            if runaway:
                prefix = repair_runaway(answer)
                tail, _ = run(prefix)
                answer = prefix + tail

    answer = answer.strip()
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
    if style == QLORA_STYLE:
        ingredient_text = (ingredients or "").strip()
        if not ingredient_text:
            raise gr.Error("Add ingredients for the QLoRA training style.")
        return (
            f"Create the recipe '{title}'. Use these ingredients:\n"
            f"{ingredient_text}"
        ), "qlora_v1"
    raise gr.Error("Choose one of the available training styles.")

# Small HTML helpers used by the interface
def status_html(message, kind="idle"):
    return f'<div class="rl-status {kind}"><span>{message}</span></div>'


def style_note_html(style):
    if style == TITLE_ONLY_STYLE:
        if TITLE_ONLY_ADAPTER_PATH.is_dir():
            return ('<div class="rl-note"><strong>Title only.</strong> The model invents the ingredients, '
                    'quantities and steps from just a recipe name.</div>')
        return ('<div class="rl-note warn"><strong>v2 adapter not found.</strong> Train and publish it with '
                '<code>LoRA_training_title_only.ipynb</code>, then restart the app.</div>')
    if style == QLORA_STYLE:
        if QLORA_ADAPTER_PATH.is_dir():
            return ('<div class="rl-note"><strong>QLoRA (instruct).</strong> Uses the instruct prompt format '
                    '(title and ingredients) with adapter <code>recipe-lora-3b-instruct-qlora</code>.</div>')
        return ('<div class="rl-note warn"><strong>QLoRA adapter not found.</strong> Expected at '
                f'<code>{QLORA_ADAPTER_PATH}</code>, then restart the app.</div>')
    return ('<div class="rl-note"><strong>Title and ingredients.</strong> The original training format: '
            'give a name and the ingredients you have.</div>')


def answer_head_html(kind, name, subtitle):
    return (
        f'<div class="answer-head {kind}"><span class="k">{name}</span>'
        f'<h3>{subtitle}</h3></div>'
    )

def _metrics(text):
    text = text or ""
    return (
        len(text.split()),
        len(re.findall(r"^\s*[-*•]\s+\S", text, flags=re.M)),
        len(re.findall(r"^\s*\d+[.)]\s+\S", text, flags=re.M)),
    )

def glance_html(base_text="", lora_text=""):
    """Compare answer length, ingredient lines, and steps with paired bars."""
    has_data = bool((base_text or "").strip() or (lora_text or "").strip())
    base, lora = _metrics(base_text), _metrics(lora_text)
    rows = ""
    for label, b, l in zip(("Words", "Ingredient lines", "Steps"), base, lora):
        top = max(b, l, 1)
        bw, lw = (b / top * 100, l / top * 100) if has_data else (0, 0)
        bv, lv = (b, l) if has_data else ("-", "-")
        rows += (
            f'<div class="metric"><span>{label}</span><div class="bars">'
            f'<div class="bar"><i style="width:{bw:.0f}%"></i><b>{bv}</b></div>'
            f'<div class="bar l"><i style="width:{lw:.0f}%"></i><b>{lv}</b></div>'
            "</div></div>"
        )
    return (
        '<div class="glance"><div class="glance-head"><strong>At a glance</strong>'
        "<span>Orange is the base model, purple is the selected adapter</span></div>"
        f'<div class="glance-grid">{rows}</div></div>'
    )


def export_comparison(title, style, base_answer, lora_answer):
    content = (f"# Recipe Lab comparison: {title}\n\nTraining style: {style}\n\n"
               f"## Base model\n\n{base_answer}\n\n## Recipe LoRA\n\n{lora_answer}\n")
    handle = tempfile.NamedTemporaryFile("w", suffix=".md", prefix="recipe-lab-", delete=False, encoding="utf-8")
    with handle:
        handle.write(content)
    return handle.name



# Event handlers

def compare_models(recipe_title, ingredients, style, progress=gr.Progress()):
    prompt, adapter_name = build_prompt(recipe_title, ingredients, style)
    if adapter_name == "title_only_v2" and not TITLE_ONLY_ADAPTER_PATH.is_dir():
        raise gr.Error(
            "The title-only v2 adapter is not published in the project yet. "
            "Run LoRA_training_title_only.ipynb, publish its adapter, then update the Colab checkout."
        )
    if adapter_name == "qlora_v1" and not QLORA_ADAPTER_PATH.is_dir():
        raise gr.Error(
            f"The QLoRA adapter was not found at {QLORA_ADAPTER_PATH}. "
            "Make sure the adapter folder is in your checkout and restart the app."
        )
    progress(0, desc="Loading the model (only needed the first time)...")
    model, tokenizer, available_adapters = load_model_and_tokenizer()
    if adapter_name not in available_adapters:
        raise gr.Error(f"The selected adapter '{adapter_name}' was not loaded. Restart the app after updating adapters.")
    progress(0.15, desc="Generating the base model answer...")
    base_answer = generate_answer(model, tokenizer, prompt, adapter_name=None)
    progress(0.58, desc="Generating the selected adapter answer...")
    lora_answer = generate_answer(model, tokenizer, prompt, adapter_name=adapter_name)
    progress(1, desc="Comparison ready")
    return (
        base_answer,
        lora_answer,
        status_html("<strong>Comparison ready.</strong> Both answers used the same prompt. Read them side by side, "
                    "then vote below.", "ready"),
        glance_html(base_answer, lora_answer),
        gr.DownloadButton(value=export_comparison(recipe_title, style, base_answer, lora_answer), interactive=True),
    )


def clear_comparison():
    return (
        INGREDIENTS_STYLE, "", "", "", "",
        status_html("Choose a quick pick or write your own brief, then compare."),
        glance_html(),
        gr.DownloadButton(value=None, interactive=False),
        None, "", "",
    )


def on_style_change(style):
    return gr.update(visible=(style != TITLE_ONLY_STYLE)), style_note_html(style)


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
    return '<div class="rl-thanks">Thank you. Your preference and comment were saved.</div>', None, ""

# Interface

HEADER_HTML = """
<nav class="top">
  <a class="wordmark" href="#">Recipe<i>Lab</i></a>
  <div><a href="#try">Try it</a><a href="#about">How it works</a><span class="model">Llama 3.2 3B</span></div>
</nav>
<section class="hero">
  <div>
    <h1>One recipe request <em>Two cooks</em></h1>
    <p>A base Llama model and a recipe-tuned adapter get the exact same brief. Read both side by side and choose the one you would really cook from</p>
    <a class="hero-cta" href="#try">Start cooking &rarr;</a>
    <div class="key"><span>Base model</span><span class="lora">Recipe adapter</span></div>
  </div>
  <figure class="hero-photo" role="img" aria-label="Ingredients and kitchen tools on a kitchen counter"></figure>
</section>
"""

ABOUT_HTML = """
<section class="about" id="about">
  <div><h3>What is a LoRA?</h3><p>A small set of learned adjustments added on top of a frozen model. Only a few million weights are trained on recipe examples, like handing a talented general cook a recipe book to practise from.</p></div>
  <div class="base"><h3>The base model</h3><p>Llama 3.2 3B Instruct exactly as released. It answers with general-purpose knowledge and has not been fine-tuned on this recipe training split.</p></div>
  <div class="lora"><h3>The adapters</h3><p>Version 1 uses a title and ingredients, Version 2 writes from a title alone, and QLoRA uses a 4-bit base model during adapter training.</p></div>
</section>
"""

FOOTER_HTML = (
    '<footer class="footer"><a class="wordmark" href="#">Recipe<i>Lab</i></a>'
    "<span>A base model against a fine-tuned adapter, on the same prompt.</span></footer>"
)

with gr.Blocks(title="Recipe Lab: Base vs LoRA") as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row(elem_classes=["sec"], elem_id="try"):
        with gr.Column(elem_classes=["bd"]):
            gr.HTML('<h2>The brief</h2><p>Pick how to ask, name the recipe, list what you have</p>')
            with gr.Row(elem_classes=["brief-form"]):
                with gr.Column(elem_classes=["field", "style-field"]):
                    gr.HTML('<span class="lab">Style</span>')
                    training_style = gr.Radio(
                        choices=[INGREDIENTS_STYLE, TITLE_ONLY_STYLE, QLORA_STYLE],
                        value=INGREDIENTS_STYLE,
                        show_label=False,
                        elem_classes="rl-styles",
                    )
                    style_note = gr.HTML(style_note_html(INGREDIENTS_STYLE))
                with gr.Column(elem_classes=["field", "title-field"]):
                    recipe_title = gr.Textbox(
                        label="Recipe title",
                        value="Toffee Brickle",
                        placeholder="e.g. Chicken, Rice, and Tomato Casserole",
                        max_length=150,
                    )
                    gr.HTML('<span class="lab">Recipe ideas</span>')
                    with gr.Row(elem_classes=["chips"]):
                        pick_buttons = [
                            gr.Button(label, elem_classes="chip", size="sm")
                            for label, *_ in QUICK_PICKS
                        ]
                        surprise_button = gr.Button("Surprise me", elem_classes="chip", size="sm")
                with gr.Column(elem_classes=["field", "ingredients-field"]):
                    ingredients = gr.Textbox(
                        label="Ingredients, one per line",
                        value=QUICK_PICKS[0][2],
                        placeholder="- chicken breast\n- rice\n- tomatoes",
                        lines=5,
                        max_lines=8,
                        max_length=1500,
                    )

            with gr.Row(elem_classes=["actions"]):
                compare_button = gr.Button("Compare both models", variant="primary", elem_classes="cta")
                clear_button = gr.Button("Start over", elem_classes="ghost")
            gr.HTML('<p class="hint">Press Enter in the title box to compare. The model loads on the first request.</p>')

    with gr.Row(elem_classes=["sec"], elem_id="compare"):
        with gr.Column(elem_classes=["bd"]):
            gr.HTML('<h2>Side by side</h2><p>Both answers come from exactly the same prompt.</p>')
            generation_status = gr.HTML(status_html("Choose a quick pick or write your own brief, then compare."))
            with gr.Row(equal_height=True, elem_classes=["spread"]):
                with gr.Column(elem_classes=["spread-card", "b"], min_width=290):
                    gr.HTML(answer_head_html("base", "Base model", "Llama 3.2 as released"))
                    base_output = gr.Markdown(value="", line_breaks=True, elem_classes=["answer-content", "rl-base-answer"])
                    copy_base = gr.Button("Copy answer", elem_classes="ghost")
                with gr.Column(elem_classes=["spread-card", "l"], min_width=290):
                    gr.HTML(answer_head_html("lora", "Recipe adapter", "Selected fine-tuned model"))
                    lora_output = gr.Markdown(value="", line_breaks=True, elem_classes=["answer-content", "rl-lora-answer"])
                    copy_lora = gr.Button("Copy answer", elem_classes="ghost")
            glance = gr.HTML(glance_html())
            download_button = gr.DownloadButton(
                "Download comparison",
                value=None,
                interactive=False,
                elem_classes="ghost",
            )

    with gr.Row(elem_classes=["sec", "verdict-section"]):
        with gr.Column(elem_classes=["bd"]):
            gr.HTML('<h2>The verdict</h2><p>One tap helps us improve the adapters.</p>')
            gr.HTML('<div class="verdict-intro">I would cook from</div>')
            feedback_choice = gr.Radio(
                choices=["Base model", "LoRA adapter", "Both good", "Neither good"],
                label=None,
                show_label=False,
                elem_classes="rl-vote",
            )
            with gr.Row(elem_classes=["feedback-row"]):
                feedback_comment = gr.Textbox(
                    label="What could be improved? (optional)",
                    placeholder="Missing ingredients, unclear steps, a better result...",
                    lines=2,
                    max_length=500,
                    elem_classes="comment",
                )
                feedback_button = gr.Button("Send", elem_classes="cta")
            feedback_status = gr.HTML()

    gr.HTML(ABOUT_HTML)
    gr.HTML(FOOTER_HTML)

    demo.load(fn=None, js=FORCE_LIGHT_JS)

    # ---- Wiring ---------------------------------------------------------------
    compare_outputs = [base_output, lora_output, generation_status, glance, download_button]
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
                 glance, download_button, feedback_choice, feedback_comment, feedback_status],
        show_progress="hidden",
    )
    copy_base.click(fn=None, inputs=[base_output], js=COPY_JS)
    copy_lora.click(fn=None, inputs=[lora_output], js=COPY_JS)
    feedback_button.click(save_feedback, inputs=[feedback_choice, feedback_comment],
                          outputs=[feedback_status, feedback_choice, feedback_comment], show_progress="hidden")


if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes"}
    demo.queue().launch(share=share, css=CSS, theme=gr.themes.Base())