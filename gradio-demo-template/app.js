// Recipe Lab - static preview interactions (no model; uses sample answers).
const $ = (s, r = document) => r.querySelector(s);
const el = {
  title: $("#title"), ingredients: $("#ingredients"), ingField: $("#ingredients-field"),
  note: $("#style-note"), picks: $("#picks"), compare: $("#compare-btn"), reset: $("#reset"),
  status: $("#status"), outBase: $("#out-base"), outLora: $("#out-lora"), glance: $("#glance"),
  download: $("#download"), send: $("#send"), comment: $("#comment"), thanks: $("#thanks"), toast: $("#toast"),
};
const IDLE = "Choose a quick pick or write your own brief, then compare.";
const NOTES = {
  v1: "<strong>Title and ingredients.</strong> The original training format: give a name and the ingredients you have.",
  v2: "<strong>Title only.</strong> The model invents the ingredients, quantities and steps from just a recipe name.",
  qlora: "<strong>QLoRA.</strong> Uses the title-and-ingredients prompt with the quantized recipe adapter.",
};
const PICKS = [
  { label: "Toffee Brickle", title: "Toffee Brickle", style: "v1", ingredients: "- unsalted soda crackers\n- 3/4 c. packed brown sugar\n- 2 sticks butter\n- 12 oz. bag chocolate chips" },
  { label: "Chocolate Fudge", title: "Chocolate Fudge", style: "v1", ingredients: "- 1/2 c. margarine\n- 1 tall can evaporated milk\n- 4 c. sugar\n- 32 marshmallows\n- 9 oz. bar milk chocolate\n- 2 c. chopped nuts" },
  { label: "Chicken rice casserole", title: "Chicken, Rice, and Tomato Casserole", style: "v2", ingredients: "" },
  { label: "Lemon garlic shrimp pasta", title: "Lemon Garlic Shrimp Pasta", style: "v2", ingredients: "" },
];

const getStyle = () => $('input[name="style"]:checked').value;
const setStyle = (v) => { $(`input[name="style"][value="${v}"]`).checked = true; syncStyle(); };

function toast(msg) {
  el.toast.textContent = msg; el.toast.classList.add("on");
  clearTimeout(toast.t); toast.t = setTimeout(() => el.toast.classList.remove("on"), 2400);
}
function setStatus(html, kind = "") { el.status.className = `rl-status ${kind}`; el.status.innerHTML = `<span>${html}</span>`; }

function metrics(text) {
  const n = (re) => (text.match(re) || []).length;
  return [text.trim().split(/\s+/).filter(Boolean).length, n(/^\s*[-*•]\s+\S/gm), n(/^\s*\d+[.)]\s+\S/gm)];
}
function renderGlance(base = "", lora = "") {
  const has = Boolean(base.trim() || lora.trim());
  const b = metrics(base), l = metrics(lora);
  const rows = ["Words", "Ingredient lines", "Steps"].map((label, i) => {
    const top = Math.max(b[i], l[i], 1);
    const bw = has ? (b[i] / top) * 100 : 0, lw = has ? (l[i] / top) * 100 : 0;
    return `<div class="metric"><span>${label}</span><div class="bars">
      <div class="bar"><i style="width:${bw}%"></i><b>${has ? b[i] : "-"}</b></div>
      <div class="bar l"><i style="width:${lw}%"></i><b>${has ? l[i] : "-"}</b></div></div></div>`;
  }).join("");
  el.glance.innerHTML = `<div class="glance"><div class="glance-head"><strong>At a glance</strong><span>Orange is the base model, purple is the selected adapter</span></div><div class="glance-grid">${rows}</div></div>`;
}

function syncStyle() { el.note.innerHTML = NOTES[getStyle()]; el.ingField.hidden = getStyle() === "v2"; }
function syncButton() { el.compare.disabled = !el.title.value.trim(); }
function fill(p) { el.title.value = p.title; el.ingredients.value = p.ingredients; setStyle(p.style); syncButton(); el.title.focus(); }

function sampleFor(title, style, ingredients) {
  const base = `${title}\n\nA simple version: combine the main ingredients, cook until done, and season to taste. Serve warm.`;
  const list = style !== "v2" && ingredients.trim()
    ? ingredients.trim().split("\n").map((l) => `- ${l.replace(/^[-*•]\s*/, "")}`).join("\n")
    : "- 450 g main ingredient, prepared\n- 1 cup rice or pasta\n- 1 small onion, 2 garlic cloves\n- 2 cups broth\n- 1 tsp salt, pepper and olive oil";
  const lora = `${title}\n\nIngredients\n${list}\n\nDirections\n1. Prep everything: chop, measure and preheat as needed.\n2. Soften the onion in oil, add garlic and seasoning.\n3. Add the main ingredients and liquid, then cook until tender.\n4. Rest for 5 minutes, adjust seasoning, and serve.`;
  return { base, lora };
}

function runCompare() {
  if (el.compare.disabled) { el.title.focus(); toast("Add a recipe title first, or choose a quick pick."); return; }
  const style = getStyle();
  if (style !== "v2" && !el.ingredients.value.trim()) { el.ingredients.focus(); toast("This style needs ingredients. Add a few, or switch to Title only."); return; }
  const { base, lora } = sampleFor(el.title.value.trim(), style, el.ingredients.value);
  el.compare.disabled = true; el.download.disabled = true;
  [el.outBase, el.outLora].forEach((o) => { o.textContent = ""; o.classList.add("loading"); });
  setStatus("Generating the base and LoRA answers...", "working");
  setTimeout(() => setStatus("Almost there, formatting both recipes...", "working"), 900);
  setTimeout(() => {
    [el.outBase, el.outLora].forEach((o) => o.classList.remove("loading"));
    el.outBase.textContent = base; el.outLora.textContent = lora;
    renderGlance(base, lora);
    setStatus("<strong>Comparison ready.</strong> Both answers used the same prompt. Read them side by side, then vote below.", "ready");
    syncButton(); el.download.disabled = false;
  }, 1800);
}

function resetAll() {
  el.title.value = ""; el.ingredients.value = ""; el.comment.value = ""; el.thanks.innerHTML = "";
  document.querySelectorAll('input[name="vote"]').forEach((r) => (r.checked = false));
  [el.outBase, el.outLora].forEach((o) => { o.textContent = ""; o.classList.remove("loading"); });
  renderGlance(); el.download.disabled = true; setStyle("v1"); syncButton(); setStatus(IDLE);
}

// --- wiring -------------------------------------------------------------------
const chip = (label, onClick) => {
  const b = document.createElement("button"); b.type = "button"; b.className = "chip"; b.textContent = label;
  b.addEventListener("click", onClick); el.picks.appendChild(b);
};
PICKS.forEach((p) => chip(p.label, () => fill(p)));
chip("Surprise me", () => fill(PICKS[Math.floor(Math.random() * PICKS.length)]));

document.querySelectorAll('input[name="style"]').forEach((r) => r.addEventListener("change", syncStyle));
el.title.addEventListener("input", syncButton);
el.title.addEventListener("keydown", (e) => { if (e.key === "Enter") runCompare(); });
document.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) runCompare(); });
el.compare.addEventListener("click", runCompare);
el.reset.addEventListener("click", () => { resetAll(); toast("Cleared. Ready for a new recipe."); });

document.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", async () => {
  const text = document.getElementById(b.dataset.copy).textContent.trim();
  if (!text) return toast("Nothing to copy yet. Compare the models first.");
  try { await navigator.clipboard.writeText(text); toast("Copied to clipboard"); }
  catch { toast("Copy failed. Select the text and press Ctrl+C."); }
}));

el.download.addEventListener("click", () => {
  const md = `# Recipe Lab comparison: ${el.title.value}\n\n## Base model\n\n${el.outBase.textContent}\n\n## Recipe LoRA\n\n${el.outLora.textContent}\n`;
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([md], { type: "text/markdown" })), download: "recipe-lab-comparison.md" });
  a.click(); URL.revokeObjectURL(a.href); toast("Comparison downloaded");
});

el.send.addEventListener("click", () => {
  const vote = $('input[name="vote"]:checked');
  if (!vote) { el.thanks.innerHTML = '<div class="rl-thanks warn">Choose which answer you prefer before sending feedback.</div>'; return; }
  el.thanks.innerHTML = '<div class="rl-thanks">Thank you. Your preference was recorded (preview only, not saved).</div>';
  vote.checked = false; el.comment.value = "";
});

fill(PICKS[0]); renderGlance(); setStatus(IDLE);
