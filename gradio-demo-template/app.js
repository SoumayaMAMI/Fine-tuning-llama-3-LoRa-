const prompt = document.querySelector("#recipe-prompt");
const charCount = document.querySelector("#char-count");
const toast = document.querySelector("#toast");
let toastTimer;

function updateCount() {
  charCount.textContent = `${prompt.value.length} / 500`;
}

function showNotice(message) {
  toast.textContent = message;
  toast.classList.add("visible");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove("visible"), 3800);
}

prompt.addEventListener("input", updateCount);

document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    prompt.value = chip.dataset.prompt;
    updateCount();
    prompt.focus();
  });
});

document.querySelector("#generate-button").addEventListener("click", () => {
  if (!prompt.value.trim()) {
    prompt.focus();
    showNotice("Add a recipe request first, or choose one of the suggestions.");
    return;
  }

  showNotice("This is a front-end preview. Connect your Gradio/Python model function here to generate live comparisons.");
});
