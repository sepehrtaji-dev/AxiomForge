const form = document.querySelector("#solve-form");
const problemInput = document.querySelector("#problem");
const charCount = document.querySelector("#char-count");
const solveButton = document.querySelector("#solve-button");
const buttonText = document.querySelector(".button-text");
const errorBox = document.querySelector("#error-box");
const resultSection = document.querySelector("#result-section");
const solutionOutput = document.querySelector("#solution");
const resultModel = document.querySelector("#result-model");
const copyButton = document.querySelector("#copy-button");
const statusDot = document.querySelector("#status-dot");
const statusLabel = document.querySelector("#status-label");

problemInput.addEventListener("input", () => {
  charCount.textContent = `${problemInput.value.length} / 12000`;
});

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("API unavailable");
    const health = await response.json();
    statusDot.classList.add("online");
    statusLabel.textContent = health.model_loaded ? "Engine loaded" : "Engine ready · lazy load";
  } catch {
    statusDot.classList.add("offline");
    statusLabel.textContent = "API unavailable";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const problem = problemInput.value.trim();
  errorBox.hidden = true;
  if (!problem) {
    errorBox.textContent = "Enter a problem before requesting a solution.";
    errorBox.hidden = false;
    return;
  }

  solveButton.disabled = true;
  buttonText.textContent = "Working…";
  solveButton.querySelector(".button-arrow").textContent = "·";
  resultSection.hidden = true;

  try {
    const response = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        problem,
        max_new_tokens: Number(document.querySelector("#max-tokens").value),
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = typeof payload.detail === "string" ? payload.detail : "The request could not be completed.";
      throw new Error(detail);
    }
    solutionOutput.textContent = payload.solution;
    resultModel.textContent = payload.model || "MODEL RESPONSE";
    resultSection.hidden = false;
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    errorBox.textContent = error.message || "Something went wrong. Please try again.";
    errorBox.hidden = false;
  } finally {
    solveButton.disabled = false;
    buttonText.textContent = "Solve problem";
    solveButton.querySelector(".button-arrow").textContent = "↗";
  }
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(solutionOutput.textContent);
    copyButton.textContent = "Copied";
    window.setTimeout(() => { copyButton.textContent = "Copy solution"; }, 1400);
  } catch {
    copyButton.textContent = "Copy unavailable";
  }
});

checkHealth();
