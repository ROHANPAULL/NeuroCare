// 3D U-Net Brain Tumor Segmentation - Results Viewer

// DOM Elements
const tabBtns = document.querySelectorAll(".tab-btn");
const modal = document.getElementById("image-modal");
const modalImage = document.getElementById("modal-image");
const modalCaption = document.getElementById("modal-caption");
const modalClose = document.querySelector(".modal-close");
const modalOverlay = document.querySelector(".modal-overlay");

// Load everything on page load
document.addEventListener("DOMContentLoaded", () => {
  loadResults();
  loadPlots();
  loadModelSummary("unet3d");
  loadWinnerStats();
});

// Model tabs
tabBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    tabBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const modelName = btn.dataset.model;
    await loadModelSummary(modelName);
  });
});

// Modal controls
modalClose.addEventListener("click", closeModal);
modalOverlay.addEventListener("click", closeModal);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeModal();
});

function openModal(src, title) {
  modalImage.src = src;
  modalCaption.textContent = title;
  modal.classList.add("active");
  document.body.style.overflow = "hidden";
}

function closeModal() {
  modal.classList.remove("active");
  document.body.style.overflow = "";
}

// Load winner stats
async function loadWinnerStats() {
  try {
    const response = await fetch("/api/winner");
    const winner = await response.json();

    if (winner.name) {
      document.getElementById("winner-name").textContent = winner.display_name;
      document.getElementById("winner-dice").textContent =
        winner.best_dice.toFixed(4);
      document.getElementById("winner-wt").textContent =
        winner.best_wt.toFixed(4);
      document.getElementById("winner-tc").textContent =
        winner.best_tc.toFixed(4);
      document.getElementById("winner-et").textContent =
        winner.best_et.toFixed(4);

      if (winner.improvement) {
        document.getElementById(
          "winner-improvement"
        ).textContent = `📈 ${winner.improvement.toFixed(
          2
        )}% improvement over baseline (3D U-Net)`;
      }
    }
  } catch (error) {
    console.error("Winner stats error:", error);
    document.getElementById("winner-name").textContent = "Error loading";
  }
}

// Load results table
async function loadResults() {
  try {
    const response = await fetch("/api/results");
    const results = await response.json();

    const container = document.getElementById("results-table-container");

    if (results.table && results.table.length > 0) {
      const headers = Object.keys(results.table[0]);

      container.innerHTML = `
                <table class="results-table">
                    <thead>
                        <tr>
                            ${headers.map((h) => `<th>${h}</th>`).join("")}
                        </tr>
                    </thead>
                    <tbody>
                        ${results.table
                          .map(
                            (row) => `
                            <tr class="${
                              row.Model.includes("Hybrid") ? "highlight" : ""
                            }">
                                ${headers
                                  .map((h) => `<td>${row[h]}</td>`)
                                  .join("")}
                            </tr>
                        `
                          )
                          .join("")}
                    </tbody>
                </table>
            `;
    } else {
      container.innerHTML =
        '<p class="empty-text">No results available yet.</p>';
    }
  } catch (error) {
    console.error("Results error:", error);
    document.getElementById("results-table-container").innerHTML =
      '<p class="empty-text">Error loading results.</p>';
  }
}

// Load all plots
async function loadPlots() {
  try {
    const response = await fetch("/api/plots");
    const plots = await response.json();

    // Training curves (main comparison)
    const trainingCurves = plots.filter(
      (p) =>
        p.name === "training_curves.png" || p.name === "dice_per_region.png"
    );
    renderPlots("training-curves", trainingCurves);

    // Comparison plots
    const comparisonPlots = plots.filter(
      (p) =>
        p.name === "dice_comparison.png" ||
        p.name === "boxplot_metrics.png" ||
        p.name === "results_table.png"
    );
    renderPlots("comparison-plots", comparisonPlots);

    // Individual model plots
    const modelPlots = plots.filter((p) => p.type === "model");
    renderPlots("model-plots", modelPlots);
  } catch (error) {
    console.error("Plots error:", error);
  }
}

function renderPlots(containerId, plots) {
  const container = document.getElementById(containerId);

  if (!plots || plots.length === 0) {
    container.innerHTML = '<p class="empty-text">No plots available</p>';
    return;
  }

  container.innerHTML = plots
    .map(
      (plot) => `
        <div class="plot-item" onclick="openModal('${
          plot.path
        }', '${formatPlotName(plot.name)}')">
            <img src="${plot.path}" alt="${plot.name}" loading="lazy">
            <div class="plot-title">${formatPlotName(plot.name)}</div>
        </div>
    `
    )
    .join("");
}

// Load model summary
async function loadModelSummary(modelName) {
  const summaryEl = document.getElementById("model-summary");
  summaryEl.textContent = "Loading...";

  try {
    const response = await fetch(`/api/model_info/${modelName}`);
    const data = await response.json();

    if (data.summary) {
      summaryEl.textContent = data.summary;
    } else {
      summaryEl.textContent = "Model summary not available.";
    }
  } catch (error) {
    console.error("Model info error:", error);
    summaryEl.textContent = "Error loading model summary.";
  }
}

// Utility functions
function formatPlotName(filename) {
  return filename
    .replace(".png", "")
    .replace(".jpg", "")
    .replace(/_/g, " ")
    .split(" ")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}
