(function () {
  "use strict";

  const jobId = window.STUDIO_JOB_ID;
  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.getAttribute("content") || "";

  // Renders Chart.js visualizations for column missingness and target balance/types.
  function initCharts() {
    if (typeof Chart === "undefined") return;
    const chartData = window.STUDIO_CHART_DATA || {};
    const imbalance = window.STUDIO_TARGET_IMBALANCE;

    const missingCanvas = document.getElementById("missingChart");
    if (missingCanvas && chartData.missing_by_column && chartData.missing_by_column.length) {
      new Chart(missingCanvas, {
        type: "bar",
        data: {
          labels: chartData.missing_by_column.map((d) => d.column),
          datasets: [{
            label: "Missing %",
            data: chartData.missing_by_column.map((d) => d.missing_pct),
            backgroundColor: chartData.missing_by_column.map((d) =>
              d.missing_pct > 40 ? "#dc2626" : d.missing_pct > 5 ? "#d97706" : "#2563eb"
            ),
          }],
        },
        options: {
          responsive: true,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: true, max: 100 } },
        },
      });
    }

    const secondaryCanvas = document.getElementById("secondaryChart");
    if (secondaryCanvas) {
      if (imbalance && imbalance.classes && imbalance.classes.length) {
        new Chart(secondaryCanvas, {
          type: "doughnut",
          data: {
            labels: imbalance.classes.map((c) => c.label),
            datasets: [{
              data: imbalance.classes.map((c) => c.count),
              backgroundColor: ["#2563eb", "#d97706", "#16a34a", "#64748b", "#dc2626"],
            }],
          },
          options: { responsive: true },
        });
      } else if (chartData.type_counts) {
        new Chart(secondaryCanvas, {
          type: "doughnut",
          data: {
            labels: ["Numeric", "Categorical"],
            datasets: [{
              data: [chartData.type_counts.numeric || 0, chartData.type_counts.categorical || 0],
              backgroundColor: ["#2563eb", "#64748b"],
            }],
          },
          options: { responsive: true },
        });
      }
    }
  }

  // Filters the Phase 1 column profile table by search input and category buttons.
  function initColumnFilters() {
    const searchInput = document.getElementById("columnSearchInput");
    const filterButtons = document.querySelectorAll("[data-column-filter]");
    const rows = document.querySelectorAll("[data-column-row]");
    let activeFilter = "all";
    let query = "";

    function updateRows() {
      rows.forEach((row) => {
        const name = (row.getAttribute("data-col-name") || "").toLowerCase();
        const type = row.getAttribute("data-col-type") || "";
        const hasWarning = row.getAttribute("data-has-warning") === "true";

        const matchText = name.includes(query);
        let matchTab = true;
        if (activeFilter === "warning") matchTab = hasWarning;
        if (activeFilter === "numeric") matchTab = type === "numeric";
        if (activeFilter === "categorical") matchTab = type === "categorical";
        row.classList.toggle("d-none", !(matchText && matchTab));
      });
    }

    filterButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        filterButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeFilter = btn.getAttribute("data-column-filter") || "all";
        updateRows();
      });
    });

    if (searchInput) {
      searchInput.addEventListener("input", () => {
        query = searchInput.value.trim().toLowerCase();
        updateRows();
      });
    }
  }

  // Wires Accept/Reject toggles, Technique dropdowns, RAG Explain buttons, and Pipeline Apply.
  function initRecommendations() {
    const decisions = {};
    document.querySelectorAll("[data-rec-row]").forEach((row) => {
      const id = row.getAttribute("data-rec-id");
      const select = row.querySelector(".rec-technique-select");
      const rejectedBtn = row.querySelector('[data-status="rejected"]');
      const isRejected = rejectedBtn && rejectedBtn.classList.contains("active");
      decisions[id] = {
        status: isRejected ? "rejected" : "accepted",
        selected_technique: select ? select.value : "none",
      };
    });

    document.querySelectorAll(".rec-status-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-rec-id");
        const status = btn.getAttribute("data-status");
        const row = btn.closest("[data-rec-row]");
        const sel = row.querySelector(".rec-technique-select");
        row.querySelectorAll(".rec-status-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        decisions[id].status = status;
        if (status === "rejected" && sel) {
          sel.value = "none";
          decisions[id].selected_technique = "none";
          row.classList.add("opacity-50");
        } else {
          row.classList.remove("opacity-50");
          if (sel && sel.value === "none" && sel.options.length > 0) {
            sel.value = sel.options[0].value;
            decisions[id].selected_technique = sel.value;
          }
        }
      });
    });

    document.querySelectorAll(".rec-technique-select").forEach((sel) => {
      sel.addEventListener("change", () => {
        const id = sel.getAttribute("data-rec-id");
        const row = sel.closest("[data-rec-row]");
        const isNone = sel.value === "none";
        decisions[id].selected_technique = sel.value;
        decisions[id].status = isNone ? "rejected" : "accepted";
        row.querySelectorAll(".rec-status-btn").forEach((b) => {
          const targetStatus = b.getAttribute("data-status");
          b.classList.toggle("active", isNone ? targetStatus === "rejected" : targetStatus === "accepted");
        });
        row.classList.toggle("opacity-50", isNone);
      });
    });

    document.querySelectorAll(".explain-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-rec-id");
        const target = document.getElementById("explain-" + id);
        target.classList.remove("d-none");
        target.textContent = "Loading RAG explanation...";
        try {
          const resp = await fetch("/job/" + jobId + "/explain", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
            body: JSON.stringify({ rec_id: id }),
          });
          const data = await resp.json();
          target.textContent = data.ok ? data.explanation : data.error || "Could not explain.";
        } catch {
          target.textContent = "Network error while fetching explanation.";
        }
      });
    });

    const applyBtn = document.getElementById("applyPipelineBtn");
    const applySpinner = document.getElementById("applySpinner");
    const applyErrorBox = document.getElementById("applyErrorBox");
    if (applyBtn) {
      applyBtn.addEventListener("click", async () => {
        applyErrorBox.classList.add("d-none");
        applyBtn.disabled = true;
        applySpinner.classList.remove("d-none");
        try {
          const resp = await fetch("/job/" + jobId + "/apply", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
            body: JSON.stringify({ decisions }),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            applyErrorBox.textContent = data.error || "Failed to execute pipeline.";
            applyErrorBox.classList.remove("d-none");
          } else {
            window.location.reload();
          }
        } catch {
          applyErrorBox.textContent = "Unexpected network error executing pipeline.";
          applyErrorBox.classList.remove("d-none");
        } finally {
          applyBtn.disabled = false;
          applySpinner.classList.add("d-none");
        }
      });
    }
  }

  // Wires the 'Ask about your dataset' RAG/Gemini chat form.
  function initDatasetChat() {
    const chatForm = document.getElementById("chatForm");
    const input = document.getElementById("chatQuestionInput");
    const messages = document.getElementById("chatMessages");
    if (!chatForm || !input || !messages) return;

    function appendBubble(role, text) {
      const div = document.createElement("div");
      div.className = "mb-2 p-2 rounded " + (role === "user" ? "bg-white border" : "bg-primary-subtle");
      div.style.whiteSpace = "pre-line";
      div.innerHTML = "<strong class='small d-block'>" + (role === "user" ? "You" : "Studio Assistant") + "</strong>";
      const span = document.createElement("span");
      span.className = "small";
      span.textContent = text;
      div.appendChild(span);
      messages.appendChild(div);
      messages.scrollTop = messages.scrollHeight;
    }

    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = input.value.trim();
      if (!q) return;
      appendBubble("user", q);
      input.value = "";
      try {
        const resp = await fetch("/job/" + jobId + "/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
          body: JSON.stringify({ question: q }),
        });
        const data = await resp.json();
        appendBubble("assistant", data.ok ? data.answer : data.error || "Error answering question.");
      } catch {
        appendBubble("assistant", "Network error reaching assistant endpoint.");
      }
    });
  }

  initCharts();
  initColumnFilters();
  initRecommendations();
  initDatasetChat();
})();
