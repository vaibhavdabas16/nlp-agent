// Vanilla JS, no build step, no external dependencies — deliberately
// matches the backend's "no frameworks" ethos.

const analyzeForm = document.getElementById("analyze-form");
const tickerInput = document.getElementById("ticker-input");
const analyzeBtn = document.getElementById("analyze-btn");
const progressList = document.getElementById("progress-list");
const errorBanner = document.getElementById("error-banner");
const memoOutput = document.getElementById("memo-output");

const searchForm = document.getElementById("search-form");
const searchResults = document.getElementById("search-results");

// ── Tiny markdown -> HTML renderer ──────────────────────────────────────────
// Handles exactly what Step 6's prompt produces: #/##/### headings, **bold**,
// [text](url) links, "- " bullet lists, and paragraphs. Not a general
// markdown parser — deliberately scoped to this memo's known shape.
function renderMarkdown(md) {
  const escapeHtml = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const inline = (line) => {
    let out = escapeHtml(line);
    out = out.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, text, url) => {
      const safeUrl = /^https?:\/\//i.test(url) ? url : "#";
      return `<a href="${safeUrl}" target="_blank" rel="noopener noreferrer">${text}</a>`;
    });
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    return out;
  };

  const lines = md.split("\n");
  const html = [];
  let inList = false;

  const closeList = () => {
    if (inList) {
      html.push("</ul>");
      inList = false;
    }
  };

  for (const raw of lines) {
    const line = raw.trimEnd();

    if (!line.trim()) {
      closeList();
      continue;
    }
    if (line.startsWith("### ")) {
      closeList();
      html.push(`<h3>${inline(line.slice(4))}</h3>`);
    } else if (line.startsWith("## ")) {
      closeList();
      html.push(`<h2>${inline(line.slice(3))}</h2>`);
    } else if (line.startsWith("# ")) {
      closeList();
      html.push(`<h1>${inline(line.slice(2))}</h1>`);
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      if (!inList) {
        html.push("<ul>");
        inList = true;
      }
      html.push(`<li>${inline(line.slice(2))}</li>`);
    } else {
      closeList();
      html.push(`<p>${inline(line)}</p>`);
    }
  }
  closeList();
  return html.join("\n");
}

// ── Analyze flow ─────────────────────────────────────────────────────────────

const STEP_LABELS = [
  "Normalizing ticker",
  "Fetching SEC filings",
  "Extracting risk factors",
  "Diffing risks across years",
  "Searching news for new risks",
  "Synthesizing memo",
];

function buildProgressList() {
  progressList.innerHTML = "";
  STEP_LABELS.forEach((label, i) => {
    const li = document.createElement("li");
    li.id = `step-${i + 1}`;
    li.innerHTML = `
      <span class="step-icon pending">○</span>
      <span class="step-row">
        <span class="step-label">${label}</span>
        <span class="step-elapsed"></span>
        <span class="step-summary"></span>
      </span>
    `;
    progressList.appendChild(li);
  });
  progressList.hidden = false;
}

function setStepState(stepNum, state, { elapsed, summary, warning } = {}) {
  const li = document.getElementById(`step-${stepNum}`);
  if (!li) return;
  const icon = li.querySelector(".step-icon");
  const elapsedEl = li.querySelector(".step-elapsed");
  const summaryEl = li.querySelector(".step-summary");

  icon.className = `step-icon ${state}`;
  icon.textContent = { active: "●", ok: "✓", error: "✗", pending: "○" }[state];

  if (elapsed !== undefined) elapsedEl.textContent = `${elapsed}s`;
  if (summary) summaryEl.textContent = `→ ${summary}`;
  if (warning) summaryEl.textContent = `⚠ ${warning}`;
}

function showError(message, tip) {
  errorBanner.hidden = false;
  errorBanner.textContent = tip ? `${message}  ${tip}` : message;
}

async function runAnalysis(ticker) {
  errorBanner.hidden = true;
  memoOutput.hidden = true;
  memoOutput.innerHTML = "";
  buildProgressList();
  analyzeBtn.disabled = true;

  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `Request failed (${resp.status})`);
    }
    const { job_id } = await resp.json();

    const source = new EventSource(`/api/analyze/${job_id}/events`);

    source.onmessage = (evt) => {
      const data = JSON.parse(evt.data);

      if (data.type === "step_start") {
        setStepState(data.step, "active");
      } else if (data.type === "step_done") {
        setStepState(data.step, "ok", {
          elapsed: data.elapsed_s,
          summary: data.summary,
          warning: data.warning,
        });
      } else if (data.type === "fatal") {
        if (data.step) setStepState(data.step, "error");
        showError(data.error, data.tip);
        analyzeBtn.disabled = false;
        source.close();
      } else if (data.type === "complete") {
        memoOutput.hidden = false;
        memoOutput.innerHTML = renderMarkdown(data.memo_markdown || "*No memo produced.*");
        if (data.errors && data.errors.length) {
          const warn = document.createElement("div");
          warn.className = "banner banner-warning";
          warn.textContent = `Warnings: ${data.errors.join(" · ")}`;
          memoOutput.prepend(warn);
        }
        analyzeBtn.disabled = false;
        source.close();
      }
    };

    source.onerror = () => {
      // EventSource fires this on a clean server-side close too; only treat
      // it as a real failure if we never got a terminal event.
      if (!memoOutput.hidden || !errorBanner.hidden) return;
      showError("Connection to the server was lost mid-analysis.");
      analyzeBtn.disabled = false;
      source.close();
    };
  } catch (err) {
    showError(err.message);
    analyzeBtn.disabled = false;
  }
}

analyzeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const ticker = tickerInput.value.trim();
  if (ticker) runAnalysis(ticker);
});

// ── Search flow ──────────────────────────────────────────────────────────────

function renderSearchResults(results) {
  searchResults.innerHTML = "";
  if (!results.length) {
    searchResults.innerHTML = `<li class="hint">No matches.</li>`;
    return;
  }
  for (const r of results) {
    const li = document.createElement("li");
    const verdict = r.verdict || "n/a";
    li.innerHTML = `
      <div class="result-meta">
        <span class="ticker">${r.ticker}</span>
        <span>${r.company_name} — FY${r.filing_year || "?"}</span>
        <span class="verdict">${verdict}</span>
      </div>
      <div class="result-label"></div>
      <div class="result-summary"></div>
    `;
    li.querySelector(".result-label").textContent = r.label;
    li.querySelector(".result-summary").textContent = r.summary || "";
    searchResults.appendChild(li);
  }
}

searchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = document.getElementById("search-keyword").value.trim();
  if (!q) return;
  const verdict = document.getElementById("search-verdict").value;
  const year = document.getElementById("search-year").value.trim();

  const params = new URLSearchParams({ q });
  if (verdict) params.set("verdict", verdict);
  if (year) params.set("year", year);

  const resp = await fetch(`/api/search?${params.toString()}`);
  const results = await resp.json();
  renderSearchResults(results);
});
