/**
 * CRAG Assistant — Frontend Application
 *
 * 1. Chat engine using SSE for real-time pipeline progress
 * 2. PDF rendering via pdf.js (all pages in a scrollable container)
 * 3. ADVANCED HIGHLIGHTING: Character-offset mapping to find context in body text
 * 4. Page navigation from source reference buttons
 */

/* ─── pdf.js worker ─── */
pdfjsLib.GlobalWorkerOptions.workerSrc =
  "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";

/* ─── DOM refs ─── */
const messagesContainer = document.getElementById("messagesContainer");
const welcomeScreen     = document.getElementById("welcomeScreen");
const chatInput         = document.getElementById("chatInput");
const sendBtn           = document.getElementById("sendBtn");
const pdfViewer         = document.getElementById("pdfViewer");
const pdfLoading        = document.getElementById("pdfLoading");
const pageIndicator     = document.getElementById("pageIndicator");
const resizeHandle      = document.getElementById("resizeHandle");
const chatPanel         = document.getElementById("chatPanel");
const modelToggle       = document.getElementById("modelToggle");
const modelToggleWrap   = document.querySelector(".model-toggle-wrap");

/* ─── State ─── */
let pdfDoc       = null;
let pageWrappers = [];  // { wrapper, canvas, pageNum, textItems, fullPageText }
let isProcessing = false;
const PDF_SCALE  = 1.5;

/* ══════════════════════════════════════════════════════════
   0. MODEL TOGGLE
   ══════════════════════════════════════════════════════════ */

function applyModelMode(mode) {
  const isMock = mode === "MOCK";
  modelToggle.setAttribute("aria-checked", isMock ? "true" : "false");
  modelToggleWrap.setAttribute("data-mode", mode);
}

async function fetchModelMode() {
  try {
    const res = await fetch("/api/model-mode");
    if (!res.ok) throw new Error("status " + res.status);
    const { mode } = await res.json();
    applyModelMode(mode);
  } catch (err) {
    console.warn("Could not fetch model mode:", err);
  }
}

modelToggle.addEventListener("click", async () => {
  const currentlyMock = modelToggle.getAttribute("aria-checked") === "true";
  const nextMode      = currentlyMock ? "LOCAL" : "MOCK";
  applyModelMode(nextMode); // optimistic update
  try {
    const res = await fetch("/api/model-mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: nextMode }),
    });
    if (!res.ok) throw new Error("status " + res.status);
    const { mode } = await res.json();
    applyModelMode(mode); // confirm with server value
  } catch (err) {
    applyModelMode(currentlyMock ? "MOCK" : "LOCAL"); // revert on error
    console.error("Could not switch model mode:", err);
  }
});



/* ══════════════════════════════════════════════════════════
   1. PDF RENDERER
   ══════════════════════════════════════════════════════════ */

async function loadPDF() {
  try {
    const loadingTask = pdfjsLib.getDocument("/api/pdf");
    pdfDoc = await loadingTask.promise;
    pdfLoading.style.display = "none";
    pageIndicator.textContent = `${pdfDoc.numPages} pages`;
    for (let i = 1; i <= pdfDoc.numPages; i++) {
        await renderPage(i);
    }
  } catch (err) {
    console.error("PDF load error:", err);
    pdfLoading.innerHTML = `<span style="color:#c00">Failed to load PDF: ${err.message}</span>`;
  }
}

async function renderPage(pageNum) {
  const page     = await pdfDoc.getPage(pageNum);
  const viewport = page.getViewport({ scale: PDF_SCALE });

  // Wrapper
  const wrapper = document.createElement("div");
  wrapper.className = "pdf-page-wrapper";
  wrapper.dataset.page = pageNum;
  wrapper.style.width  = viewport.width + "px";
  wrapper.style.height = viewport.height + "px";

  // Canvas
  const canvas = document.createElement("canvas");
  const ctx    = canvas.getContext("2d");
  canvas.width  = viewport.width;
  canvas.height = viewport.height;
  wrapper.appendChild(canvas);
  await page.render({ canvasContext: ctx, viewport }).promise;

  // Text layer
  const textContent = await page.getTextContent();
  const textLayerDiv = document.createElement("div");
  textLayerDiv.className = "text-layer";
  textLayerDiv.style.width  = viewport.width + "px";
  textLayerDiv.style.height = viewport.height + "px";
  wrapper.appendChild(textLayerDiv);

  const textItems = [];
  let superNormalizedPageText = "";

  textContent.items.forEach((item) => {
    if (!item.str) return;
    const tx = pdfjsLib.Util.transform(viewport.transform, item.transform);
    const fontSize = Math.abs(tx[3]);
    const x = tx[4];
    const y = tx[5] - fontSize;

    const span = document.createElement("span");
    span.textContent = item.str;
    span.style.cssText = `
      left: ${x}px;
      top: ${y}px;
      font-size: ${fontSize}px;
      position: absolute;
      white-space: pre;
      color: transparent;
      transform-origin: 0% 0%;
    `;
    
    textLayerDiv.appendChild(span);
    
    // Track offsets in super-normalized text (no spaces, no punctuation)
    const cleaned = item.str.toLowerCase().replace(/[^a-z0-9]/g, "");
    const start = superNormalizedPageText.length;
    superNormalizedPageText += cleaned;
    const end = superNormalizedPageText.length;

    textItems.push({ span, text: item.str, start, end });
  });

  pdfViewer.appendChild(wrapper);
  pageWrappers.push({ 
      wrapper, 
      canvas, 
      textLayerDiv, 
      pageNum, 
      textItems, 
      fullPageText: superNormalizedPageText 
  });
}

/* ══════════════════════════════════════════════════════════
   2. ADVANCED HIGHLIGHT SYSTEM (Offset Mapping)
   ══════════════════════════════════════════════════════════ */

const STOP_WORDS = new Set([
  "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "at", "from", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "upon", "of", "in", "on", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could", "shall", "should", "will", "would", "may", "might", "must", "they", "them", "their", "this", "that", "these", "those"
]);

function clearHighlights() {
  pageWrappers.forEach(({ textItems, wrapper }) => {
    textItems.forEach(({ span }) => span.classList.remove("highlight"));
    wrapper.classList.remove("active-source");
  });
}

/**
 * Text normalization to ensure better matching (ignores case, extra whitespace, newlines).
 */
function normalize(str) {
    if (!str) return "";
    return str.toLowerCase().replace(/\s+/g, " ").trim();
}

/**
 * Strips all non-alphanumeric characters for robust sequence matching.
 */
function superNormalize(str) {
    if (!str) return "";
    return str.toLowerCase().replace(/[^a-z0-9]/g, "");
}

/**
 * Surgical highlighting using sequence detection.
 */
function highlightTextOnPage(pageNum, searchText) {
  const pw = pageWrappers.find((p) => p.pageNum === pageNum);
  if (!pw) return;

  // Use super-normalized strings for the search
  const sPage = pw.fullPageText; // This is already cleaned in renderPage
  const sSearch = superNormalize(searchText);

  if (!sSearch || sSearch.length < 10) return;

  let matchedAny = false;

  // Search for the contiguous cleaned snippet
  let matchIdx = sPage.indexOf(sSearch);

  if (matchIdx !== -1) {
      const startChar = matchIdx;
      const endChar = matchIdx + sSearch.length;

      pw.textItems.forEach(item => {
          if (item.start < endChar && item.end > startChar) {
              item.span.classList.add("highlight");
              matchedAny = true;
          }
      });
  } else {
      // Fallback: Keyword sequence density matcher
      highlightFuzzySequence(pw, searchText);
  }

  if (matchedAny) {
    pw.wrapper.classList.add("active-source");
  }
}

/**
 * Adaptive fuzzy matcher that finds regions with high keyword density.
 */
function highlightFuzzySequence(pw, query) {
  const queryTokens = normalize(query).split(" ").filter(t => t.length > 3);
  if (queryTokens.length < 3) return;

  let matchedAny = false;
  
  // Use a sliding window proportional to the query length
  const windowSize = Math.max(15, queryTokens.length * 2); 
  
  for (let i = 0; i < pw.textItems.length - windowSize; i++) {
      let windowText = "";
      for (let j = 0; j < windowSize; j++) {
          windowText += pw.textItems[i+j].text + " ";
      }
      windowText = normalize(windowText);
      
      let hits = 0;
      queryTokens.forEach(t => {
          if (windowText.includes(t)) hits++;
      });
      
      // If density is > 60%
      if (hits / queryTokens.length > 0.6) {
          for (let j = 0; j < windowSize; j++) {
              pw.textItems[i+j].span.classList.add("highlight");
              matchedAny = true;
          }
          // Jump ahead to avoid overlapping highlights of the same paragraph
          i += Math.floor(windowSize / 2);
      }
  }
  
  if (matchedAny) pw.wrapper.classList.add("active-source");
}

function scrollToPage(pageNum) {
  const pw = pageWrappers.find((p) => p.pageNum === pageNum);
  if (!pw) return;
  const viewerRect = pdfViewer.getBoundingClientRect();
  const wrapperRect = pw.wrapper.getBoundingClientRect();
  pdfViewer.scrollTop += wrapperRect.top - viewerRect.top - 24;
}

function navigateToSource(source) {
  clearHighlights();
  const pdfPage = source.page + 1;
  scrollToPage(pdfPage);
  highlightTextOnPage(pdfPage, source.full_text || source.text_snippet);
}

/* ══════════════════════════════════════════════════════════
   3. CHAT ENGINE — SSE-based
   ══════════════════════════════════════════════════════════ */

function hideWelcome() {
  if (welcomeScreen) welcomeScreen.style.display = "none";
}

function addMessage(role, content, sources = []) {
  hideWelcome();

  const msgDiv = document.createElement("div");
  msgDiv.className = `message ${role}`;

  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "CRAG Assistant";

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  
  if (role === "assistant") {
    bubble.innerHTML = marked.parse(content);
  } else {
    bubble.textContent = content;
  }

  msgDiv.appendChild(label);
  msgDiv.appendChild(bubble);

  if (role === "assistant" && sources.length > 0) {
    const refsDiv = document.createElement("div");
    refsDiv.className = "source-references";

    sources.forEach((source) => {
      const btn = document.createElement("button");
      btn.className = "source-btn";
      btn.innerHTML = `<span class="source-btn-icon">📄</span> Page ${source.page + 1}`;
      btn.title = source.text_snippet;
      btn.addEventListener("click", () => {
        refsDiv.querySelectorAll(".source-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        navigateToSource(source);
      });
      refsDiv.appendChild(btn);
    });

    msgDiv.appendChild(refsDiv);
  }

  messagesContainer.appendChild(msgDiv);
  scrollChat();
  return msgDiv;
}

/** Create a live progress card that updates as events arrive. */
function createProgressCard() {
  hideWelcome();

  const card = document.createElement("div");
  card.className = "message assistant";
  card.id = "progressCard";

  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "CRAG Assistant";

  const inner = document.createElement("div");
  inner.className = "progress-card";

  const steps = document.createElement("div");
  steps.className = "progress-steps";
  steps.id = "progressSteps";

  inner.appendChild(steps);
  card.appendChild(label);
  card.appendChild(inner);
  messagesContainer.appendChild(card);
  scrollChat();
  return steps;
}

function removeProgressCard() {
  const card = document.getElementById("progressCard");
  if (card) card.remove();
}

const EVENT_ICONS = {
  decompose_start: { icon: "🧠", cls: "step-running" },
  decompose_done : { icon: "📊", cls: "step-done"    },
  retrieve_start : { icon: "🔍", cls: "step-running" },
  retrieve_done  : { icon: "📦", cls: "step-done"    },
  rerank_start   : { icon: "🎯", cls: "step-running" },
  rerank_done    : { icon: "✨", cls: "step-done"    },
  grade_start    : { icon: "⚖️",  cls: "step-running" },
  grade_chunk    : { icon: "📋", cls: "step-running" },
  grade_result   : null,
  grade_done     : { icon: "✅", cls: "step-done"    },
  generate_start : { icon: "✍️",  cls: "step-running" },
  generate_done  : { icon: "💡", cls: "step-done"    },
  no_context     : { icon: "🚫", cls: "step-warning" },
};

function addOrUpdateStep(stepsContainer, eventName, message, extraClass) {
  const cfg = EVENT_ICONS[eventName];
  if (!cfg) return null;

  let row = stepsContainer.querySelector(`[data-event="${eventName}"]`);
  if (!row) {
    row = document.createElement("div");
    row.className = `progress-step ${extraClass || cfg.cls}`;
    row.dataset.event = eventName;

    const iconEl = document.createElement("span");
    iconEl.className = "step-icon";
    iconEl.textContent = cfg.icon;

    const textEl = document.createElement("span");
    textEl.className = "step-text";

    row.appendChild(iconEl);
    row.appendChild(textEl);
    stepsContainer.appendChild(row);
    scrollChat();
  }

  row.querySelector(".step-text").textContent = message;
  if (extraClass) {
    row.className = `progress-step ${extraClass}`;
  }
  return row;
}

function updateGradeChunkRow(stepsContainer, data) {
  const existing = stepsContainer.querySelector(`[data-event="grade_chunk"]`);
  if (!existing) return;
  existing.querySelector(".step-text").textContent = data.message;
  existing.className = `progress-step ${data.relevant ? "step-relevant" : "step-irrelevant"}`;
  existing.dataset.event = "grade_result_" + data.index;

  const icon = existing.querySelector(".step-icon");
  icon.textContent = data.relevant ? "✅" : "✗";
}

function scrollChat() {
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

async function sendMessage(question) {
  if (isProcessing || !question.trim()) return;

  isProcessing = true;
  sendBtn.disabled = true;
  chatInput.value = "";

  addMessage("user", question);
  const stepsContainer = createProgressCard();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    const reader    = response.body.getReader();
    const decoder  = new TextDecoder();
    let   buffer   = "";
    let   finalData = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      const messages = buffer.split("\n\n");
      buffer = messages.pop();

      for (const msg of messages) {
        if (!msg.trim()) continue;

        let eventName = "message";
        let dataStr   = "";

        for (const line of msg.split("\n")) {
          if (line.startsWith("event: ")) eventName = line.slice(7).trim();
          if (line.startsWith("data: "))  dataStr   = line.slice(6).trim();
        }

        if (!dataStr) continue;
        let payload;
        try { payload = JSON.parse(dataStr); } catch { continue; }

        if (eventName === "progress") {
          const ev = payload.event;

          if (ev === "decompose_start") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          } else if (ev === "decompose_done") {
            addOrUpdateStep(stepsContainer, "decompose_start", payload.message, "step-done");
            const ds = stepsContainer.querySelector("[data-event='decompose_start']");
            if (ds) ds.dataset.event = "decompose_done";

            // Add sub-queries detail list
            if (payload.sub_queries && payload.sub_queries.length > 0) {
              const list = document.createElement("ul");
              list.className = "sub-queries-list";
              payload.sub_queries.forEach((sq) => {
                const li = document.createElement("li");
                li.className = "sub-query-item";
                li.innerHTML = `<span class="sub-query-bullet">└</span> <span>${sq}</span>`;
                list.appendChild(li);
              });
              stepsContainer.appendChild(list);
              scrollChat();
            }
          } else if (ev === "retrieve_start") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          } else if (ev === "retrieve_subquery") {
            addOrUpdateStep(stepsContainer, "retrieve_start", payload.message);
          } else if (ev === "retrieve_done") {
            addOrUpdateStep(stepsContainer, "retrieve_start", payload.message, "step-done");
            const rs = stepsContainer.querySelector("[data-event='retrieve_start']");
            if (rs) rs.dataset.event = "retrieve_done";
          } else if (ev === "rerank_start") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          } else if (ev === "rerank_done") {
            addOrUpdateStep(stepsContainer, "rerank_start", payload.message, "step-done");
            const rs = stepsContainer.querySelector("[data-event='rerank_start']");
            if (rs) rs.dataset.event = "rerank_done";
          } else if (ev === "grade_start") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          } else if (ev === "grade_chunk") {
            addOrUpdateStep(stepsContainer, "grade_chunk", payload.message);
          } else if (ev === "grade_result") {
            updateGradeChunkRow(stepsContainer, payload);
          } else if (ev === "grade_done") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          } else if (ev === "generate_start") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          } else if (ev === "generate_done") {
            addOrUpdateStep(stepsContainer, "generate_start", payload.message, "step-done");
          } else if (ev === "no_context") {
            addOrUpdateStep(stepsContainer, ev, payload.message);
          }

        } else if (eventName === "result") {
          finalData = payload;
        } else if (eventName === "error") {
          addOrUpdateStep(stepsContainer, "no_context", "Error: " + payload.message);
        }
      }
    }

    removeProgressCard();

    if (finalData) {
      addMessage("assistant", finalData.answer, finalData.sources || []);

      if (!finalData.is_idk && finalData.sources && finalData.sources.length > 0) {
        clearHighlights();
        const first = finalData.sources[0];
        setTimeout(() => {
          scrollToPage(first.page + 1);
          highlightTextOnPage(first.page + 1, first.full_text || first.text_snippet);
          const firstBtn = document.querySelector(".source-btn");
          if (firstBtn) firstBtn.classList.add("active");
        }, 300);
      }
    }

  } catch (err) {
    removeProgressCard();
    addMessage("assistant", "An error occurred. Please try again.");
    console.error("Chat error:", err);
  }

  isProcessing = false;
  updateSendBtn();
}

/* ══════════════════════════════════════════════════════════
   4. UI INTERACTIONS
   ══════════════════════════════════════════════════════════ */

function updateSendBtn() {
  sendBtn.disabled = isProcessing || !chatInput.value.trim();
}

chatInput.addEventListener("input", updateSendBtn);
chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(chatInput.value);
  }
});
sendBtn.addEventListener("click", () => sendMessage(chatInput.value));

document.querySelectorAll(".suggestion-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    chatInput.value = chip.dataset.q;
    sendMessage(chip.dataset.q);
  });
});

// Resize handle
let isResizing = false;
resizeHandle.addEventListener("mousedown", (e) => {
  isResizing = true;
  resizeHandle.classList.add("active");
  document.body.style.cursor = "col-resize";
  document.body.style.userSelect = "none";
  e.preventDefault();
});
document.addEventListener("mousemove", (e) => {
  if (!isResizing) return;
  const w = Math.max(300, Math.min(e.clientX, window.innerWidth - 300));
  chatPanel.style.width = w + "px";
  chatPanel.style.flexShrink = "0";
});
document.addEventListener("mouseup", () => {
  if (!isResizing) return;
  isResizing = false;
  resizeHandle.classList.remove("active");
  document.body.style.cursor = "";
  document.body.style.userSelect = "";
});

// Page indicator on scroll
pdfViewer.addEventListener("scroll", () => {
  if (!pdfDoc || pageWrappers.length === 0) return;
  const mid = pdfViewer.getBoundingClientRect().top + pdfViewer.clientHeight / 2;
  let closest = pageWrappers[0];
  let minDist = Infinity;
  pageWrappers.forEach((pw) => {
    const rect = pw.wrapper.getBoundingClientRect();
    const dist = Math.abs(rect.top + rect.height / 2 - mid);
    if (dist < minDist) { minDist = dist; closest = pw; }
  });
  pageIndicator.textContent = `Page ${closest.pageNum} of ${pdfDoc.numPages}`;
});

/* ══════════════════════════════════════════════════════════
   5. INIT
   ══════════════════════════════════════════════════════════ */
loadPDF();
fetchModelMode();
chatInput.focus();
