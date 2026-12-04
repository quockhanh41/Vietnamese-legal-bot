/**
 * Vietnamese Legal Knowledge Bot — Modern Web UI Controller
 * Connects to FastAPI SSE (/api/chat/stream), /api/documents, /api/stats,
 * /api/timeline/effective, /api/article/history, and /ready.
 */

const params = new URLSearchParams(window.location.search);
const API_BASE = (
  params.get("api") ||
  window.LEGAL_BOT_API_URL ||
  ""
).replace(/\/$/, "");

// --- State ---
const state = {
  sessionId: crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}`,
  streaming: false,
  docPage: 1,
  docsLoaded: false,
  graphLoaded: false,
};

// --- DOM refs ---
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const sidebar = $("#sidebar");
const sidebarBackdrop = $("#sidebar-backdrop");
const welcomeHero = $("#welcome-hero");
const messagesList = $("#messages-list");
const chatScroll = $("#chat-scroll");
const chatForm = $("#chat-form");
const questionInput = $("#question-input");
const sendBtn = $("#send-btn");
const adaptiveToggle = $("#adaptive-toggle");
const pageHeading = $("#page-heading");

// --- Theme Toggle (default: bright light mode, optional dark toggle) ---
const metaScheme = document.querySelector('meta[name="color-scheme"]');

function getRenderedScheme() {
  const stored = safeGetStorage("color-scheme");
  return stored === "dark" ? "dark" : "light";
}

function safeGetStorage(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function applySchemeMeta(value) {
  if (metaScheme) metaScheme.content = value === "dark" ? "dark" : "light";
}

$("#theme-toggle")?.addEventListener("click", () => {
  const target = getRenderedScheme() === "dark" ? "light" : "dark";
  try {
    localStorage.setItem("color-scheme", target);
  } catch {}
  applySchemeMeta(target);
});

window.addEventListener("storage", (e) => {
  if (e.key === "color-scheme") applySchemeMeta(e.newValue ?? "light");
});

// --- Mobile Sidebar Drawer ---
function toggleSidebar(open) {
  sidebar.classList.toggle("is-open", open);
  sidebarBackdrop.hidden = !open;
}
$("#open-sidebar-btn")?.addEventListener("click", () => toggleSidebar(true));
$("#close-sidebar-btn")?.addEventListener("click", () => toggleSidebar(false));
sidebarBackdrop?.addEventListener("click", () => toggleSidebar(false));

// --- Tab Navigation ---
const TAB_TITLES = {
  chat: "Tra cứu & Hỏi đáp Pháp luật",
  documents: "Kho văn bản pháp luật",
  graph: "Hiệu lực & Đồ thị trích dẫn chéo",
};

$$(".nav-item[data-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    $$(".nav-item[data-tab]").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
    });
    $$(".tab-panel").forEach((panel) => {
      const active = panel.id === `tab-${tab}`;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
    pageHeading.textContent = TAB_TITLES[tab] || "LegalBot VN";
    toggleSidebar(false);

    if (tab === "documents" && !state.docsLoaded) loadDocuments(1);
    if (tab === "graph" && !state.graphLoaded) loadGraphOverview();
  });
});

// --- New Chat ---
$("#new-chat-btn")?.addEventListener("click", () => {
  if (state.streaming) return;
  state.sessionId = crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}`;
  messagesList.replaceChildren();
  welcomeHero.hidden = false;
  questionInput.focus();
  // Switch back to chat tab if needed
  document.querySelector('.nav-item[data-tab="chat"]')?.click();
});

// --- Safe Markdown Rendering (escape-first + native Sanitizer API when available) ---
const ALLOWED_ELEMENTS = ["p", "br", "strong", "em", "code", "h3", "h4", "ul", "ol", "li", "span", "a"];
const ALLOWED_ATTRIBUTES = ["class", "href", "title"];

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function extractCitedIndices(text) {
  const cited = new Set();
  for (const m of String(text || "").matchAll(/(?:\[(\d+)\]|【(\d+)】)/g)) {
    const n = Number(m[1] || m[2]);
    if (Number.isFinite(n)) cited.add(n);
  }
  return cited;
}

function renderInlineMarkdown(escaped, msgUid = "", citationTitles = null) {
  return escaped
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>")
    .replace(/(?:\[(\d+)\]|【(\d+)】)/g, (_, a, b) => {
      const idx = a || b;
      const tip = citationTitles?.get(Number(idx)) || `Xem căn cứ pháp lý [${idx}]`;
      const href = msgUid ? `#cite-${msgUid}-${idx}` : "#";
      return `<a href="${href}" class="cite-inline" title="${escapeHtml(tip)}">[${idx}]</a>`;
    });
}

function markdownToSafeHtml(md, msgUid = "", citationTitles = null) {
  const lines = escapeHtml(md).split(/\r?\n/);
  const out = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { out.push("</ul>"); inUl = false; }
    if (inOl) { out.push("</ol>"); inOl = false; }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeLists();
      continue;
    }
    if (line.startsWith("### ")) {
      closeLists();
      out.push(`<h3>${renderInlineMarkdown(line.slice(4), msgUid, citationTitles)}</h3>`);
    } else if (line.startsWith("## ")) {
      closeLists();
      out.push(`<h3>${renderInlineMarkdown(line.slice(3), msgUid, citationTitles)}</h3>`);
    } else if (line.startsWith("#### ")) {
      closeLists();
      out.push(`<h4>${renderInlineMarkdown(line.slice(5), msgUid, citationTitles)}</h4>`);
    } else if (/^[-*•]\s+/.test(line)) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${renderInlineMarkdown(line.replace(/^[-*•]\s+/, ""), msgUid, citationTitles)}</li>`);
    } else if (/^\d+\.\s+/.test(line)) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push(`<li>${renderInlineMarkdown(line.replace(/^\d+\.\s+/, ""), msgUid, citationTitles)}</li>`);
    } else {
      closeLists();
      out.push(`<p>${renderInlineMarkdown(line, msgUid, citationTitles)}</p>`);
    }
  }
  closeLists();
  return out.join("");
}

function setSafeHtml(el, html) {
  if ("setHTML" in Element.prototype) {
    el.setHTML(html, { sanitizer: { elements: ALLOWED_ELEMENTS, attributes: ALLOWED_ATTRIBUTES } });
  } else {
    // html is strictly generated from escapeHtml() + allowlisted tags above
    el.innerHTML = html;
  }
}

// --- Auto-resize textarea & Enter submit ---
questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`;
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

// Sample prompt cards
$$(".prompt-card").forEach((card) => {
  card.addEventListener("click", () => {
    const q = card.dataset.prompt;
    if (!q || state.streaming) return;
    questionInput.value = q;
    chatForm.requestSubmit();
  });
});

// --- Chat Submission & SSE Streaming ---
chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question || state.streaming) return;

  welcomeHero.hidden = true;
  questionInput.value = "";
  questionInput.style.height = "auto";

  appendUserMessage(question);
  const assistantUi = appendAssistantShell();
  state.streaming = true;
  sendBtn.disabled = true;

  try {
    await streamQuestion(question, assistantUi);
  } catch (err) {
    assistantUi.markError(`Không thể kết nối tới máy chủ: ${err.message}`);
  } finally {
    state.streaming = false;
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

function appendUserMessage(text) {
  const wrap = document.createElement("div");
  wrap.className = "msg msg-user";
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;
  wrap.appendChild(bubble);
  messagesList.appendChild(wrap);
  scrollChatToBottom();
}

let msgCounter = 0;

// Delegate clicks on inline [n] citation links -> jump, open, and highlight target card
messagesList.addEventListener("click", (e) => {
  const link = e.target.closest("a.cite-inline");
  if (!link) return;
  const href = link.getAttribute("href");
  if (!href || !href.startsWith("#cite-")) return;
  e.preventDefault();

  const target = document.getElementById(href.slice(1));
  if (!target) return;

  const relatedGroup = target.closest("details.related-group");
  if (relatedGroup) relatedGroup.open = true;

  target.open = true;
  target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  target.classList.remove("is-highlighted");
  void target.offsetWidth;
  target.classList.add("is-highlighted");
  setTimeout(() => target.classList.remove("is-highlighted"), 1800);
});

function buildCitationCard(c, idx, msgUid) {
  const blockIdx = c.block_index ?? idx + 1;
  const details = document.createElement("details");
  details.className = "citation-item";
  details.id = `cite-${msgUid}-${blockIdx}`;

  const summary = document.createElement("summary");
  const badge = document.createElement("span");
  badge.className = "citation-index";
  badge.textContent = `[${blockIdx}]`;

  const titleSpan = document.createElement("span");
  titleSpan.style.flex = "1";
  const parts = [c.article, c.document_title || c.title].filter(Boolean);
  titleSpan.textContent = parts.join(" — ") || "Văn bản pháp luật";

  summary.append(badge, titleSpan);

  if (c.is_amended) {
    const amendBadge = document.createElement("span");
    amendBadge.className = "badge badge-medium";
    amendBadge.textContent = "Đã sửa đổi";
    summary.appendChild(amendBadge);
  }

  if (typeof c.score === "number" && c.score > 0) {
    const scoreBadge = document.createElement("span");
    const levelClass = c.score >= 0.7 ? "badge-high" : c.score >= 0.45 ? "badge-medium" : "badge-neutral";
    scoreBadge.className = `badge ${levelClass}`;
    scoreBadge.textContent = `Khớp ${(c.score * 100).toFixed(0)}%`;
    scoreBadge.title = `Độ liên quan (Retrieval/Reranker score): ${c.score.toFixed(2)}`;
    summary.appendChild(scoreBadge);
  }

  const body = document.createElement("div");
  body.className = "citation-body";

  if (c.is_amended && Array.isArray(c.amending_laws) && c.amending_laws.length) {
    const note = document.createElement("div");
    note.className = "citation-amend-note";
    note.textContent = `⚠ Điều luật này có sửa đổi/bổ sung bởi: ${c.amending_laws.join(", ")}`;
    body.appendChild(note);
  }

  const snippet = c.chunk_text || c.content || c.text || c.excerpt || "Không có đoạn trích chi tiết.";
  const textNode = document.createElement("div");
  textNode.textContent = snippet;
  body.appendChild(textNode);

  if (c.url && /^https?:\/\//i.test(c.url)) {
    const link = document.createElement("a");
    link.href = c.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.className = "citation-link";
    link.textContent = "Xem văn bản gốc ↗";
    body.appendChild(link);
  }

  details.append(summary, body);
  return details;
}

function appendAssistantShell() {
  const msgUid = `m${++msgCounter}`;
  const wrap = document.createElement("div");
  wrap.className = "msg msg-assistant";

  const card = document.createElement("div");
  card.className = "assistant-card";

  const stepsEl = document.createElement("div");
  stepsEl.className = "pipeline-steps";

  const sourcePreviewEl = document.createElement("div");
  sourcePreviewEl.className = "source-preview";

  const contentEl = document.createElement("div");
  contentEl.className = "msg-content";
  contentEl.innerHTML = '<span class="typing-cursor" aria-label="Đang xử lý"></span>';

  const metaEl = document.createElement("div");
  metaEl.className = "meta-bar";

  const citationsEl = document.createElement("div");
  citationsEl.className = "citations-box";

  card.append(stepsEl, sourcePreviewEl, contentEl, metaEl, citationsEl);
  wrap.appendChild(card);
  messagesList.appendChild(wrap);
  scrollChatToBottom();

  let fullText = "";
  let latestCitations = [];
  const citationTitles = new Map();
  const stepMap = new Map();

  function updateCitationTitles(citations) {
    citationTitles.clear();
    citations.forEach((c, idx) => {
      const n = Number(c.block_index ?? idx + 1);
      const label = [c.article, c.document_title || c.title].filter(Boolean).join(" — ");
      if (label) citationTitles.set(n, label);
    });
  }

  return {
    addStep(stepObj) {
      const label = stepObj.label || stepObj.step || stepObj.name || "Đang xử lý";
      for (const chip of stepMap.values()) {
        chip.classList.remove("is-active");
        chip.classList.add("is-done");
      }
      const key = stepObj.step || label;
      let chip = stepMap.get(key);
      if (!chip) {
        chip = document.createElement("span");
        chip.className = "step-chip is-active";
        stepsEl.appendChild(chip);
        stepMap.set(key, chip);
      }
      chip.textContent = stepObj.detail ? `${label}: ${stepObj.detail}` : label;
      chip.classList.add("is-active");
      scrollChatToBottom();
    },

    appendToken(tok) {
      fullText += tok;
      setSafeHtml(
        contentEl,
        markdownToSafeHtml(fullText, msgUid, citationTitles) + '<span class="typing-cursor"></span>'
      );
      scrollChatToBottom();
    },

    showSourcePreview(citations) {
      if (!Array.isArray(citations) || citations.length === 0) return;
      latestCitations = citations;
      updateCitationTitles(citations);
      sourcePreviewEl.replaceChildren();

      const label = document.createElement("span");
      label.className = "source-preview-label";
      label.textContent = `Đang đọc ${citations.length} nguồn:`;
      sourcePreviewEl.appendChild(label);

      citations.slice(0, 5).forEach((c, idx) => {
        const pill = document.createElement("span");
        pill.className = "source-pill";
        const blockIdx = c.block_index ?? idx + 1;
        const shortName = [c.article, c.document_title || c.title].filter(Boolean).join(" · ");
        pill.textContent = `[${blockIdx}] ${shortName || "Văn bản"}`;
        pill.title = shortName;
        sourcePreviewEl.appendChild(pill);
      });
      if (citations.length > 5) {
        const more = document.createElement("span");
        more.className = "source-pill";
        more.textContent = `+${citations.length - 5}`;
        sourcePreviewEl.appendChild(more);
      }
      scrollChatToBottom();
    },

    renderCitations(citations, answerText = "") {
      if (!Array.isArray(citations) || citations.length === 0) return;
      latestCitations = citations;
      updateCitationTitles(citations);
      citationsEl.replaceChildren();

      const citedSet = answerText ? extractCitedIndices(answerText) : new Set();
      const cited = [];
      const related = [];

      citations.forEach((c, idx) => {
        const blockIdx = Number(c.block_index ?? idx + 1);
        if (citedSet.size === 0 || citedSet.has(blockIdx)) {
          cited.push({ c, idx });
        } else {
          related.push({ c, idx });
        }
      });

      if (cited.length > 0) {
        const heading = document.createElement("div");
        heading.className = "citations-heading";
        heading.textContent = citedSet.size > 0
          ? `Căn cứ được trích dẫn (${cited.length})`
          : `Căn cứ pháp lý (${cited.length})`;
        citationsEl.appendChild(heading);

        for (const item of cited) {
          citationsEl.appendChild(buildCitationCard(item.c, item.idx, msgUid));
        }
      }

      if (related.length > 0) {
        const group = document.createElement("details");
        group.className = "related-group";
        const summary = document.createElement("summary");
        summary.textContent = `Xem thêm ${related.length} tài liệu liên quan khác từ tìm kiếm`;
        const list = document.createElement("div");
        list.className = "related-list";
        for (const item of related) {
          list.appendChild(buildCitationCard(item.c, item.idx, msgUid));
        }
        group.append(summary, list);
        citationsEl.appendChild(group);
      }
    },

    finalize(doneData) {
      for (const chip of stepMap.values()) {
        chip.classList.remove("is-active");
        chip.classList.add("is-done");
      }
      sourcePreviewEl.replaceChildren();
      const answer = doneData.full_answer || fullText;
      const finalCitations = doneData.citations?.length ? doneData.citations : latestCitations;
      if (finalCitations.length) {
        updateCitationTitles(finalCitations);
      }
      setSafeHtml(contentEl, markdownToSafeHtml(answer, msgUid, citationTitles));

      if (finalCitations.length) {
        this.renderCitations(finalCitations, answer);
      }

      metaEl.replaceChildren();
      const conf = (doneData.confidence || "unverified").toLowerCase();
      const score = typeof doneData.confidence_score === "number" && doneData.confidence_score > 0
        ? ` (${Math.round(doneData.confidence_score * 100)}%)`
        : "";

      const confBadge = document.createElement("span");
      if (doneData.refused) {
        confBadge.className = "badge badge-refused";
        confBadge.textContent = "🛡️ Từ chối (ngoài phạm vi / thiếu căn cứ)";
      } else if (conf === "high") {
        confBadge.className = "badge badge-high";
        confBadge.textContent = `✓ Độ tin cậy cao${score}`;
      } else if (conf === "medium") {
        confBadge.className = "badge badge-medium";
        confBadge.textContent = `● Độ tin cậy trung bình${score}`;
      } else if (conf === "low") {
        confBadge.className = "badge badge-low";
        confBadge.textContent = `⚠ Độ tin cậy thấp${score}`;
      } else {
        confBadge.className = "badge badge-neutral";
        confBadge.textContent = "Đã trả lời";
      }
      metaEl.appendChild(confBadge);

      if (typeof doneData.latency_ms === "number" && doneData.latency_ms > 0) {
        const lat = document.createElement("span");
        lat.className = "badge badge-neutral";
        lat.textContent = `${(doneData.latency_ms / 1000).toFixed(1)}s`;
        metaEl.appendChild(lat);
      }
      if (doneData.cache_hit) {
        const cacheBadge = document.createElement("span");
        cacheBadge.className = "badge badge-cache";
        cacheBadge.textContent = "⚡ Cache Hit";
        metaEl.appendChild(cacheBadge);
      }
      scrollChatToBottom();
    },

    markError(msg) {
      contentEl.textContent = msg;
      metaEl.replaceChildren();
      const errBadge = document.createElement("span");
      errBadge.className = "badge badge-low";
      errBadge.textContent = "Lỗi kết nối";
      metaEl.appendChild(errBadge);
    },
  };
}

async function streamQuestion(question, ui) {
  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      session_id: state.sessionId,
      use_adaptive: adaptiveToggle.checked,
    }),
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${errText.slice(0, 140)}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "message";
  let finalized = false;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      currentEvent = "message";
      const dataLines = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;
      let payload;
      try {
        payload = JSON.parse(dataLines.join("\n"));
      } catch {
        continue;
      }

      if (currentEvent === "step") {
        ui.addStep(payload);
      } else if (currentEvent === "citations") {
        ui.showSourcePreview(payload);
      } else if (currentEvent === "token") {
        if (payload.token) ui.appendToken(payload.token);
      } else if (currentEvent === "done") {
        finalized = true;
        ui.finalize(payload);
      }
    }
  }

  if (!finalized) ui.finalize({});
}

function scrollChatToBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

// --- Sidebar Stats & Readiness Polling (capped so idle tabs allow scale-to-zero) ---
let readyPollCount = 0;
const MAX_READY_POLLS = 15; // ~75s max, then stop polling to let Modal scale to zero

async function pollReadinessOnly() {
  const dot = $("#status-dot");
  const label = $("#status-label");
  if (document.hidden || readyPollCount >= MAX_READY_POLLS) {
    if (dot.dataset.state === "loading") {
      dot.dataset.state = "ready";
      label.textContent = "Sẵn sàng (lazy-load)";
    }
    return;
  }
  readyPollCount += 1;
  try {
    const readyRes = await fetch(`${API_BASE}/ready`);
    if (readyRes.ok) {
      const r = await readyRes.json();
      if (r.ready) {
        dot.dataset.state = "ready";
        label.textContent = "Hệ thống sẵn sàng";
        return;
      }
      dot.dataset.state = "loading";
      label.textContent = "Đang nạp model AI...";
      setTimeout(pollReadinessOnly, 5000);
    }
  } catch {
    dot.dataset.state = "error";
    label.textContent = "Chưa kết nối Backend";
  }
}

async function loadSystemStatus() {
  const dot = $("#status-dot");
  const label = $("#status-label");
  try {
    const [statsRes, readyRes] = await Promise.all([
      fetch(`${API_BASE}/api/stats`),
      fetch(`${API_BASE}/ready`),
    ]);
    if (statsRes.ok) {
      const s = await statsRes.json();
      $("#stat-chunks").textContent = (s.indexed_documents ?? 0).toLocaleString("vi-VN");
      $("#stat-docs").textContent = (s.phase2?.documents_enriched ?? 0).toLocaleString("vi-VN");
      $("#stat-nodes").textContent = (s.phase2?.graph_nodes ?? 0).toLocaleString("vi-VN");
    }
    if (readyRes.ok) {
      const r = await readyRes.json();
      if (r.ready) {
        dot.dataset.state = "ready";
        label.textContent = "Hệ thống sẵn sàng";
      } else {
        dot.dataset.state = "loading";
        label.textContent = "Đang nạp model AI...";
        setTimeout(pollReadinessOnly, 5000);
      }
    }
  } catch {
    dot.dataset.state = "error";
    label.textContent = "Chưa kết nối Backend";
  }
}

// --- Documents Browser Tab ---
state.docLegalType = "";
let docSearchTimer = null;

$("#doc-filter-form")?.addEventListener("submit", (e) => {
  e.preventDefault();
  loadDocuments(1);
});

$("#doc-keyword-input")?.addEventListener("input", () => {
  clearTimeout(docSearchTimer);
  docSearchTimer = setTimeout(() => loadDocuments(1), 180);
});

function renderTypeChips(typeCounts, corpusTotal) {
  const container = $("#doc-type-chips");
  if (!container) return;
  container.replaceChildren();

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = `type-chip${state.docLegalType === "" ? " is-active" : ""}`;
  allBtn.textContent = `Tất cả (${corpusTotal.toLocaleString("vi-VN")})`;
  allBtn.addEventListener("click", () => {
    state.docLegalType = "";
    loadDocuments(1);
  });
  container.appendChild(allBtn);

  for (const [lt, count] of Object.entries(typeCounts || {})) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `type-chip${state.docLegalType === lt ? " is-active" : ""}`;
    btn.textContent = `${lt} (${count})`;
    btn.addEventListener("click", () => {
      state.docLegalType = lt;
      loadDocuments(1);
    });
    container.appendChild(btn);
  }
}

async function loadDocuments(page = 1) {
  state.docPage = page;
  const legalType = state.docLegalType;
  const keyword = $("#doc-keyword-input").value.trim();
  const q = new URLSearchParams({ page: String(page), page_size: "20" });
  if (legalType) q.set("legal_type", legalType);
  if (keyword) q.set("keyword", keyword);

  const meta = $("#doc-meta");
  const tbody = $("#doc-table-body");
  if (!state.docsLoaded) meta.textContent = "Đang tải danh mục văn bản...";

  try {
    const res = await fetch(`${API_BASE}/api/documents?${q}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.docsLoaded = true;

    const corpusTotal = data.corpus_total ?? data.total ?? 0;
    renderTypeChips(data.type_counts, corpusTotal);

    const total = data.total ?? 0;
    if (keyword) {
      meta.textContent = total > 0
        ? `Tìm thấy ${total.toLocaleString("vi-VN")} / ${corpusTotal.toLocaleString("vi-VN")} văn bản khớp với "${keyword}"`
        : `Không tìm thấy văn bản khớp với "${keyword}" trong ${corpusTotal.toLocaleString("vi-VN")} văn bản hiện tại của LegalBot.`;
    } else {
      meta.textContent = `Hiển thị ${total.toLocaleString("vi-VN")} văn bản (trang ${page})`;
    }

    tbody.replaceChildren();
    if (!data.documents?.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "empty-cell";
      td.textContent = keyword
        ? `Văn bản "${keyword}" hiện chưa có trong kho dữ liệu của LegalBot (hoặc thử rút gọn từ khóa).`
        : "Không có văn bản nào.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      renderPagination(0, 1, 20);
      return;
    }

    for (const doc of data.documents) {
      const tr = document.createElement("tr");

      // Title linked directly to Thu Vien Phap Luat original URL
      const tdTitle = document.createElement("td");
      if (doc.url && /^https?:\/\//i.test(doc.url)) {
        const a = document.createElement("a");
        a.href = doc.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.className = "doc-title-link";
        a.textContent = doc.title || "—";
        const ext = document.createElement("span");
        ext.className = "ext-icon";
        ext.setAttribute("aria-hidden", "true");
        ext.textContent = " ↗";
        a.appendChild(ext);
        tdTitle.appendChild(a);
      } else {
        tdTitle.textContent = doc.title || "—";
      }

      const tdType = document.createElement("td");
      tdType.className = "nowrap";
      tdType.textContent = doc.legal_type || "—";

      const tdDate = document.createElement("td");
      tdDate.className = "nowrap mono-cell";
      tdDate.textContent = doc.issuance_date || "—";

      const tdStatus = document.createElement("td");
      tdStatus.className = "nowrap";
      const stBadge = document.createElement("span");
      if (doc.is_in_effect === true) {
        stBadge.className = "badge badge-high";
        stBadge.textContent = "Còn hiệu lực";
      } else if (doc.is_in_effect === false) {
        stBadge.className = "badge badge-low";
        stBadge.textContent = "Hết hiệu lực";
      } else {
        stBadge.className = "badge badge-neutral";
        stBadge.textContent = "Chưa rõ";
      }
      tdStatus.appendChild(stBadge);

      tr.append(tdTitle, tdType, tdDate, tdStatus);
      tbody.appendChild(tr);
    }

    renderPagination(total, page, 20);
  } catch (err) {
    meta.textContent = `Không tải được danh sách văn bản: ${err.message}`;
  }
}

function renderPagination(total, page, pageSize) {
  const pag = $("#doc-pagination");
  pag.replaceChildren();
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  if (totalPages <= 1) return;

  const prev = document.createElement("button");
  prev.className = "btn-secondary";
  prev.textContent = "← Trang trước";
  prev.disabled = page <= 1;
  prev.addEventListener("click", () => loadDocuments(page - 1));

  const info = document.createElement("span");
  info.className = "muted-note";
  info.style.margin = "0 6px";
  info.textContent = `${page} / ${totalPages}`;

  const next = document.createElement("button");
  next.className = "btn-secondary";
  next.textContent = "Trang sau →";
  next.disabled = page >= totalPages;
  next.addEventListener("click", () => loadDocuments(page + 1));

  pag.append(prev, info, next);
}

// --- Graph & Timeline Tab ---
async function loadGraphOverview() {
  state.graphLoaded = true;
  const dateInput = $("#effective-date-input");
  if (dateInput && !dateInput.value) {
    dateInput.value = new Date().toISOString().slice(0, 10);
  }

  try {
    const [statsRes, graphRes] = await Promise.all([
      fetch(`${API_BASE}/api/stats`),
      fetch(`${API_BASE}/api/graph/stats`),
    ]);
    if (statsRes.ok) {
      const s = await statsRes.json();
      $("#g-active").textContent = (s.phase2?.currently_in_effect ?? 0).toLocaleString("vi-VN");
      $("#g-amend").textContent = (s.phase2?.amendment_laws ?? 0).toLocaleString("vi-VN");
    }
    if (graphRes.ok) {
      const g = await graphRes.json();
      $("#g-nodes").textContent = (g.nodes ?? 0).toLocaleString("vi-VN");
      $("#g-edges").textContent = (g.edges ?? 0).toLocaleString("vi-VN");
    }
  } catch { /* ignore */ }

  loadEffectiveLaws();
}

$("#effective-form")?.addEventListener("submit", (e) => {
  e.preventDefault();
  loadEffectiveLaws();
});

async function loadEffectiveLaws() {
  const dateVal = $("#effective-date-input").value;
  const meta = $("#effective-meta");
  const tbody = $("#effective-table-body");
  meta.textContent = "Đang tra cứu...";

  try {
    const q = dateVal ? `?at_date=${encodeURIComponent(dateVal)}` : "";
    const res = await fetch(`${API_BASE}/api/timeline/effective${q}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    meta.textContent = `Có ${data.count} văn bản đang hiệu lực tại ngày ${data.at_date} (hiển thị tối đa 50):`;
    tbody.replaceChildren();
    for (const law of data.laws || []) {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = law.law_name || "—";
      const tdDate = document.createElement("td");
      tdDate.textContent = law.effective_date || "—";
      tr.append(tdName, tdDate);
      tbody.appendChild(tr);
    }
  } catch (err) {
    meta.textContent = `Lỗi tra cứu: ${err.message}`;
  }
}

$("#history-search-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const kw = $("#history-doc-keyword").value.trim();
  const sel = $("#history-doc-select");
  sel.replaceChildren();
  const loadingOpt = document.createElement("option");
  loadingOpt.textContent = "Đang tìm...";
  sel.appendChild(loadingOpt);

  try {
    const res = await fetch(`${API_BASE}/api/documents?keyword=${encodeURIComponent(kw)}&page=1&page_size=30`);
    const data = await res.json();
    sel.replaceChildren();
    if (!data.documents?.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Không tìm thấy văn bản phù hợp";
      sel.appendChild(opt);
      return;
    }
    for (const d of data.documents) {
      const opt = document.createElement("option");
      opt.value = String(d.document_id);
      opt.textContent = d.title;
      sel.appendChild(opt);
    }
  } catch {
    sel.replaceChildren();
  }
});

$("#history-query-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const docId = $("#history-doc-select").value;
  const article = $("#history-article-input").value.trim();
  const out = $("#history-output");
  if (!docId || !article) {
    out.textContent = "Vui lòng chọn văn bản và nhập số điều (VD: Điều 5).";
    return;
  }
  out.textContent = "Đang tra cứu lịch sử sửa đổi...";
  try {
    const q = new URLSearchParams({ doc_id: docId, article });
    const res = await fetch(`${API_BASE}/api/article/history?${q}`);
    const data = await res.json();
    out.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    out.textContent = `Lỗi: ${err.message}`;
  }
});

// Boot
loadSystemStatus();
