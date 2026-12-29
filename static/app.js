// DOM Elements
const providerSelect = document.getElementById("provider-select");
const providerHelpText = document.getElementById("provider-help-text");
const modelInput = document.getElementById("model-input");
const baseUrlGroup = document.getElementById("base-url-group");
const baseUrlInput = document.getElementById("base-url-input");
const apiKeyGroup = document.getElementById("api-key-group");
const apiKeyLabel = document.getElementById("api-key-label");
const openaiKeyInput = document.getElementById("openai-key-input");
const tavilyKeyInput = document.getElementById("tavily-key-input");

const apiStatusBadge = document.getElementById("api-status-badge");
const apiStatusText = document.getElementById("api-status-text");

const uploadCategorySelect = document.getElementById("upload-category-select");
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const uploadProgressContainer = document.getElementById("upload-progress-container");
const uploadingFilename = document.getElementById("uploading-filename");
const uploadingPercentage = document.getElementById("uploading-percentage");
const uploadingProgressBar = document.getElementById("uploading-progress-bar");
const indexedFilesList = document.getElementById("indexed-files-list");
const docCountBadge = document.getElementById("doc-count-badge");

const filterCategorySelect = document.getElementById("filter-category");
const filterSourceSelect = document.getElementById("filter-source");
const studySourceSelect = document.getElementById("study-source-select");

const chatMessages = document.getElementById("chat-messages");
const chatQueryInput = document.getElementById("chat-query-input");
const sendQueryBtn = document.getElementById("send-query-btn");
const voiceBtn = document.getElementById("voice-btn");

const activeTraceOverlay = document.getElementById("active-trace-overlay");
const currentRoutingBadge = document.getElementById("current-routing-badge");
const traceStepsTimeline = document.getElementById("trace-steps-timeline");

// Analytics Elements
const faithfulnessVal = document.getElementById("faithfulness-val");
const relevanceVal = document.getElementById("relevance-val");
const analyticsRoute = document.getElementById("analytics-route");
const analyticsLatency = document.getElementById("analytics-latency");
const analyticsSourceType = document.getElementById("analytics-source-type");
const rewrittenQueryGroup = document.getElementById("rewritten-query-group");
const analyticsRewrittenQuery = document.getElementById("analytics-rewritten-query");
const citationsContainer = document.getElementById("citations-container");
const evaluatorReasoningText = document.getElementById("evaluator-reasoning-text");
const sessionTotalQueries = document.getElementById("session-total-queries");
const miniRouteBar = document.getElementById("mini-route-bar");

// App State
let providerPresets = {
    openai: { label: "OpenAI", default_model: "gpt-4o-mini", requires_key: true, placeholder: "sk-proj-...", help: "Best accuracy with GPT-4o-mini & text-embedding-3-small." },
    gemini: { label: "Google Gemini (Free Tier)", default_model: "gemini-flash-latest", requires_key: true, placeholder: "AIza...", help: "Uses Gemini's OpenAI-compatible API + built-in local hybrid search." },
    groq: { label: "Groq (Fast Free Tier)", default_model: "llama-3.3-70b-versatile", requires_key: true, placeholder: "gsk_...", help: "Ultra-fast inference with built-in local hybrid embeddings." },
    ollama: { label: "Ollama (Local & Free)", default_model: "llama3.2", requires_key: false, placeholder: "No key needed", help: "Runs completely offline using local Ollama + hybrid search." },
    custom: { label: "Custom (OpenAI-Compatible)", default_model: "gpt-4o-mini", requires_key: false, placeholder: "Optional API key", help: "Connect LM Studio, vLLM, OpenRouter, or any OpenAI-compatible API." },
};

let currentProvider = "openai";
let apiKey = "";
let tavilyKey = "";
let currentModel = "gpt-4o-mini";
let currentBaseUrl = "";
let backendApiConfigured = false;
let isThinking = false;
let compareMode = false;
let chatMode = "agentic"; // "agentic" | "compare" | "debate"
let privacyMode = false;

let indexedDocs = [];
let chatHistory = [];        // [{role, content}] for multi-turn memory
let exportLog = [];          // Full transcript for Markdown export
let sessionAnalytics = [];   // [{query, route, faithfulness, relevance, latency_ms, source_type}]
let lastCitations = [];      // Latest citations for Chunk Inspector
let messageRecords = [];     // Stored answers+citations for Fact-Check Verify button

// Viva State
let vivaState = { asked: [], weakTopics: [], scores: [], current: null };
// Graph State
let currentGraph = { nodes: [], edges: [] };

// Voice Recognition
let recognition = null;
let isRecording = false;

// Study Quiz State
let currentQuiz = null;
let quizScore = { answered: 0, correct: 0 };

// Initialize
window.addEventListener("DOMContentLoaded", () => {
    initBackgroundTheme();
    loadSettings();
    applyProviderUI(false);
    checkSystemStatus();
    setupDragAndDrop();
    updateMiniSessionWidget();
});

// ================= BACKGROUND THEME SWITCHER =================
function initBackgroundTheme() {
    const saved = localStorage.getItem("rag_bg_theme_v2") || "aurora";
    setBackgroundTheme(saved, false);
}

function setBackgroundTheme(theme, persist = true) {
    const valid = ["aurora", "glass", "library", "campus"].includes(theme) ? theme : "aurora";
    const layer = document.getElementById("bg-image-layer");
    if (layer) {
        layer.classList.remove("theme-aurora", "theme-glass", "theme-library", "theme-campus");
        layer.classList.add(`theme-${valid}`);
    }
    document.querySelectorAll(".bg-dot").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.bg === valid);
    });
    if (persist) localStorage.setItem("rag_bg_theme_v2", valid);
}

// ================= SETTINGS & PROVIDERS =================
function buildAuthHeaders(extra = {}) {
    const headers = { ...extra };
    headers["x-provider"] = currentProvider;
    if (currentModel) headers["x-model"] = currentModel;
    if (currentBaseUrl) headers["x-base-url"] = currentBaseUrl;
    if (apiKey) {
        headers["x-api-key"] = apiKey;
        headers["x-openai-api-key"] = apiKey;
    }
    if (tavilyKey) headers["x-tavily-api-key"] = tavilyKey;
    return headers;
}

function loadSettings() {
    currentProvider = localStorage.getItem("rag_provider") || "openai";
    apiKey = localStorage.getItem("rag_api_key_" + currentProvider) || localStorage.getItem("openai_api_key") || "";
    tavilyKey = localStorage.getItem("tavily_api_key") || "";
    currentModel = localStorage.getItem("rag_model_" + currentProvider) || (providerPresets[currentProvider]?.default_model || "gpt-4o-mini");
    // Migrate deprecated Gemini default saved in browser storage
    if (currentProvider === "gemini" && currentModel === "gemini-2.5-flash") {
        currentModel = "gemini-flash-latest";
        localStorage.setItem("rag_model_gemini", currentModel);
    }
    currentBaseUrl = localStorage.getItem("rag_base_url_" + currentProvider) || "";

    providerSelect.value = currentProvider;
    modelInput.value = currentModel;
    baseUrlInput.value = currentBaseUrl;
    openaiKeyInput.value = apiKey;
    tavilyKeyInput.value = tavilyKey;
}

function onProviderChange() {
    currentProvider = providerSelect.value;
    currentModel = localStorage.getItem("rag_model_" + currentProvider) || (providerPresets[currentProvider]?.default_model || "");
    currentBaseUrl = localStorage.getItem("rag_base_url_" + currentProvider) || "";
    apiKey = localStorage.getItem("rag_api_key_" + currentProvider) || (currentProvider === "openai" ? (localStorage.getItem("openai_api_key") || "") : "");

    modelInput.value = currentModel;
    baseUrlInput.value = currentBaseUrl;
    openaiKeyInput.value = apiKey;
    applyProviderUI(true);
}

function applyProviderUI(resetPlaceholderOnly) {
    const preset = providerPresets[currentProvider] || providerPresets.openai;
    providerHelpText.innerText = preset.help || "";
    apiKeyLabel.innerText = `${preset.label.split(" (")[0]} API Key`;
    openaiKeyInput.placeholder = preset.placeholder || "API Key";
    apiKeyGroup.style.display = currentProvider === "ollama" ? "none" : "flex";
    baseUrlGroup.style.display = currentProvider === "custom" ? "flex" : "none";
    if (!resetPlaceholderOnly && !modelInput.value) {
        modelInput.value = preset.default_model || "";
    }
}

function togglePassword(inputId) {
    const input = document.getElementById(inputId);
    const btn = input.nextElementSibling;
    if (input.type === "password") {
        input.type = "text";
        btn.innerHTML = '<i class="fa-solid fa-eye-slash"></i>';
    } else {
        input.type = "password";
        btn.innerHTML = '<i class="fa-solid fa-eye"></i>';
    }
}

function saveSettings() {
    currentProvider = providerSelect.value;
    apiKey = openaiKeyInput.value.trim();
    tavilyKey = tavilyKeyInput.value.trim();
    currentModel = modelInput.value.trim() || (providerPresets[currentProvider]?.default_model || "");
    currentBaseUrl = baseUrlInput.value.trim();

    localStorage.setItem("rag_provider", currentProvider);
    localStorage.setItem("rag_api_key_" + currentProvider, apiKey);
    if (currentProvider === "openai") localStorage.setItem("openai_api_key", apiKey);
    localStorage.setItem("rag_model_" + currentProvider, currentModel);
    localStorage.setItem("rag_base_url_" + currentProvider, currentBaseUrl);
    localStorage.setItem("tavily_api_key", tavilyKey);

    checkSystemStatus();
    appendSystemMessage(`Connected settings saved for **${providerPresets[currentProvider]?.label || currentProvider}** (\`${currentModel}\`).`, "info");
}

function isProviderReady() {
    const preset = providerPresets[currentProvider] || providerPresets.openai;
    if (!preset.requires_key) return true;
    return Boolean(apiKey || backendApiConfigured);
}

async function checkSystemStatus() {
    try {
        const res = await fetch("/api/status", { headers: buildAuthHeaders() });
        const data = await res.json();

        if (data.providers) {
            providerPresets = { ...providerPresets, ...data.providers };
            applyProviderUI(true);
        }

        backendApiConfigured = Boolean(data.api_configured);
        indexedDocs = data.documents || [];

        if (backendApiConfigured || isProviderReady()) {
            apiStatusBadge.className = "status-badge status-connected";
            apiStatusText.innerText = `${data.provider_label || currentProvider} Ready`;
        } else {
            apiStatusBadge.className = "status-badge status-disconnected";
            apiStatusText.innerText = "Keys Unconfigured";
        }

        renderIndexedFiles(indexedDocs);
        syncDocumentDropdowns();
    } catch (e) {
        console.error("Status error:", e);
        apiStatusBadge.className = "status-badge status-disconnected";
        apiStatusText.innerText = "Connection Failed";
    }
}

// ================= DOCUMENTS & INGESTION =================
function renderIndexedFiles(docs) {
    docCountBadge.innerText = docs.length;
    if (!docs.length) {
        indexedFilesList.innerHTML = '<li class="empty-list-msg">No documents indexed yet. Upload PDFs, TXT, or MD notes!</li>';
        return;
    }

    indexedFilesList.innerHTML = docs.map(d => {
        const chunksTxt = d.chunks ? `${d.chunks} chunks` : "Indexed";
        const pagesTxt = d.pages ? ` • ${d.pages}p` : "";
        const safeJsName = encodeURIComponent(d.filename);
        return `
            <li class="doc-item">
                <div class="doc-item-top">
                    <div class="doc-info">
                        <i class="fa-solid fa-file-lines"></i>
                        <span class="doc-name" title="${escapeHTML(d.filename)}">${escapeHTML(d.filename)}</span>
                    </div>
                    <div class="doc-actions">
                        <button class="icon-action-btn" title="Preview chunks" onclick="previewDocument(decodeURIComponent('${safeJsName}'))">
                            <i class="fa-solid fa-eye"></i>
                        </button>
                        <button class="icon-action-btn delete" title="Delete document" onclick="deleteDocument(decodeURIComponent('${safeJsName}'))">
                            <i class="fa-solid fa-trash"></i>
                        </button>
                    </div>
                </div>
                <div class="doc-item-meta">
                    <div class="doc-badges">
                        <span class="cat-badge">${escapeHTML(d.category || "General")}</span>
                        <span class="chunk-badge">${chunksTxt}${pagesTxt}</span>
                    </div>
                </div>
            </li>
        `;
    }).join("");
}

function syncDocumentDropdowns() {
    const selectedCat = filterCategorySelect.value;
    const filteredDocs = selectedCat === "ALL" ? indexedDocs : indexedDocs.filter(d => (d.category || "General") === selectedCat);

    const prevSource = filterSourceSelect.value;
    filterSourceSelect.innerHTML = '<option value="ALL">All Documents</option>' +
        filteredDocs.map(d => `<option value="${escapeHTML(d.filename)}">${escapeHTML(d.filename)}</option>`).join("");
    if (filteredDocs.some(d => d.filename === prevSource)) filterSourceSelect.value = prevSource;

    const prevStudy = studySourceSelect.value;
    studySourceSelect.innerHTML = '<option value="ALL">All Documents</option>' +
        indexedDocs.map(d => `<option value="${escapeHTML(d.filename)}">${escapeHTML(d.filename)} (${escapeHTML(d.category || "General")})</option>`).join("");
    if (indexedDocs.some(d => d.filename === prevStudy)) studySourceSelect.value = prevStudy;

    // Sync new modal dropdowns (Viva, Graph, Exam Intel)
    const allOpts = '<option value="ALL">All Documents</option>' +
        indexedDocs.map(d => `<option value="${escapeHTML(d.filename)}">${escapeHTML(d.filename)}</option>`).join("");
    const onlyOpts = indexedDocs.length
        ? indexedDocs.map(d => `<option value="${escapeHTML(d.filename)}">${escapeHTML(d.filename)} (${escapeHTML(d.category || "General")})</option>`).join("")
        : '<option value="">No documents yet</option>';

    ["viva-source-select", "graph-source-select", "papers-source-select"].forEach(id => {
        const el = document.getElementById(id);
        if (!el) return;
        const prev = el.value;
        el.innerHTML = allOpts;
        if (indexedDocs.some(d => d.filename === prev)) el.value = prev;
    });
    const sylEl = document.getElementById("gap-syllabus-select");
    if (sylEl) sylEl.innerHTML = onlyOpts;
    const notesEl = document.getElementById("gap-notes-select");
    if (notesEl) notesEl.innerHTML = '<option value="ALL">All Other Docs</option>' +
        indexedDocs.map(d => `<option value="${escapeHTML(d.filename)}">${escapeHTML(d.filename)}</option>`).join("");
}

function onCategoryFilterChange() {
    syncDocumentDropdowns();
}

function setupDragAndDrop() {
    const browseLink = dropZone.querySelector(".browse-link");
    browseLink.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("click", (e) => { if (e.target === dropZone) fileInput.click(); });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files[0]);
            e.target.value = "";
        }
    });

    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) uploadFile(e.dataTransfer.files[0]);
    });
}

async function uploadFile(file) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("category", uploadCategorySelect.value || "General");
    const ocrChecked = document.getElementById("enable-ocr-checkbox")?.checked;
    formData.append("enable_ocr", ocrChecked ? "true" : "false");

    uploadProgressContainer.style.display = "flex";
    uploadingFilename.innerText = file.name;
    uploadingPercentage.innerText = "0%";
    uploadingProgressBar.style.width = "0%";

    try {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/api/upload", true);
        const hdrs = buildAuthHeaders();
        Object.entries(hdrs).forEach(([k, v]) => xhr.setRequestHeader(k, v));

        xhr.upload.onprogress = (e) => {
            if (e.lengthComputable) {
                const percent = Math.round((e.loaded / e.total) * 100);
                uploadingPercentage.innerText = percent + "%";
                uploadingProgressBar.style.width = percent + "%";
            }
        };

        xhr.onload = async () => {
            uploadProgressContainer.style.display = "none";
            if (xhr.status === 200) {
                const res = JSON.parse(xhr.responseText);
                appendSystemMessage(`Indexed **${res.filename}** — ${res.chunks} chunks (${res.pages} page${res.pages !== 1 ? "s" : ""}) under **${res.category}** [embeddings: \`${res.embedding_mode}\`].`, "info");
                await checkSystemStatus();
            } else {
                let msg = xhr.statusText;
                try { msg = JSON.parse(xhr.responseText).detail || msg; } catch {}
                appendSystemMessage(`Upload failed: ${msg}`, "error");
            }
        };

        xhr.onerror = () => {
            uploadProgressContainer.style.display = "none";
            appendSystemMessage("Upload failed due to a connection error.", "error");
        };

        xhr.send(formData);
    } catch (e) {
        uploadProgressContainer.style.display = "none";
        console.error("Upload error:", e);
    }
}

async function deleteDocument(filename) {
    if (!confirm(`Delete "${filename}" and remove its chunks from the vector index?`)) return;
    try {
        const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
            method: "DELETE",
            headers: buildAuthHeaders(),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Delete failed");
        appendSystemMessage(`Removed **${filename}** from storage and vector index.`, "info");
        await checkSystemStatus();
    } catch (e) {
        appendSystemMessage(`Could not delete ${filename}: ${e.message}`, "error");
    }
}

async function previewDocument(filename) {
    openModal("chunk-modal");
    document.getElementById("chunk-modal-title").innerHTML = `<i class="fa-solid fa-file-lines"></i> ${escapeHTML(filename)}`;
    document.getElementById("chunk-modal-sub").innerText = "Indexed chunk previews with page numbers";
    const body = document.getElementById("chunk-modal-body");
    body.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Loading chunks...</p>';

    try {
        const res = await fetch(`/api/documents/${encodeURIComponent(filename)}/chunks?limit=40`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to load chunks");
        if (!data.chunks.length) {
            body.innerHTML = '<p class="empty-list-msg">No preview chunks found for this document.</p>';
            return;
        }
        body.innerHTML = data.chunks.map(c => `
            <div class="chunk-preview-item">
                <div class="chunk-preview-head">
                    <span>Chunk #${c.chunk_index} • Page ${c.page}</span>
                    <span class="cat-badge">${escapeHTML(c.category || "General")}</span>
                </div>
                <div class="chunk-preview-text">${escapeHTML(c.text)}</div>
            </div>
        `).join("");
    } catch (e) {
        body.innerHTML = `<p class="empty-list-msg">Error: ${escapeHTML(e.message)}</p>`;
    }
}

// ================= CHAT, SSE STREAMING & COMPARE MODE =================
function setChatMode(mode) {
    chatMode = mode;
    compareMode = (mode === "compare");
    document.getElementById("mode-agentic-btn")?.classList.toggle("active", mode === "agentic");
    document.getElementById("mode-compare-btn")?.classList.toggle("active", mode === "compare");
    document.getElementById("mode-debate-btn")?.classList.toggle("active", mode === "debate");
}

function setCompareMode(enabled) {
    setChatMode(enabled ? "compare" : "agentic");
}

function togglePrivacyMode() {
    privacyMode = !privacyMode;
    const btn = document.getElementById("privacy-mode-btn");
    if (btn) btn.classList.toggle("active", privacyMode);
    appendSystemMessage(
        privacyMode
            ? "**Strict Local-Only Privacy Mode ON** — Web Search fallback is blocked; answers use only your local documents."
            : "Privacy Mode OFF — normal Agentic CRAG web search fallback re-enabled.",
        "info"
    );
}

function useQuickPrompt(text) {
    chatQueryInput.value = text;
    chatQueryInput.focus();
}

function handleInputKeydown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitQuery();
    }
}

async function submitQuery() {
    const query = chatQueryInput.value.trim();
    if (!query || isThinking) return;

    if (!isProviderReady()) {
        appendSystemMessage(`Please enter your **${providerPresets[currentProvider]?.label || currentProvider}** API Key in the left panel (or switch to **Ollama** for free local mode).`, "error");
        return;
    }

    if (chatMode === "debate") {
        await runDebateQuery(query);
        return;
    }

    appendUserMessage(query);
    chatQueryInput.value = "";
    isThinking = true;
    toggleInputState(true);

    // Prepare Live Trace Overlay
    activeTraceOverlay.style.display = "block";
    currentRoutingBadge.innerText = "Streaming...";
    traceStepsTimeline.innerHTML = "";

    try {
        const response = await fetch("/api/chat/stream", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                query,
                history: chatHistory.slice(-6),
                category: filterCategorySelect.value || "ALL",
                source: filterSourceSelect.value || "ALL",
                compare: compareMode,
                privacy_mode: privacyMode,
            }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Agent request failed.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let finalResult = null;
        let streamedText = "";
        let streamingMsgEl = null;

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            const parts = buffer.split("\n\n");
            buffer = parts.pop() || "";

            for (const part of parts) {
                const lines = part.split("\n");
                let eventType = "message";
                let dataLine = "";
                for (const line of lines) {
                    if (line.startsWith("event:")) eventType = line.slice(6).trim();
                    else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
                }
                if (!dataLine) continue;
                const payload = JSON.parse(dataLine);

                if (eventType === "trace") {
                    if (payload.step === "Router" && payload.status.startsWith("Routed to:")) {
                        currentRoutingBadge.innerText = payload.status.replace("Routed to:", "").trim();
                    }
                    appendTraceStep(payload.step, payload.status, payload.detail);
                } else if (eventType === "answer_chunk") {
                    if (!compareMode) {
                        if (!streamingMsgEl) {
                            activeTraceOverlay.style.display = "none";
                            streamingMsgEl = createStreamingAssistantBubble();
                        }
                        streamedText += payload.chunk || "";
                        streamingMsgEl.querySelector(".msg-body-stream").innerHTML = formatMarkdown(streamedText);
                        chatMessages.scrollTop = chatMessages.scrollHeight;
                    }
                } else if (eventType === "result") {
                    finalResult = payload;
                } else if (eventType === "error") {
                    throw new Error(payload.detail || "Streaming error");
                }
            }
        }

        if (finalResult) {
            currentRoutingBadge.innerText = finalResult.route;
            activeTraceOverlay.style.display = "none";

            if (finalResult.naive_comparison) {
                appendComparisonMessage(finalResult, finalResult.naive_comparison);
            } else if (streamingMsgEl) {
                streamingMsgEl.querySelector(".msg-body-stream").innerHTML = formatMarkdown(finalResult.answer);
                const metaHost = document.createElement("div");
                metaHost.innerHTML = buildMetaStripHTML(finalResult);
                streamingMsgEl.querySelector(".msg-content").appendChild(metaHost.firstElementChild);
                chatMessages.scrollTop = chatMessages.scrollHeight;
            } else {
                appendAssistantMessage(finalResult.answer, finalResult);
            }

            updateAnalyticsDashboard(finalResult);
            recordSessionAnalytics(query, finalResult);

            // Update multi-turn memory & export transcript
            chatHistory.push({ role: "user", content: query });
            chatHistory.push({ role: "assistant", content: finalResult.answer });
            exportLog.push({ query, result: finalResult, time: new Date().toLocaleTimeString() });
        } else {
            activeTraceOverlay.style.display = "none";
        }
    } catch (e) {
        console.error("Chat error:", e);
        appendSystemMessage(`Error: ${e.message}`, "error");
        activeTraceOverlay.style.display = "none";
    } finally {
        isThinking = false;
        toggleInputState(false);
    }
}

function appendTraceStep(step, status, detail) {
    const item = document.createElement("div");
    item.className = "trace-step-item";
    item.innerHTML = `
        <div class="trace-step-indicator"><div class="trace-step-dot"></div></div>
        <div class="trace-step-content">
            <span class="trace-step-title">[${escapeHTML(step)}] ${escapeHTML(status)}</span>
            <span class="trace-step-desc">${escapeHTML(detail)}</span>
        </div>
    `;
    traceStepsTimeline.appendChild(item);
    traceStepsTimeline.scrollTop = traceStepsTimeline.scrollHeight;
}

function toggleInputState(disabled) {
    chatQueryInput.disabled = disabled;
    sendQueryBtn.disabled = disabled;
}

// ================= MESSAGES RENDERING =================
function appendUserMessage(text) {
    const msg = document.createElement("div");
    msg.className = "chat-msg user-msg";
    msg.innerHTML = `
        <div class="msg-avatar"><i class="fa-solid fa-user"></i></div>
        <div class="msg-content"><p>${escapeHTML(text)}</p></div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function buildMetaStripHTML(result) {
    if (!result) return "";
    const recIdx = messageRecords.push({ answer: result.answer, citations: result.citations || [] }) - 1;
    const verifyBtn = result.route !== "DIRECT_CHAT"
        ? `<button class="meta-pill-btn" onclick="verifyMessageClaims(${recIdx}, this)"><i class="fa-solid fa-check-double"></i> Verify Claims</button>`
        : "";
    const privBadge = result.privacy_mode ? `<span class="meta-pill" style="color:var(--accent-emerald);border-color:rgba(16,185,129,0.35);"><i class="fa-solid fa-lock"></i> Private</span>` : "";
    return `
        <div class="msg-meta-strip">
            <span class="meta-pill route">${escapeHTML(result.route)}</span>
            <span class="meta-pill score">F: ${result.metrics.faithfulness.toFixed(2)} • R: ${result.metrics.relevance.toFixed(2)}</span>
            <span class="meta-pill">${((result.latency_ms || 0) / 1000).toFixed(2)}s</span>
            <span class="meta-pill">${escapeHTML(result.model || "")}</span>
            ${privBadge}
            ${result.rewritten_query ? `<span class="meta-pill" title="Rewritten Query">↻ Rewritten</span>` : ""}
            ${verifyBtn}
        </div>
    `;
}

function createStreamingAssistantBubble() {
    const msg = document.createElement("div");
    msg.className = "chat-msg assistant-msg";
    msg.innerHTML = `
        <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
        <div class="msg-content"><div class="msg-body-stream"></div></div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return msg;
}

function appendAssistantMessage(markdown, result) {
    const metaStrip = buildMetaStripHTML(result);

    const msg = document.createElement("div");
    msg.className = "chat-msg assistant-msg";
    msg.innerHTML = `
        <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
        <div class="msg-content">${formatMarkdown(markdown)}${metaStrip}</div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendComparisonMessage(agentic, naive) {
    const wrapper = document.createElement("div");
    wrapper.className = "chat-msg assistant-msg compare-grid";
    wrapper.innerHTML = `
        <div class="compare-card agentic">
            <div class="compare-card-header">
                <span><i class="fa-solid fa-shield-halved"></i> Agentic CRAG (${escapeHTML(agentic.route)})</span>
                <span class="compare-scores">F:${agentic.metrics.faithfulness.toFixed(2)} R:${agentic.metrics.relevance.toFixed(2)}</span>
            </div>
            <div class="msg-content" style="padding:0;background:none;border:none;">${formatMarkdown(agentic.answer)}</div>
            <div class="msg-meta-strip">
                <span class="meta-pill route">${escapeHTML(agentic.source_type)}</span>
                <span class="meta-pill">${((agentic.latency_ms || 0) / 1000).toFixed(2)}s</span>
            </div>
        </div>
        <div class="compare-card naive">
            <div class="compare-card-header">
                <span><i class="fa-solid fa-bolt"></i> Naive RAG (Baseline)</span>
                <span class="compare-scores">F:${naive.metrics.faithfulness.toFixed(2)} R:${naive.metrics.relevance.toFixed(2)}</span>
            </div>
            <div class="msg-content" style="padding:0;background:none;border:none;">${formatMarkdown(naive.answer)}</div>
            <div class="msg-meta-strip">
                <span class="meta-pill">${escapeHTML(naive.source_type)}</span>
                <span class="meta-pill">${((naive.latency_ms || 0) / 1000).toFixed(2)}s</span>
            </div>
        </div>
    `;
    chatMessages.appendChild(wrapper);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendSystemMessage(text, level = "error") {
    const isInfo = level === "info";
    const color = isInfo ? "var(--accent-emerald)" : "var(--accent-red)";
    const bg = isInfo ? "rgba(16,185,129,0.06)" : "rgba(239,68,68,0.05)";
    const border = isInfo ? "rgba(16,185,129,0.22)" : "rgba(239,68,68,0.2)";
    const icon = isInfo ? "fa-circle-check" : "fa-triangle-exclamation";

    const msg = document.createElement("div");
    msg.className = "chat-msg assistant-msg";
    msg.innerHTML = `
        <div class="msg-avatar" style="background:${bg};border-color:${border};color:${color};"><i class="fa-solid ${icon}"></i></div>
        <div class="msg-content" style="border-color:${border};background:${bg};">${formatMarkdown(text)}</div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function clearChat() {
    chatHistory = [];
    exportLog = [];
    chatMessages.innerHTML = `
        <div class="chat-msg assistant-msg">
            <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
            <div class="msg-content"><p>Chat and conversation memory cleared. Ready for your next query!</p></div>
        </div>
    `;
    resetAnalytics();
}

// ================= ANALYTICS & CITATIONS =================
function resetAnalytics() {
    faithfulnessVal.innerText = "--";
    relevanceVal.innerText = "--";
    analyticsRoute.innerText = "--";
    analyticsLatency.innerText = "--";
    analyticsSourceType.innerText = "--";
    rewrittenQueryGroup.style.display = "none";
    citationsContainer.innerHTML = '<p class="empty-list-msg">Ask a query to view exact page citations and click to inspect chunks.</p>';
    evaluatorReasoningText.innerText = "No reasoning logs yet. Submit a query to trigger self-grading evaluation.";
}

function updateAnalyticsDashboard(result) {
    const f = result.metrics.faithfulness;
    const r = result.metrics.relevance;
    faithfulnessVal.innerText = f.toFixed(2);
    relevanceVal.innerText = r.toFixed(2);
    faithfulnessVal.style.color = f >= 0.8 ? "var(--accent-emerald)" : f >= 0.5 ? "#fbbf24" : "var(--accent-red)";
    relevanceVal.style.color = r >= 0.8 ? "var(--accent-emerald)" : r >= 0.5 ? "#fbbf24" : "var(--accent-red)";

    analyticsRoute.innerText = result.route;
    analyticsLatency.innerText = `${((result.latency_ms || 0) / 1000).toFixed(2)}s`;
    analyticsSourceType.innerText = result.source_type;

    if (result.rewritten_query) {
        rewrittenQueryGroup.style.display = "flex";
        analyticsRewrittenQuery.innerText = result.rewritten_query;
    } else {
        rewrittenQueryGroup.style.display = "none";
    }

    evaluatorReasoningText.innerText = result.metrics.reasoning || "Self-evaluation completed.";

    lastCitations = result.citations || [];
    if (!lastCitations.length) {
        citationsContainer.innerHTML = '<p class="empty-list-msg">No external citations needed for this query.</p>';
        return;
    }

    citationsContainer.innerHTML = lastCitations.map((c, idx) => {
        const isUrl = c.type === "web" || (c.source || "").startsWith("http");
        const pageBadge = c.page ? `<span class="cite-pill">Page ${c.page}</span>` : "";
        const scoreBadge = (c.score !== null && c.score !== undefined) ? `<span class="cite-pill score">Hybrid ${Number(c.score).toFixed(2)}</span>` : "";
        const catBadge = c.category ? `<span class="cite-pill">${escapeHTML(c.category)}</span>` : "";

        return `
            <div class="citation-card clickable" onclick="inspectCitation(${idx})">
                <span class="citation-source">
                    <span class="citation-index">[#${idx + 1}]</span>
                    ${isUrl ? escapeHTML(c.source.replace(/^https?:\/\//, "").slice(0, 34)) : escapeHTML(c.source)}
                </span>
                <div class="citation-meta-line">${pageBadge}${scoreBadge}${catBadge}</div>
                <span class="citation-text">${escapeHTML((c.snippet || "").slice(0, 180))}</span>
            </div>
        `;
    }).join("");
}

function inspectCitation(idx) {
    const c = lastCitations[idx];
    if (!c) return;
    openModal("chunk-modal");
    const isUrl = c.type === "web" || (c.source || "").startsWith("http");
    document.getElementById("chunk-modal-title").innerHTML = `<i class="fa-solid fa-quote-left"></i> Citation [#${idx + 1}] — ${escapeHTML(c.source)}`;
    document.getElementById("chunk-modal-sub").innerText = c.page
        ? `Page ${c.page} • Category: ${c.category || "General"} • Hybrid Score: ${c.score ?? "N/A"} (Vec: ${c.vector_score ?? "N/A"}, BM25: ${c.keyword_score ?? "N/A"})`
        : "Web Search Result Snippet";

    const linkBtn = isUrl ? `<a href="${escapeHTML(c.source)}" target="_blank" rel="noopener" class="btn btn-primary" style="width:fit-content;"><i class="fa-solid fa-arrow-up-right-from-square"></i> Open Source URL</a>` : "";
    document.getElementById("chunk-modal-body").innerHTML = `
        <div class="chunk-preview-item">
            <div class="chunk-preview-head">
                <span>${c.page ? `Exact Chunk Text (Page ${c.page})` : "Search Snippet"}</span>
                <span>${c.category ? escapeHTML(c.category) : "Web"}</span>
            </div>
            <div class="chunk-preview-text">${escapeHTML(c.snippet || "No text available.")}</div>
        </div>
        ${linkBtn}
    `;
}

function recordSessionAnalytics(query, result) {
    sessionAnalytics.push({
        query,
        route: result.route,
        faithfulness: result.metrics.faithfulness,
        relevance: result.metrics.relevance,
        latency_ms: result.latency_ms || 0,
        source_type: result.source_type,
        time: new Date().toLocaleTimeString(),
    });
    updateMiniSessionWidget();
}

function updateMiniSessionWidget() {
    const total = sessionAnalytics.length;
    sessionTotalQueries.innerText = total;
    if (!total) {
        miniRouteBar.innerHTML = '<div class="bar-seg seg-empty" style="width:100%;"></div>';
        return;
    }
    const vecCnt = sessionAnalytics.filter(x => x.route === "VEC_DB").length;
    const webCnt = sessionAnalytics.filter(x => x.route === "WEB_SEARCH").length;
    const chatCnt = sessionAnalytics.filter(x => x.route === "DIRECT_CHAT").length;
    miniRouteBar.innerHTML = `
        <div class="bar-seg seg-vec" style="width:${(vecCnt / total) * 100}%"></div>
        <div class="bar-seg seg-web" style="width:${(webCnt / total) * 100}%"></div>
        <div class="bar-seg seg-chat" style="width:${(chatCnt / total) * 100}%"></div>
    `;
}

function openAnalyticsModal() {
    openModal("analytics-modal");
    const body = document.getElementById("analytics-modal-body");
    const total = sessionAnalytics.length;
    if (!total) {
        body.innerHTML = '<p class="empty-list-msg">No queries yet in this session. Ask a few questions to see live charts!</p>';
        return;
    }

    const avgF = sessionAnalytics.reduce((a, b) => a + b.faithfulness, 0) / total;
    const avgR = sessionAnalytics.reduce((a, b) => a + b.relevance, 0) / total;
    const avgL = sessionAnalytics.reduce((a, b) => a + b.latency_ms, 0) / total / 1000;
    const vecCnt = sessionAnalytics.filter(x => x.route === "VEC_DB").length;
    const webCnt = sessionAnalytics.filter(x => x.route === "WEB_SEARCH").length;
    const chatCnt = sessionAnalytics.filter(x => x.route === "DIRECT_CHAT").length;

    body.innerHTML = `
        <div class="analytics-kpi-grid">
            <div class="analytics-kpi"><div class="kpi-val">${total}</div><div class="kpi-lbl">Total Queries</div></div>
            <div class="analytics-kpi"><div class="kpi-val" style="color:var(--accent-emerald);">${avgF.toFixed(2)}</div><div class="kpi-lbl">Avg Faithfulness</div></div>
            <div class="analytics-kpi"><div class="kpi-val" style="color:var(--accent-purple);">${avgR.toFixed(2)}</div><div class="kpi-lbl">Avg Relevance</div></div>
            <div class="analytics-kpi"><div class="kpi-val">${avgL.toFixed(2)}s</div><div class="kpi-lbl">Avg Latency</div></div>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;margin-top:6px;">
            <h4 style="font-size:0.78rem;color:var(--text-secondary);text-transform:uppercase;">Route Distribution</h4>
            <div class="bar-chart-row">
                <span class="bar-chart-label">VEC_DB (${vecCnt})</span>
                <div class="bar-chart-track"><div class="bar-chart-fill seg-vec" style="width:${(vecCnt / total) * 100}%"></div></div>
                <span>${Math.round((vecCnt / total) * 100)}%</span>
            </div>
            <div class="bar-chart-row">
                <span class="bar-chart-label">WEB_SEARCH (${webCnt})</span>
                <div class="bar-chart-track"><div class="bar-chart-fill seg-web" style="width:${(webCnt / total) * 100}%"></div></div>
                <span>${Math.round((webCnt / total) * 100)}%</span>
            </div>
            <div class="bar-chart-row">
                <span class="bar-chart-label">DIRECT_CHAT (${chatCnt})</span>
                <div class="bar-chart-track"><div class="bar-chart-fill seg-chat" style="width:${(chatCnt / total) * 100}%"></div></div>
                <span>${Math.round((chatCnt / total) * 100)}%</span>
            </div>
        </div>
        <h4 style="font-size:0.78rem;color:var(--text-secondary);text-transform:uppercase;margin-top:6px;">Query History</h4>
        <table class="history-table">
            <thead><tr><th>Time</th><th>Query</th><th>Route</th><th>F / R</th><th>Latency</th></tr></thead>
            <tbody>
                ${sessionAnalytics.slice().reverse().map(x => `
                    <tr>
                        <td>${escapeHTML(x.time)}</td>
                        <td title="${escapeHTML(x.query)}">${escapeHTML(x.query.slice(0, 46))}${x.query.length > 46 ? "…" : ""}</td>
                        <td><span class="meta-pill route">${escapeHTML(x.route)}</span></td>
                        <td>${x.faithfulness.toFixed(2)} / ${x.relevance.toFixed(2)}</td>
                        <td>${(x.latency_ms / 1000).toFixed(2)}s</td>
                    </tr>
                `).join("")}
            </tbody>
        </table>
    `;
}

// ================= STUDY MODE =================
function openStudyModal() {
    syncDocumentDropdowns();
    openModal("study-modal");
}

async function generateStudyMaterial() {
    if (!isProviderReady()) {
        alert("Please configure your AI provider key first (or switch to Ollama).");
        return;
    }
    const mode = document.getElementById("study-type-select").value;
    const source = studySourceSelect.value || "ALL";
    const count = Number(document.getElementById("study-count-select").value || 5);
    const body = document.getElementById("study-modal-body");
    const btn = document.getElementById("study-generate-btn");

    btn.disabled = true;
    body.innerHTML = `<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Generating ${escapeHTML(mode.replace("_", " "))} from your documents...</p>`;

    try {
        const res = await fetch("/api/study", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ mode, source, count }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Generation failed.");

        if (data.mode === "quiz") {
            currentQuiz = data;
            quizScore = { answered: 0, correct: 0 };
            renderQuiz(data);
        } else if (data.mode === "flashcards") {
            renderFlashcards(data);
        } else {
            body.innerHTML = `<div class="chunk-preview-item">${formatMarkdown(data.markdown || "")}</div>`;
        }
    } catch (e) {
        body.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally {
        btn.disabled = false;
    }
}

function renderQuiz(quiz) {
    const body = document.getElementById("study-modal-body");
    const qs = quiz.questions || [];
    body.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="color:var(--accent-cyan);">${escapeHTML(quiz.title || "Practice Quiz")}</strong>
            <span class="meta-pill score" id="quiz-score-badge">Score: 0 / ${qs.length}</span>
        </div>
        ${qs.map((q, qi) => `
            <div class="quiz-question-card" id="quiz-q-${qi}">
                <strong>${qi + 1}. ${escapeHTML(q.question)}</strong>
                ${(q.options || []).map((opt, oi) => `
                    <button class="quiz-opt-btn" onclick="answerQuiz(${qi}, ${oi})">${escapeHTML(opt)}</button>
                `).join("")}
                <div class="quiz-explanation" id="quiz-exp-${qi}" style="display:none;"></div>
            </div>
        `).join("")}
    `;
}

function answerQuiz(qi, oi) {
    const q = currentQuiz?.questions?.[qi];
    if (!q) return;
    const card = document.getElementById(`quiz-q-${qi}`);
    const btns = card.querySelectorAll(".quiz-opt-btn");
    if (btns[0]?.disabled) return;

    const correctIdx = Number(q.answer_index ?? 0);
    btns.forEach((b, idx) => {
        b.disabled = true;
        if (idx === correctIdx) b.classList.add("correct");
        else if (idx === oi && oi !== correctIdx) b.classList.add("wrong");
    });

    quizScore.answered += 1;
    if (oi === correctIdx) quizScore.correct += 1;
    document.getElementById("quiz-score-badge").innerText = `Score: ${quizScore.correct} / ${currentQuiz.questions.length}`;
    recordMastery((currentQuiz.title || "Quiz Topic").slice(0, 42), oi === correctIdx ? 100 : 25, "Quiz");

    const exp = document.getElementById(`quiz-exp-${qi}`);
    exp.style.display = "block";
    exp.innerHTML = `<strong>${oi === correctIdx ? "Correct!" : "Review:"}</strong> ${escapeHTML(q.explanation || "")}`;
}

function renderFlashcards(data) {
    const body = document.getElementById("study-modal-body");
    const cards = data.cards || [];
    body.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="color:var(--accent-cyan);">${escapeHTML(data.title || "Flashcards")}</strong>
            <span class="help-text">Click any card to flip</span>
        </div>
        <div class="flashcards-grid">
            ${cards.map((c, i) => `
                <div class="flashcard" onclick="this.classList.toggle('flipped'); const t=this.querySelector('.flashcard-text'); const l=this.querySelector('.flashcard-label'); if(this.classList.contains('flipped')){l.innerText='ANSWER';t.innerText=this.dataset.back;}else{l.innerText='QUESTION #${i+1}';t.innerText=this.dataset.front;}"
                     data-front="${escapeHTML(c.front)}" data-back="${escapeHTML(c.back)}">
                    <span class="flashcard-label">QUESTION #${i + 1}</span>
                    <div class="flashcard-text">${escapeHTML(c.front)}</div>
                    <span class="help-text"><i class="fa-solid fa-rotate"></i> Flip</span>
                </div>
            `).join("")}
        </div>
    `;
}

// ================= VOICE INPUT =================
function toggleVoiceInput() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
        alert("Voice input is not supported in this browser. Try Chrome or Edge.");
        return;
    }

    if (isRecording && recognition) {
        recognition.stop();
        return;
    }

    recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
        isRecording = true;
        voiceBtn.classList.add("recording");
        chatQueryInput.placeholder = "Listening... speak your question";
    };

    recognition.onresult = (event) => {
        const transcript = Array.from(event.results).map(r => r[0].transcript).join("");
        chatQueryInput.value = transcript;
    };

    recognition.onerror = () => {
        isRecording = false;
        voiceBtn.classList.remove("recording");
    };

    recognition.onend = () => {
        isRecording = false;
        voiceBtn.classList.remove("recording");
        chatQueryInput.placeholder = "Ask about your syllabus, notes, follow-up questions, or live web info...";
    };

    recognition.start();
}

// ================= EXPORT MARKDOWN =================
function exportChatMarkdown() {
    if (!exportLog.length) {
        alert("Ask at least one question before exporting notes.");
        return;
    }
    const lines = [
        "# Agentic RAG — Study Notes & Trace Export",
        `Generated: ${new Date().toLocaleString()}`,
        "",
    ];
    exportLog.forEach((entry, i) => {
        const r = entry.result;
        lines.push(`## Q${i + 1}: ${entry.query}`);
        lines.push(`*Route:* \`${r.route}\` | *Source:* ${r.source_type} | *Faithfulness:* ${r.metrics.faithfulness.toFixed(2)} | *Relevance:* ${r.metrics.relevance.toFixed(2)} | *Latency:* ${((r.latency_ms || 0) / 1000).toFixed(2)}s`);
        if (r.rewritten_query) lines.push(`*Rewritten Query:* \`${r.rewritten_query}\``);
        lines.push("", r.answer, "");
        if (r.citations?.length) {
            lines.push("### Citations");
            r.citations.forEach((c, ci) => {
                lines.push(`- [${ci + 1}] **${c.source}**${c.page ? ` (Page ${c.page})` : ""}`);
            });
            lines.push("");
        }
        lines.push("---", "");
    });

    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `agentic-rag-notes-${Date.now()}.md`;
    a.click();
    URL.revokeObjectURL(url);
}

// ================= MODAL & MARKDOWN HELPERS =================
function openModal(id) { document.getElementById(id).style.display = "flex"; }
function closeModal(id) { document.getElementById(id).style.display = "none"; }

function escapeHTML(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function formatInline(s) {
    return s
        .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, "<code style='background:rgba(0,0,0,0.35);padding:1px 5px;border-radius:4px;font-family:monospace;'>$1</code>");
}

function formatMarkdown(text) {
    const escaped = escapeHTML(text || "");
    const codeBlocks = [];
    const withPlaceholders = escaped.replace(/```(?:\w+)?\n?([\s\S]*?)```/g, (_, code) => {
        const id = codeBlocks.length;
        codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
        return `@@CODEBLOCK_${id}@@`;
    });

    const lines = withPlaceholders.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const raw of lines) {
        const line = raw.trim();
        if (!line) { closeLists(); continue; }
        if (line.startsWith("@@CODEBLOCK_")) { closeLists(); out.push(line); continue; }
        if (line.startsWith("### ")) { closeLists(); out.push(`<h4>${formatInline(line.slice(4))}</h4>`); continue; }
        if (line.startsWith("## ") || line.startsWith("# ")) {
            closeLists();
            out.push(`<h3>${formatInline(line.replace(/^#+\s*/, ""))}</h3>`);
            continue;
        }
        if (/^[-*]\s+/.test(line)) {
            if (inOl) { out.push("</ol>"); inOl = false; }
            if (!inUl) { out.push("<ul>"); inUl = true; }
            out.push(`<li>${formatInline(line.replace(/^[-*]\s+/, ""))}</li>`);
            continue;
        }
        if (/^\d+\.\s+/.test(line)) {
            if (inUl) { out.push("</ul>"); inUl = false; }
            if (!inOl) { out.push("<ol>"); inOl = true; }
            out.push(`<li>${formatInline(line.replace(/^\d+\.\s+/, ""))}</li>`);
            continue;
        }
        closeLists();
        out.push(`<p>${formatInline(line)}</p>`);
    }
    closeLists();

    let html = out.join("");
    codeBlocks.forEach((cb, i) => { html = html.replace(`@@CODEBLOCK_${i}@@`, cb); });
    return html;
}


// ================= 1. CLAIM-BY-CLAIM FACT VERIFICATION =================
async function verifyMessageClaims(recIdx, btn) {
    const rec = messageRecords[recIdx];
    if (!rec) return;
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Checking...';
    const msgContent = btn.closest(".msg-content");

    try {
        const res = await fetch("/api/verify", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ answer: rec.answer, citations: rec.citations }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Verification failed");

        const existing = msgContent.querySelector(".verify-results-box");
        if (existing) existing.remove();

        const box = document.createElement("div");
        box.className = "verify-results-box";
        const s = data.summary || { verified: 0, web: 0, unsupported: 0 };
        const claimsHTML = (data.claims || []).map(c => {
            const icon = c.status === "verified" ? "🟢" : c.status === "web" ? "🟡" : "🔴";
            const meta = c.source && c.source !== "None" ? `${escapeHTML(c.source)}${c.page ? ` • p.${c.page}` : ""}` : "No source match";
            return `
                <div class="claim-item ${escapeHTML(c.status)}">
                    <strong>${icon} ${escapeHTML(c.claim)}</strong>
                    <span class="claim-quote">${meta}${c.quote ? ` — "${escapeHTML(c.quote)}"` : ""}</span>
                </div>
            `;
        }).join("");

        box.innerHTML = `
            <div class="verify-summary">
                <span style="color:var(--accent-emerald);">🟢 PDF Verified: ${s.verified}</span>
                <span style="color:#fbbf24;">🟡 Web: ${s.web}</span>
                <span style="color:var(--accent-red);">🔴 Unsupported: ${s.unsupported}</span>
            </div>
            ${claimsHTML || '<span class="help-text">No factual claims extracted.</span>'}
        `;
        msgContent.appendChild(box);
        btn.innerHTML = '<i class="fa-solid fa-check-double"></i> Verified';
        chatMessages.scrollTop = chatMessages.scrollHeight;
    } catch (e) {
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-check-double"></i> Retry Verify';
        alert("Fact verification error: " + e.message);
    }
}

// ================= 2. MOCK VIVA / ORAL EXAM SIMULATOR =================
function openVivaModal() {
    syncDocumentDropdowns();
    openModal("viva-modal");
}

function speakVivaQuestion(text) {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 0.96;
    window.speechSynthesis.speak(utter);
}

async function askNextVivaQuestion() {
    if (!isProviderReady()) {
        alert("Please configure your AI provider key first (or switch to Ollama).");
        return;
    }
    const body = document.getElementById("viva-modal-body");
    const btn = document.getElementById("viva-ask-btn");
    btn.disabled = true;
    body.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> AI Professor is preparing your viva question...</p>';

    try {
        const res = await fetch("/api/viva/question", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                source: document.getElementById("viva-source-select").value || "ALL",
                asked_questions: vivaState.asked,
                weak_topics: vivaState.weakTopics,
                difficulty: document.getElementById("viva-difficulty-select").value || "medium",
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to generate viva question");

        vivaState.current = data;
        vivaState.asked.push(data.question);

        body.innerHTML = `
            <div class="viva-question-box">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                    <span class="cat-badge">${escapeHTML(data.topic || "General")}</span>
                    <div style="display:flex;gap:6px;align-items:center;">
                        <span class="help-text">${escapeHTML(data.source_hint || "")}</span>
                        <button class="icon-action-btn" title="Read question aloud" onclick="speakVivaQuestion(vivaState.current.question)">
                            <i class="fa-solid fa-volume-high"></i>
                        </button>
                    </div>
                </div>
                <p style="font-size:0.96rem;font-weight:600;line-height:1.5;">${escapeHTML(data.question)}</p>
            </div>
            <div class="control-group">
                <label>Your Answer (type or speak)</label>
                <textarea id="viva-answer-input" class="viva-textarea" placeholder="Explain your answer as you would to an examiner..."></textarea>
            </div>
            <div style="display:flex;gap:10px;align-items:center;">
                <button class="btn btn-header" type="button" onclick="recordVivaAnswer()" id="viva-mic-btn">
                    <i class="fa-solid fa-microphone"></i> Speak Answer
                </button>
                <button class="btn btn-primary" onclick="submitVivaAnswer()" id="viva-grade-btn">
                    <i class="fa-solid fa-gavel"></i> Grade My Answer
                </button>
            </div>
            <div id="viva-feedback-area"></div>
        `;
    } catch (e) {
        body.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally {
        btn.disabled = false;
    }
}

function recordVivaAnswer() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) { alert("Voice input requires Chrome or Edge."); return; }
    const rec = new SpeechRec();
    rec.lang = "en-US";
    rec.interimResults = true;
    const micBtn = document.getElementById("viva-mic-btn");
    const box = document.getElementById("viva-answer-input");
    micBtn.innerHTML = '<i class="fa-solid fa-circle-dot"></i> Listening...';
    rec.onresult = (ev) => { box.value = Array.from(ev.results).map(r => r[0].transcript).join(""); };
    rec.onend = () => { micBtn.innerHTML = '<i class="fa-solid fa-microphone"></i> Speak Answer'; };
    rec.start();
}

async function submitVivaAnswer() {
    const ans = (document.getElementById("viva-answer-input")?.value || "").trim();
    if (!ans || !vivaState.current) { alert("Please type or speak your answer first."); return; }
    const btn = document.getElementById("viva-grade-btn");
    const area = document.getElementById("viva-feedback-area");
    btn.disabled = true;
    area.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Professor is grading your answer...</p>';

    try {
        const res = await fetch("/api/viva/grade", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                question: vivaState.current.question,
                student_answer: ans,
                key_points: vivaState.current.key_points || [],
                topic: vivaState.current.topic || "",
                source: document.getElementById("viva-source-select").value || "ALL",
            }),
        });
        const g = await res.json();
        if (!res.ok) throw new Error(g.detail || "Grading failed");

        vivaState.scores.push(g.score);
        if (g.topic) recordMastery(g.topic, g.score * 10, "Viva");
        if (g.score < 7 && g.topic && !vivaState.weakTopics.includes(g.topic)) {
            vivaState.weakTopics.push(g.topic);
        }
        const avg = vivaState.scores.reduce((a, b) => a + b, 0) / vivaState.scores.length;
        document.getElementById("viva-avg-badge").innerText = `Avg: ${avg.toFixed(1)} / 10`;

        const covered = (g.covered_terms || []).map(t => `<span class="term-chip hit">✓ ${escapeHTML(t)}</span>`).join("") || '<span class="help-text">None noted</span>';
        const missed = (g.missing_terms || []).map(t => `<span class="term-chip miss">✗ ${escapeHTML(t)}</span>`).join("") || '<span class="help-text">Great coverage!</span>';

        area.innerHTML = `
            <div class="viva-score-banner">
                <div>
                    <strong style="font-size:1.1rem;color:var(--accent-emerald);">${g.score} / 10 — ${escapeHTML(g.verdict || "")}</strong>
                    <div class="help-text">${escapeHTML(g.feedback || "")}</div>
                </div>
                <button class="btn btn-primary" onclick="askNextVivaQuestion()">Next Question &rarr;</button>
            </div>
            <div class="chunk-preview-item" style="margin-top:8px;">
                <div><strong style="font-size:0.74rem;color:var(--text-secondary);">Covered Key Terms:</strong> ${covered}</div>
                <div style="margin-top:6px;"><strong style="font-size:0.74rem;color:var(--text-secondary);">Missing Key Terms:</strong> ${missed}</div>
                <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.06);">
                    <strong style="font-size:0.74rem;color:var(--accent-cyan);">Model Viva Answer:</strong>
                    <p style="font-size:0.8rem;margin-top:3px;">${escapeHTML(g.model_answer || "")}</p>
                </div>
            </div>
        `;
    } catch (e) {
        area.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally {
        btn.disabled = false;
    }
}

// ================= 3. VISUAL KNOWLEDGE GRAPH =================
function openGraphModal() {
    syncDocumentDropdowns();
    openModal("graph-modal");
}

async function buildKnowledgeGraph() {
    if (!isProviderReady()) { alert("Please configure your AI provider key first."); return; }
    const wrap = document.getElementById("graph-canvas-wrap");
    const btn = document.getElementById("graph-build-btn");
    btn.disabled = true;
    wrap.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Extracting concept graph from your documents...</p>';

    try {
        const res = await fetch("/api/graph", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ source: document.getElementById("graph-source-select").value || "ALL" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Graph extraction failed");

        currentGraph = data;
        renderKnowledgeGraph(data);
    } catch (e) {
        wrap.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally {
        btn.disabled = false;
    }
}

function renderKnowledgeGraph(graph) {
    const wrap = document.getElementById("graph-canvas-wrap");
    const nodes = graph.nodes || [];
    const edges = graph.edges || [];
    if (!nodes.length) {
        wrap.innerHTML = '<p class="empty-list-msg">No concepts extracted.</p>';
        return;
    }

    const W = 740, H = 500, cx = W / 2, cy = H / 2;
    const colorMap = { core: "#06b6d4", method: "#8b5cf6", theory: "#10b981", term: "#60a5fa", exam: "#fbbf24" };

    // Two-ring radial layout so labels stay crisp and never pile up
    const pos = {};
    const inner = nodes.filter(n => n.group === "core").slice(0, 5);
    const outer = nodes.filter(n => !inner.includes(n));
    inner.forEach((n, i) => {
        const a = (2 * Math.PI * i) / Math.max(1, inner.length) - Math.PI / 2;
        const r = inner.length === 1 ? 0 : 95;
        pos[n.id] = { x: cx + Math.cos(a) * r, y: cy + Math.sin(a) * r };
    });
    outer.forEach((n, i) => {
        const a = (2 * Math.PI * i) / Math.max(1, outer.length) - Math.PI / 2;
        const rx = 275, ry = 190;
        pos[n.id] = { x: cx + Math.cos(a) * rx, y: cy + Math.sin(a) * ry };
    });

    const edgesSVG = edges.map(e => {
        const a = pos[e.source], b = pos[e.target];
        if (!a || !b) return "";
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        return `
            <line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="rgba(148,163,184,0.32)" stroke-width="1.5" />
            <text x="${mx}" y="${my - 3}" text-anchor="middle" class="graph-edge-label">${escapeHTML((e.relation || "").slice(0, 18))}</text>
        `;
    }).join("");

    const nodesSVG = nodes.map((n, idx) => {
        const p = pos[n.id];
        const col = colorMap[n.group] || "#06b6d4";
        const r = n.group === "core" ? 26 : 19;
        const label = (n.label || n.id).slice(0, 18);
        return `
            <g class="graph-node" onclick="selectGraphNode(${idx})">
                <circle cx="${p.x}" cy="${p.y}" r="${r}" fill="${col}33" stroke="${col}" stroke-width="2" />
                <text x="${p.x}" y="${p.y + r + 13}" text-anchor="middle" fill="#f1f5f9" font-size="10.5" font-weight="600">${escapeHTML(label)}</text>
            </g>
        `;
    }).join("");

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="100%">${edgesSVG}${nodesSVG}</svg>`;
    selectGraphNode(0);
}

function selectGraphNode(idx) {
    const n = currentGraph.nodes?.[idx];
    if (!n) return;
    const links = (currentGraph.edges || []).filter(e => e.source === n.id || e.target === n.id);
    const labelById = Object.fromEntries((currentGraph.nodes || []).map(x => [x.id, x.label]));

    const linksHTML = links.map(e => {
        const otherId = e.source === n.id ? e.target : e.source;
        const arrow = e.source === n.id ? "→" : "←";
        return `<li style="font-size:0.74rem;margin-bottom:4px;">${arrow} <strong>${escapeHTML(labelById[otherId] || otherId)}</strong> <span class="help-text">(${escapeHTML(e.relation || "related")})</span></li>`;
    }).join("");

    document.getElementById("graph-inspector").innerHTML = `
        <span class="cat-badge" style="width:fit-content;">${escapeHTML((n.group || "concept").toUpperCase())}</span>
        <h4 style="color:var(--accent-cyan);font-size:1rem;">${escapeHTML(n.label)}</h4>
        <span class="help-text">${escapeHTML(n.source || "")}${n.page ? ` • Page ${n.page}` : ""}</span>
        <p style="font-size:0.8rem;line-height:1.45;">${escapeHTML(n.summary || "")}</p>
        <div style="margin-top:6px;">
            <strong style="font-size:0.72rem;color:var(--text-secondary);text-transform:uppercase;">Connected Concepts</strong>
            <ul style="list-style:none;margin-top:6px;">${linksHTML || '<li class="help-text">No direct links</li>'}</ul>
        </div>
        <button class="btn btn-primary btn-full" style="margin-top:auto;" onclick="askAboutGraphNode('${encodeURIComponent(n.label)}')">
            <i class="fa-solid fa-comments"></i> Ask AI About This
        </button>
    `;
}

function askAboutGraphNode(encodedLabel) {
    const label = decodeURIComponent(encodedLabel);
    closeModal("graph-modal");
    chatQueryInput.value = `Explain "${label}" in detail with exam-ready points and examples from my documents.`;
    chatQueryInput.focus();
}

// ================= 4. EXAM INTELLIGENCE (PAPERS + SYLLABUS GAP) =================
function openIntelModal() {
    syncDocumentDropdowns();
    openModal("intel-modal");
}

function switchIntelTab(tab) {
    const isPapers = tab === "papers";
    document.getElementById("tab-papers-btn").classList.toggle("active", isPapers);
    document.getElementById("tab-gap-btn").classList.toggle("active", !isPapers);
    document.getElementById("intel-papers-controls").style.display = isPapers ? "flex" : "none";
    document.getElementById("intel-gap-controls").style.display = isPapers ? "none" : "flex";
}

async function runPaperAnalysis() {
    if (!isProviderReady()) { alert("Please configure your AI provider key first."); return; }
    const src = document.getElementById("papers-source-select").value;
    const body = document.getElementById("intel-modal-body");
    const btn = document.getElementById("papers-run-btn");
    btn.disabled = true;
    body.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Detecting repeated topics and building predicted mock paper...</p>';

    try {
        const res = await fetch("/api/analyze/papers", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ sources: src === "ALL" ? null : [src] }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Analysis failed");

        const topicsHTML = (data.topics || []).map(t => {
            const pCls = String(t.priority || "medium").toLowerCase();
            return `
                <tr>
                    <td><strong>${escapeHTML(t.topic)}</strong><div class="help-text">${escapeHTML(t.sample_question || "")}</div></td>
                    <td><span class="priority-badge priority-${pCls}">${escapeHTML(t.priority)}</span></td>
                    <td>${t.frequency || 1}x</td>
                    <td>${escapeHTML(t.marks_estimate || "")}</td>
                </tr>
            `;
        }).join("");

        const mockHTML = (data.predicted_paper || []).map(q => `
            <div class="chunk-preview-item">
                <div class="chunk-preview-head"><span>Q${q.q_no}. ${escapeHTML(q.focus_topic || "")}</span><span>${q.marks || 10} Marks</span></div>
                <div class="chunk-preview-text">${escapeHTML(q.question)}</div>
            </div>
        `).join("");

        body.innerHTML = `
            <p style="color:var(--text-secondary);">${escapeHTML(data.summary || "")}</p>
            <h4 style="color:var(--accent-cyan);font-size:0.8rem;text-transform:uppercase;">Topic Priority Ranking</h4>
            <table class="history-table">
                <thead><tr><th>Topic / Sample Q</th><th>Priority</th><th>Freq</th><th>Marks</th></tr></thead>
                <tbody>${topicsHTML}</tbody>
            </table>
            <h4 style="color:var(--accent-cyan);font-size:0.8rem;text-transform:uppercase;margin-top:8px;">Predicted Mock Paper</h4>
            ${mockHTML}
        `;
    } catch (e) {
        body.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally {
        btn.disabled = false;
    }
}

async function runGapAnalysis() {
    if (!isProviderReady()) { alert("Please configure your AI provider key first."); return; }
    const syl = document.getElementById("gap-syllabus-select").value;
    const notes = document.getElementById("gap-notes-select").value;
    if (!syl) { alert("Please upload a Syllabus PDF first."); return; }

    const body = document.getElementById("intel-modal-body");
    const btn = document.getElementById("gap-run-btn");
    btn.disabled = true;
    body.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Auditing Notes coverage against Syllabus topics...</p>';

    try {
        const res = await fetch("/api/analyze/gap", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                syllabus_source: syl,
                notes_sources: notes === "ALL" ? null : [notes],
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Gap analysis failed");

        const pct = Math.max(0, Math.min(100, Number(data.coverage_percent || 0)));
        const barCol = pct >= 75 ? "var(--accent-emerald)" : pct >= 45 ? "#fbbf24" : "var(--accent-red)";
        const rowsHTML = (data.items || []).map(it => {
            const st = String(it.status || "Missing").toLowerCase();
            return `
                <tr>
                    <td><strong>${escapeHTML(it.topic)}</strong><div class="help-text">${escapeHTML(it.unit || "")}</div></td>
                    <td><span class="priority-badge gap-${st}">${escapeHTML(it.status)}</span></td>
                    <td>${escapeHTML(it.matched_source || "—")}</td>
                    <td style="font-size:0.72rem;color:var(--text-secondary);">${escapeHTML(it.gap_note || "")}</td>
                </tr>
            `;
        }).join("");

        body.innerHTML = `
            <div class="coverage-meter-wrap">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong>Syllabus Coverage: ${pct}%</strong>
                    <span class="help-text">${escapeHTML(data.syllabus_source)} vs ${(data.notes_sources || []).length} notes file(s)</span>
                </div>
                <div class="progress-bar-bg" style="height:10px;"><div style="width:${pct}%;height:100%;background:${barCol};border-radius:6px;"></div></div>
                <span class="help-text">${escapeHTML(data.summary || "")}</span>
            </div>
            <table class="history-table">
                <thead><tr><th>Syllabus Topic</th><th>Status</th><th>Matched In</th><th>Action</th></tr></thead>
                <tbody>${rowsHTML}</tbody>
            </table>
        `;
    } catch (e) {
        body.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally {
        btn.disabled = false;
    }
}


// ================= V4.0: URL INGEST, DEBATE, PODCAST, CHEAT SHEET, SHEET GRADER, MASTERY, BENCHMARK =================

// --- YouTube & Web Article Ingestion ---
async function ingestUrl() {
    const input = document.getElementById("url-ingest-input");
    const btn = document.getElementById("url-ingest-btn");
    const url = (input?.value || "").trim();
    if (!url) { alert("Paste a YouTube lecture or web article URL first."); return; }

    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';
    try {
        const res = await fetch("/api/ingest/url", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ url, category: uploadCategorySelect.value || "Notes" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "URL ingestion failed");
        input.value = "";
        appendSystemMessage(`Indexed **${data.filename}** (${data.type === "youtube" ? "YouTube Lecture with timestamps" : "Web Article"} — ${data.chunks} chunks).`, "info");
        await checkSystemStatus();
    } catch (e) {
        appendSystemMessage(`URL ingestion failed: ${e.message}`, "error");
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-link"></i>';
    }
}

// --- Multi-Agent Debate Mode (Live SSE) ---
async function runDebateQuery(query) {
    appendUserMessage(query);
    chatQueryInput.value = "";
    isThinking = true;
    toggleInputState(true);

    const stack = document.createElement("div");
    stack.className = "chat-msg assistant-msg debate-stack";
    stack.innerHTML = `<div class="help-text" style="color:var(--accent-cyan);font-weight:600;"><i class="fa-solid fa-people-arrows"></i> Multi-Agent Debate running (Draft → Strict Examiner → Final Synthesizer)...</div>`;
    chatMessages.appendChild(stack);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    const cardEls = {};
    try {
        const res = await fetch("/api/debate/stream", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                query,
                source: filterSourceSelect.value || "ALL",
                category: filterCategorySelect.value || "ALL",
            }),
        });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Debate request failed");
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const parts = buffer.split("\n\n");
            buffer = parts.pop() || "";

            for (const part of parts) {
                let ev = "message", dataLine = "";
                for (const line of part.split("\n")) {
                    if (line.startsWith("event:")) ev = line.slice(6).trim();
                    else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
                }
                if (!dataLine) continue;
                const payload = JSON.parse(dataLine);

                if (ev === "agent_start") {
                    const card = document.createElement("div");
                    card.className = `debate-card ${payload.agent}`;
                    card.innerHTML = `
                        <div class="debate-head">
                            <span><i class="fa-solid fa-spinner fa-spin"></i> ${escapeHTML(payload.label)}</span>
                            <span class="help-text">${escapeHTML(payload.role || "")}</span>
                        </div>
                        <div class="debate-body help-text">Thinking...</div>
                    `;
                    stack.appendChild(card);
                    cardEls[payload.agent] = card;
                    chatMessages.scrollTop = chatMessages.scrollHeight;
                } else if (ev === "agent_done") {
                    const card = cardEls[payload.agent];
                    if (card) {
                        card.querySelector(".debate-head span").innerHTML = `<i class="fa-solid fa-check-circle"></i> ${escapeHTML(payload.label)}`;
                        card.querySelector(".debate-body").className = "debate-body msg-content";
                        card.querySelector(".debate-body").style.cssText = "padding:0;background:none;border:none;font-size:0.84rem;";
                        card.querySelector(".debate-body").innerHTML = formatMarkdown(payload.content || "");
                        chatMessages.scrollTop = chatMessages.scrollHeight;
                    }
                } else if (ev === "result") {
                    exportLog.push({
                        query: `[DEBATE] ${query}`,
                        result: {
                            route: "MULTI_AGENT_DEBATE",
                            source_type: "3-Agent Peer Review",
                            metrics: { faithfulness: 0.95, relevance: 0.95 },
                            latency_ms: payload.latency_ms,
                            answer: payload.final,
                            citations: payload.citations || [],
                        },
                    });
                    lastCitations = payload.citations || [];
                    chatHistory.push({ role: "user", content: query });
                    chatHistory.push({ role: "assistant", content: payload.final });
                } else if (ev === "error") {
                    throw new Error(payload.detail || "Debate stream error");
                }
            }
        }
    } catch (e) {
        appendSystemMessage(`Debate error: ${e.message}`, "error");
    } finally {
        isThinking = false;
        toggleInputState(false);
    }
}

// --- AI Studio Hub Navigation ---
let activeStudioTab = "podcast";
let podcastData = null;
let podcastState = { playing: false, index: 0, rate: 1.05 };
let currentCheatSheet = null;
let currentBenchmark = null;

function openStudioModal(tab = "podcast") {
    openModal("studio-modal");
    switchStudioTab(tab);
}

function docOptionsHTML(includeAll = true) {
    const all = includeAll ? '<option value="ALL">All Documents</option>' : "";
    return all + indexedDocs.map(d => `<option value="${escapeHTML(d.filename)}">${escapeHTML(d.filename)}</option>`).join("");
}

function switchStudioTab(tab) {
    if (tab !== "podcast") stopPodcast();
    activeStudioTab = tab;
    ["podcast", "cheatsheet", "sheet", "mastery", "benchmark"].forEach(t => {
        document.getElementById(`stab-${t}`)?.classList.toggle("active", t === tab);
    });
    const body = document.getElementById("studio-modal-body");

    if (tab === "podcast") {
        body.innerHTML = `
            <div class="studio-toolbar">
                <select id="pod-source" class="styled-select compact">${docOptionsHTML(true)}</select>
                <button class="btn btn-primary" id="pod-gen-btn" onclick="generatePodcast()"><i class="fa-solid fa-microphone-lines"></i> Generate Episode</button>
                <span class="help-text">NotebookLM-style 2-host audio revision (Maya &amp; Prof. Arjun)</span>
            </div>
            <div id="pod-area">${podcastData ? "" : '<p class="empty-list-msg">Pick a document and click <strong>Generate Episode</strong> to create a playable 2-host revision podcast!</p>'}</div>
        `;
        if (podcastData) renderPodcast(podcastData);
    } else if (tab === "cheatsheet") {
        body.innerHTML = `
            <div class="studio-toolbar">
                <select id="cs-source" class="styled-select compact">${docOptionsHTML(true)}</select>
                <button class="btn btn-primary" id="cs-gen-btn" onclick="generateCheatSheet()"><i class="fa-solid fa-bolt"></i> Generate 1-Page Sheet</button>
                <button class="btn btn-header" onclick="printCheatSheet()"><i class="fa-solid fa-print"></i> Print / Save PDF</button>
                <button class="btn btn-header" onclick="downloadCheatSheetHTML()"><i class="fa-solid fa-download"></i> Download HTML</button>
            </div>
            <div id="cs-area">${currentCheatSheet ? "" : '<p class="empty-list-msg">Click <strong>Generate 1-Page Sheet</strong> for a printable exam revision sheet with definitions, comparisons, mnemonics &amp; top questions.</p>'}</div>
        `;
        if (currentCheatSheet) renderCheatSheet(currentCheatSheet);
    } else if (tab === "sheet") {
        body.innerHTML = `
            <div class="studio-toolbar">
                <select id="sheet-source" class="styled-select compact">${docOptionsHTML(true)}</select>
                <input type="number" id="sheet-max-marks" value="10" min="1" max="100" class="styled-select compact" style="width:82px;min-width:72px;" title="Max Marks" />
                <span class="help-text">Max marks</span>
            </div>
            <div class="control-group">
                <label>Question Prompt (optional)</label>
                <input type="text" id="sheet-question" class="styled-select" placeholder="e.g. Explain Recruitment vs Selection with process steps" />
            </div>
            <div class="control-group">
                <label>Upload Handwritten / Printed Answer Photo (.png, .jpg, .webp)</label>
                <input type="file" id="sheet-file" accept=".png,.jpg,.jpeg,.webp" class="styled-select" />
            </div>
            <button class="btn btn-primary" id="sheet-grade-btn" onclick="submitSheetGrade()" style="width:fit-content;">
                <i class="fa-solid fa-award"></i> Grade Answer Sheet (Vision AI)
            </button>
            <div id="sheet-result-area"></div>
        `;
    } else if (tab === "mastery") {
        renderMasteryHeatmap();
    } else if (tab === "benchmark") {
        body.innerHTML = `
            <div class="studio-toolbar">
                <select id="bench-source" class="styled-select compact">${docOptionsHTML(true)}</select>
                <select id="bench-count" class="styled-select compact">
                    <option value="3">3 test questions</option>
                    <option value="4" selected>4 test questions</option>
                    <option value="5">5 test questions</option>
                </select>
                <button class="btn btn-primary" id="bench-run-btn" onclick="runBenchmarkLab()"><i class="fa-solid fa-flask"></i> Run Benchmark</button>
                <button class="btn btn-header" onclick="exportBenchmarkReport()"><i class="fa-solid fa-file-export"></i> Export Report (.md)</button>
            </div>
            <div id="bench-area">${currentBenchmark ? "" : '<p class="empty-list-msg">Automatically compares <strong>Naive RAG</strong> vs <strong>Agentic CRAG</strong> on your uploaded PDFs and exports PPT-ready charts &amp; tables.</p>'}</div>
        `;
        if (currentBenchmark) renderBenchmark(currentBenchmark);
    }
}

// --- Podcast Generator & Two-Voice TTS Player ---
async function generatePodcast() {
    if (!isProviderReady()) { alert("Please configure your AI provider key first."); return; }
    const btn = document.getElementById("pod-gen-btn");
    const area = document.getElementById("pod-area");
    btn.disabled = true;
    area.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Writing 2-host podcast script from your notes...</p>';
    try {
        const res = await fetch("/api/podcast", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ source: document.getElementById("pod-source").value || "ALL" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Podcast failed");
        podcastData = data;
        podcastState = { playing: false, index: 0, rate: 1.05 };
        renderPodcast(data);
    } catch (e) {
        area.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally { btn.disabled = false; }
}

function renderPodcast(data) {
    const area = document.getElementById("pod-area");
    if (!area) return;
    const lines = data.lines || [];
    area.innerHTML = `
        <div class="podcast-player-bar">
            <strong style="color:var(--accent-cyan);margin-right:auto;">🎙 ${escapeHTML(data.title || "Revision Episode")} (${escapeHTML(data.duration_est || "2 min")})</strong>
            <button class="btn btn-primary" onclick="playPodcast()"><i class="fa-solid fa-play"></i> Play</button>
            <button class="btn btn-header" onclick="stopPodcast()"><i class="fa-solid fa-stop"></i> Stop</button>
            <select class="styled-select compact" onchange="podcastState.rate = Number(this.value)">
                <option value="0.95">0.95x</option>
                <option value="1.05" selected>1.05x</option>
                <option value="1.25">1.25x</option>
                <option value="1.45">1.45x</option>
            </select>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;margin-top:10px;">
            ${lines.map((l, i) => `
                <div class="podcast-line" id="pod-line-${i}" onclick="speakPodcastFrom(${i})">
                    <div class="podcast-speaker ${String(l.speaker).toLowerCase().includes("maya") ? "speaker-maya" : "speaker-arjun"}">${escapeHTML(l.speaker)}</div>
                    <div style="font-size:0.84rem;">${escapeHTML(l.text)}</div>
                </div>
            `).join("")}
        </div>
    `;
}

function playPodcast() { speakPodcastFrom(podcastState.index || 0); }

function speakPodcastFrom(idx) {
    if (!("speechSynthesis" in window)) { alert("Browser speech synthesis unavailable."); return; }
    if (!podcastData?.lines?.length) return;
    window.speechSynthesis.cancel();
    podcastState.playing = true;
    podcastState.index = idx;

    const lines = podcastData.lines;
    const voices = window.speechSynthesis.getVoices();
    const femaleVoice = voices.find(v => /zira|aria|jenny|samantha|female|google us english/i.test(v.name)) || voices[0];
    const maleVoice = voices.find(v => /david|mark|guy|daniel|male|google uk english male/i.test(v.name) && v !== femaleVoice) || voices[1] || voices[0];

    const speakNext = (i) => {
        if (!podcastState.playing || i >= lines.length) {
            podcastState.playing = false;
            podcastState.index = 0;
            document.querySelectorAll(".podcast-line.speaking").forEach(el => el.classList.remove("speaking"));
            return;
        }
        podcastState.index = i;
        document.querySelectorAll(".podcast-line.speaking").forEach(el => el.classList.remove("speaking"));
        const el = document.getElementById(`pod-line-${i}`);
        if (el) { el.classList.add("speaking"); el.scrollIntoView({ behavior: "smooth", block: "nearest" }); }

        const line = lines[i];
        const utter = new SpeechSynthesisUtterance(line.text);
        const isMaya = String(line.speaker).toLowerCase().includes("maya");
        if (isMaya && femaleVoice) utter.voice = femaleVoice;
        if (!isMaya && maleVoice) utter.voice = maleVoice;
        utter.pitch = isMaya ? 1.12 : 0.9;
        utter.rate = podcastState.rate || 1.05;
        utter.onend = () => speakNext(i + 1);
        window.speechSynthesis.speak(utter);
    };
    speakNext(idx);
}

function stopPodcast() {
    podcastState.playing = false;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    document.querySelectorAll(".podcast-line.speaking").forEach(el => el.classList.remove("speaking"));
}

// --- Printable 1-Page Exam Cheat Sheet ---
async function generateCheatSheet() {
    if (!isProviderReady()) { alert("Please configure your AI provider key first."); return; }
    const btn = document.getElementById("cs-gen-btn");
    const area = document.getElementById("cs-area");
    btn.disabled = true;
    area.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Building crisp 1-page exam cheat sheet...</p>';
    try {
        const res = await fetch("/api/cheatsheet", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ source: document.getElementById("cs-source").value || "ALL" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed");
        currentCheatSheet = data;
        renderCheatSheet(data);
    } catch (e) {
        area.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally { btn.disabled = false; }
}

function buildCheatSheetInnerHTML(cs) {
    const defs = (cs.definitions || []).map(d => `<li><strong>${escapeHTML(d.term)}:</strong> ${escapeHTML(d.def)}</li>`).join("");
    const pts = (cs.key_points || []).map(p => `<li>${escapeHTML(p)}</li>`).join("");
    const comps = (cs.comparisons || []).map(c => `<li><strong>${escapeHTML(c.topic)}:</strong> ${escapeHTML(c.point)}</li>`).join("");
    const mnem = (cs.mnemonics || []).map(m => `<li>${escapeHTML(m)}</li>`).join("");
    const topQ = (cs.top_questions || []).map(q => `<li>${escapeHTML(q)}</li>`).join("");
    return `
        <h2>${escapeHTML(cs.title || "Exam Cheat Sheet")}</h2>
        <div style="font-size:0.68rem;color:#475569;margin-bottom:10px;">Sources: ${escapeHTML((cs.sources || []).join(", "))} • Generated by College Agentic RAG</div>
        <div class="cheatsheet-grid">
            <div class="cs-box"><h4>Key Definitions</h4><ul>${defs}</ul></div>
            <div class="cs-box"><h4>Key Concepts &amp; Points</h4><ul>${pts}</ul></div>
            <div class="cs-box"><h4>Comparisons (A vs B)</h4><ul>${comps}</ul></div>
            <div class="cs-box"><h4>Mnemonics &amp; Memory Tricks</h4><ul>${mnem}</ul></div>
        </div>
        <div class="cs-box" style="margin-top:10px;"><h4>Top Predicted Exam Questions</h4><ol style="margin-left:18px;">${topQ}</ol></div>
    `;
}

function renderCheatSheet(cs) {
    const area = document.getElementById("cs-area");
    if (area) area.innerHTML = `<div class="cheatsheet-preview">${buildCheatSheetInnerHTML(cs)}</div>`;
}

function cheatSheetStandaloneDoc(cs) {
    return `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${escapeHTML(cs.title || "Cheat Sheet")}</title>
        <style>body{font-family:Inter,Arial,sans-serif;margin:18px;color:#0f172a;font-size:12px;line-height:1.4;}
        h2{font-size:18px;border-bottom:2px solid #0284c7;padding-bottom:4px;color:#0c4a6e;}
        .cheatsheet-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
        .cs-box{border:1px solid #cbd5e1;border-radius:6px;padding:10px;background:#f8fafc;}
        h4{margin:0 0 6px 0;font-size:11px;color:#0369a1;text-transform:uppercase;}
        ul,ol{margin:0;padding-left:16px;}li{margin-bottom:3px;}</style></head>
        <body>${buildCheatSheetInnerHTML(cs)}</body></html>`;
}

function printCheatSheet() {
    if (!currentCheatSheet) { alert("Generate a cheat sheet first."); return; }
    const w = window.open("", "_blank");
    w.document.write(cheatSheetStandaloneDoc(currentCheatSheet));
    w.document.close();
    w.focus();
    setTimeout(() => w.print(), 300);
}

function downloadCheatSheetHTML() {
    if (!currentCheatSheet) { alert("Generate a cheat sheet first."); return; }
    const blob = new Blob([cheatSheetStandaloneDoc(currentCheatSheet)], { type: "text/html;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `cheat-sheet-${Date.now()}.html`;
    a.click();
}

// --- Handwritten Answer-Sheet Grader (Vision AI) ---
async function submitSheetGrade() {
    if (!isProviderReady()) { alert("Configure a Vision-capable provider (Gemini or OpenAI) first."); return; }
    const fileInputEl = document.getElementById("sheet-file");
    const file = fileInputEl?.files?.[0];
    if (!file) { alert("Please select a photo of your answer sheet."); return; }
    const btn = document.getElementById("sheet-grade-btn");
    const area = document.getElementById("sheet-result-area");
    btn.disabled = true;
    area.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Reading handwriting &amp; grading against your notes...</p>';

    const fd = new FormData();
    fd.append("file", file);
    fd.append("question", document.getElementById("sheet-question").value || "");
    fd.append("max_marks", document.getElementById("sheet-max-marks").value || "10");
    fd.append("source", document.getElementById("sheet-source").value || "ALL");

    try {
        const res = await fetch("/api/grade/sheet", { method: "POST", headers: buildAuthHeaders(), body: fd });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || "Grading failed");
        const pct = Math.round((d.marks_awarded / (d.max_marks || 10)) * 100);
        const topicLabel = (document.getElementById("sheet-question").value || file.name).slice(0, 40);
        recordMastery(topicLabel, pct, "Sheet Grader");

        area.innerHTML = `
            <div class="viva-score-banner">
                <div>
                    <strong style="font-size:1.15rem;color:var(--accent-emerald);">${d.marks_awarded} / ${d.max_marks} marks (Grade: ${escapeHTML(d.grade || "")})</strong>
                    <div class="help-text">${escapeHTML(d.feedback || "")}</div>
                </div>
            </div>
            <div class="chunk-preview-item" style="margin-top:8px;">
                <div class="chunk-preview-head"><span>Transcribed Answer</span><span>${pct}%</span></div>
                <div class="chunk-preview-text" style="font-style:italic;color:var(--text-secondary);">${escapeHTML(d.transcription || "")}</div>
            </div>
            <div class="chunk-preview-item" style="margin-top:8px;">
                <div><strong style="font-size:0.74rem;color:var(--accent-emerald);">Strengths:</strong> ${(d.strengths || []).map(s => `<span class="term-chip hit">✓ ${escapeHTML(s)}</span>`).join("")}</div>
                <div style="margin-top:6px;"><strong style="font-size:0.74rem;color:var(--accent-red);">Missing Points:</strong> ${(d.missing_points || []).map(s => `<span class="term-chip miss">✗ ${escapeHTML(s)}</span>`).join("")}</div>
                <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.06);">
                    <strong style="font-size:0.74rem;color:var(--accent-cyan);">Full-Marks Improved Rewrite:</strong>
                    <div style="font-size:0.8rem;margin-top:4px;">${formatMarkdown(d.improved_answer || "")}</div>
                </div>
            </div>
        `;
    } catch (e) {
        area.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally { btn.disabled = false; }
}

// --- Personalized Mastery Heatmap (Spaced Repetition) ---
function loadMastery() {
    try { return JSON.parse(localStorage.getItem("rag_mastery_map") || "{}"); } catch { return {}; }
}

function recordMastery(topic, scorePct, source) {
    const key = String(topic || "General").trim();
    if (!key) return;
    const map = loadMastery();
    const cur = map[key] || { topic: key, avg: 0, attempts: 0, last: "", source };
    cur.attempts += 1;
    cur.avg = Math.round(((cur.avg * (cur.attempts - 1)) + Number(scorePct || 0)) / cur.attempts);
    cur.last = new Date().toLocaleDateString();
    cur.source = source;
    map[key] = cur;
    localStorage.setItem("rag_mastery_map", JSON.stringify(map));
}

function clearMastery() {
    if (!confirm("Reset your Mastery Heatmap history?")) return;
    localStorage.removeItem("rag_mastery_map");
    renderMasteryHeatmap();
}

function renderMasteryHeatmap() {
    const body = document.getElementById("studio-modal-body");
    const items = Object.values(loadMastery()).sort((a, b) => a.avg - b.avg);
    if (!items.length) {
        body.innerHTML = '<p class="empty-list-msg">Complete a <strong>Quiz</strong>, <strong>Mock Viva</strong>, or <strong>Answer-Sheet Grade</strong> and your color-coded Mastery Heatmap will automatically track your strong &amp; weak topics here!</p>';
        return;
    }
    body.innerHTML = `
        <div class="studio-toolbar">
            <strong style="color:var(--accent-cyan);">Topic Mastery Heatmap (${items.length} topics tracked)</strong>
            <span class="help-text">🟢 Mastered (≥80%) • 🟡 Developing (50–79%) • 🔴 Weak (&lt;50%)</span>
            <button class="btn btn-clear-chat" style="margin-left:auto;" onclick="clearMastery()">Reset</button>
        </div>
        <div class="heatmap-grid">
            ${items.map(it => {
                const cls = it.avg >= 80 ? "mastered" : it.avg >= 50 ? "developing" : "weak";
                const col = it.avg >= 80 ? "var(--accent-emerald)" : it.avg >= 50 ? "#fbbf24" : "var(--accent-red)";
                return `
                    <div class="heatmap-tile ${cls}">
                        <strong style="font-size:0.84rem;">${escapeHTML(it.topic)}</strong>
                        <div style="font-family:var(--font-mono);font-size:1.3rem;font-weight:700;color:${col};">${it.avg}%</div>
                        <span class="help-text">${it.attempts} attempt(s) • ${escapeHTML(it.source || "")} • ${escapeHTML(it.last || "")}</span>
                        <button class="chip-btn" style="margin-top:4px;width:fit-content;" onclick="closeModal('studio-modal'); useQuickPrompt('Teach me ${escapeHTML(it.topic)} step-by-step for exams with examples.');">Revise Topic &rarr;</button>
                    </div>
                `;
            }).join("")}
        </div>
    `;
}

// --- Benchmark Lab (Naive RAG vs Agentic CRAG Report) ---
async function runBenchmarkLab() {
    if (!isProviderReady()) { alert("Configure your AI provider key first."); return; }
    const btn = document.getElementById("bench-run-btn");
    const area = document.getElementById("bench-area");
    btn.disabled = true;
    area.innerHTML = '<p class="empty-list-msg"><i class="fa-solid fa-spinner fa-spin"></i> Running automated Naive RAG vs Agentic CRAG benchmark (takes ~20–45s)...</p>';
    try {
        const res = await fetch("/api/benchmark", {
            method: "POST",
            headers: buildAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                source: document.getElementById("bench-source").value || "ALL",
                num_questions: Number(document.getElementById("bench-count").value || 4),
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Benchmark failed");
        currentBenchmark = data;
        renderBenchmark(data);
    } catch (e) {
        area.innerHTML = `<p class="empty-list-msg" style="color:var(--accent-red);">Error: ${escapeHTML(e.message)}</p>`;
    } finally { btn.disabled = false; }
}

function renderBenchmark(data) {
    const area = document.getElementById("bench-area");
    if (!area) return;
    const s = data.summary;
    const bar = (label, nVal, aVal) => `
        <div style="margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;font-size:0.74rem;margin-bottom:4px;">
                <strong>${label}</strong>
                <span><span style="color:#fbbf24;">Naive: ${nVal}</span> | <span style="color:var(--accent-cyan);">Agentic: ${aVal}</span></span>
            </div>
            <div class="bar-chart-track" style="height:10px;margin-bottom:3px;"><div style="width:${Math.min(100, nVal * 100)}%;height:100%;background:#fbbf24;border-radius:6px;"></div></div>
            <div class="bar-chart-track" style="height:10px;"><div style="width:${Math.min(100, aVal * 100)}%;height:100%;background:var(--accent-cyan);border-radius:6px;"></div></div>
        </div>
    `;

    area.innerHTML = `
        <div class="analytics-kpi-grid" style="margin-top:8px;">
            <div class="analytics-kpi"><div class="kpi-val" style="color:var(--accent-cyan);">${s.agentic_avg_f}</div><div class="kpi-lbl">Agentic Faithfulness</div></div>
            <div class="analytics-kpi"><div class="kpi-val" style="color:#fbbf24;">${s.naive_avg_f}</div><div class="kpi-lbl">Naive Faithfulness</div></div>
            <div class="analytics-kpi"><div class="kpi-val" style="color:var(--accent-emerald);">${s.fallback_rate_pct}%</div><div class="kpi-lbl">CRAG Fallback Rate</div></div>
            <div class="analytics-kpi"><div class="kpi-val">${s.agentic_avg_s}s</div><div class="kpi-lbl">Avg Agentic Latency</div></div>
        </div>
        <div class="bench-chart-box" style="margin-top:10px;">
            ${bar("Average Faithfulness (0.0 – 1.0)", s.naive_avg_f, s.agentic_avg_f)}
            ${bar("Average Relevance (0.0 – 1.0)", s.naive_avg_r, s.agentic_avg_r)}
        </div>
        <table class="history-table" style="margin-top:10px;">
            <thead><tr><th>Test Question</th><th>Route</th><th>Naive F/R</th><th>Agentic F/R</th><th>Latency (N/A)</th></tr></thead>
            <tbody>
                ${(data.rows || []).map(r => `
                    <tr>
                        <td>${escapeHTML(r.question)}</td>
                        <td><span class="meta-pill route">${escapeHTML(r.agentic_route)}</span></td>
                        <td style="color:#fbbf24;">${r.naive_f} / ${r.naive_r}</td>
                        <td style="color:var(--accent-cyan);font-weight:700;">${r.agentic_f} / ${r.agentic_r}</td>
                        <td>${(r.naive_ms/1000).toFixed(1)}s / ${(r.agentic_ms/1000).toFixed(1)}s</td>
                    </tr>
                `).join("")}
            </tbody>
        </table>
    `;
}

function exportBenchmarkReport() {
    if (!currentBenchmark) { alert("Run a benchmark first."); return; }
    const s = currentBenchmark.summary;
    const lines = [
        "# Agentic CRAG vs Naive RAG — Benchmark Evaluation Report",
        `Generated: ${new Date().toLocaleString()}`,
        `Sources: ${(currentBenchmark.sources || []).join(", ")}`,
        "",
        "## Summary Metrics",
        `| Metric | Naive RAG | Agentic CRAG |`,
        `| :--- | :---: | :---: |`,
        `| Avg Faithfulness | ${s.naive_avg_f} | **${s.agentic_avg_f}** |`,
        `| Avg Relevance | ${s.naive_avg_r} | **${s.agentic_avg_r}** |`,
        `| Avg Latency (s) | ${s.naive_avg_s} | ${s.agentic_avg_s} |`,
        `| CRAG Web Fallback Rate | 0% | ${s.fallback_rate_pct}% |`,
        "",
        "## Question-by-Question Breakdown",
        "| Question | Route | Naive (F/R) | Agentic (F/R) |",
        "| :--- | :---: | :---: | :---: |",
        ...(currentBenchmark.rows || []).map(r => `| ${r.question} | ${r.agentic_route} | ${r.naive_f}/${r.naive_r} | ${r.agentic_f}/${r.agentic_r} |`),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `benchmark-report-${Date.now()}.md`;
    a.click();
}
