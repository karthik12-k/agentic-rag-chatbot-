// DOM Elements
const openaiKeyInput = document.getElementById("openai-key-input");
const tavilyKeyInput = document.getElementById("tavily-key-input");
const apiStatusBadge = document.getElementById("api-status-badge");
const apiStatusText = document.getElementById("api-status-text");
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const uploadProgressContainer = document.getElementById("upload-progress-container");
const uploadingFilename = document.getElementById("uploading-filename");
const uploadingPercentage = document.getElementById("uploading-percentage");
const uploadingProgressBar = document.getElementById("uploading-progress-bar");
const indexedFilesList = document.getElementById("indexed-files-list");
const chatMessages = document.getElementById("chat-messages");
const chatQueryInput = document.getElementById("chat-query-input");
const sendQueryBtn = document.getElementById("send-query-btn");

// Trace Elements
const activeTraceOverlay = document.getElementById("active-trace-overlay");
const currentRoutingBadge = document.getElementById("current-routing-badge");
const traceStepsTimeline = document.getElementById("trace-steps-timeline");

// Analytics Elements
const faithfulnessVal = document.getElementById("faithfulness-val");
const relevanceVal = document.getElementById("relevance-val");
const analyticsRoute = document.getElementById("analytics-route");
const analyticsSourceType = document.getElementById("analytics-source-type");
const citationsContainer = document.getElementById("citations-container");
const evaluatorReasoningText = document.getElementById("evaluator-reasoning-text");

// State
let openAiKey = "";
let tavilyKey = "";
let isThinking = false;
let backendApiConfigured = false;

// Initialize
window.addEventListener("DOMContentLoaded", () => {
    loadSettings();
    checkSystemStatus();
    setupDragAndDrop();
});

// Settings Management
function loadSettings() {
    openAiKey = localStorage.getItem("openai_api_key") || "";
    tavilyKey = localStorage.getItem("tavily_api_key") || "";
    
    openaiKeyInput.value = openAiKey;
    tavilyKeyInput.value = tavilyKey;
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
    openAiKey = openaiKeyInput.value.trim();
    tavilyKey = tavilyKeyInput.value.trim();
    
    localStorage.setItem("openai_api_key", openAiKey);
    localStorage.setItem("tavily_api_key", tavilyKey);
    
    alert("Settings saved locally!");
    checkSystemStatus();
}

async function checkSystemStatus() {
    const headers = {};
    if (openAiKey) headers["x-openai-api-key"] = openAiKey;
    
    try {
        const response = await fetch("/api/status", { headers });
        const data = await response.json();
        
        backendApiConfigured = data.api_configured;
        
        if (backendApiConfigured || openAiKey) {
            apiStatusBadge.className = "status-badge status-connected";
            apiStatusText.innerText = "Keys Configured";
            if (!openAiKey) {
                openaiKeyInput.placeholder = "sk-proj-... (Loaded from server default)";
            } else {
                openaiKeyInput.placeholder = "sk-proj-...";
            }
        } else {
            apiStatusBadge.className = "status-badge status-disconnected";
            apiStatusText.innerText = "Keys Unconfigured";
            openaiKeyInput.placeholder = "sk-proj-...";
        }
        
        renderIndexedFiles(data.indexed_files || []);
    } catch (e) {
        console.error("Error fetching system status:", e);
        apiStatusBadge.className = "status-badge status-disconnected";
        apiStatusText.innerText = "Connection Failed";
    }
}

function renderIndexedFiles(files) {
    if (files.length === 0) {
        indexedFilesList.innerHTML = '<li class="empty-list-msg">No documents indexed in vector DB yet.</li>';
        return;
    }
    
    indexedFilesList.innerHTML = files.map(file => `
        <li>
            <div class="doc-info">
                <i class="fa-solid fa-file-invoice"></i>
                <span class="doc-name" title="${file}">${file}</span>
            </div>
            <span class="badge" style="background: rgba(16, 185, 129, 0.1); border-color: rgba(16, 185, 129, 0.2); color: var(--accent-emerald);">Indexed</span>
        </li>
    `).join("");
}

// Drag and Drop Files
function setupDragAndDrop() {
    const browseLink = dropZone.querySelector(".browse-link");
    
    browseLink.addEventListener("click", () => fileInput.click());
    
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files[0]);
        }
    });
    
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
    
    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });
    
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });
}

async function uploadFile(file) {
    if (!openAiKey && !backendApiConfigured) {
        alert("Please save your OpenAI API Key first.");
        return;
    }
    
    const formData = new FormData();
    formData.append("file", file);
    
    uploadProgressContainer.style.display = "flex";
    uploadingFilename.innerText = file.name;
    uploadingPercentage.innerText = "0%";
    uploadingProgressBar.style.width = "0%";
    
    try {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/api/upload", true);
        xhr.setRequestHeader("x-openai-api-key", openAiKey);
        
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
                appendSystemMessage(`Successfully uploaded and indexed **${res.filename}** into ChromaDB vector index.`);
                checkSystemStatus();
            } else {
                const errorData = JSON.parse(xhr.responseText);
                alert(`Upload failed: ${errorData.detail || xhr.statusText}`);
            }
        };
        
        xhr.onerror = () => {
            uploadProgressContainer.style.display = "none";
            alert("Upload failed due to connection error.");
        };
        
        xhr.send(formData);
    } catch (e) {
        uploadProgressContainer.style.display = "none";
        console.error("Upload error:", e);
    }
}

// Chat Flow
function handleInputKeydown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitQuery();
    }
}

async function submitQuery() {
    const query = chatQueryInput.value.trim();
    if (!query || isThinking) return;
    
    if (!openAiKey && !backendApiConfigured) {
        alert("An OpenAI API Key is required to run the agent. Please configure it in the settings panel.");
        return;
    }
    
    appendUserMessage(query);
    chatQueryInput.value = "";
    
    isThinking = true;
    toggleInputState(true);
    
    // Reset Traces Timeline
    activeTraceOverlay.style.display = "block";
    currentRoutingBadge.innerText = "Routing Query...";
    currentRoutingBadge.className = "routing-badge";
    traceStepsTimeline.innerHTML = "";
    
    // Add initial fake routing loader step for smooth UI response
    appendTraceStep("Router", "Analyzing user intent...", "Classifying route between Local Documents, Web Search, and Chat...");
    
    try {
        const headers = {
            "Content-Type": "application/json"
        };
        if (openAiKey) headers["x-openai-api-key"] = openAiKey;
        if (tavilyKey) headers["x-tavily-api-key"] = tavilyKey;
        
        const response = await fetch("/api/chat", {
            method: "POST",
            headers,
            body: JSON.stringify({ query })
        });
        
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Agent workflow execution failed.");
        }
        
        const result = await response.json();
        
        // Dynamic simulated trace playback
        await playTraces(result.traces, result.route);
        
        // Append response and details
        appendAssistantMessage(result.answer);
        updateAnalyticsDashboard(result);
        
    } catch (e) {
        console.error("Chat error:", e);
        appendSystemMessage(`Error: ${e.message}`);
        activeTraceOverlay.style.display = "none";
    } finally {
        isThinking = false;
        toggleInputState(false);
    }
}

// Simulated execution steps playback
async function playTraces(traces, route) {
    currentRoutingBadge.innerText = route;
    if (route === "VEC_DB") currentRoutingBadge.className = "routing-badge";
    else if (route === "WEB_SEARCH") currentRoutingBadge.className = "routing-badge";
    else currentRoutingBadge.className = "routing-badge";
    
    traceStepsTimeline.innerHTML = "";
    
    for (let i = 0; i < traces.length; i++) {
        const t = traces[i];
        appendTraceStep(t.step, t.status, t.detail);
        // Wait 700ms between each trace to simulate server side processing steps visually
        await new Promise(resolve => setTimeout(resolve, 700));
    }
    
    // Give user 1s to view completion state before fading overlay
    await new Promise(resolve => setTimeout(resolve, 1000));
    activeTraceOverlay.style.display = "none";
}

function appendTraceStep(step, status, detail) {
    const item = document.createElement("div");
    item.className = "trace-step-item";
    item.innerHTML = `
        <div class="trace-step-indicator">
            <div class="trace-step-dot"></div>
        </div>
        <div class="trace-step-content">
            <span class="trace-step-title">[${step}] ${status}</span>
            <span class="trace-step-desc">${detail}</span>
        </div>
    `;
    traceStepsTimeline.appendChild(item);
    traceStepsTimeline.scrollTop = traceStepsTimeline.scrollHeight;
}

function toggleInputState(disabled) {
    chatQueryInput.disabled = disabled;
    sendQueryBtn.disabled = disabled;
}

// DOM Rendering Helpers
function appendUserMessage(text) {
    const msg = document.createElement("div");
    msg.className = "chat-msg user-msg";
    msg.innerHTML = `
        <div class="msg-avatar"><i class="fa-solid fa-user"></i></div>
        <div class="msg-content">
            <p>${escapeHTML(text)}</p>
        </div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendAssistantMessage(markdown) {
    const msg = document.createElement("div");
    msg.className = "chat-msg assistant-msg";
    msg.innerHTML = `
        <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
        <div class="msg-content">
            ${formatMarkdown(markdown)}
        </div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendSystemMessage(text) {
    const msg = document.createElement("div");
    msg.className = "chat-msg assistant-msg";
    msg.innerHTML = `
        <div class="msg-avatar" style="background: rgba(239, 68, 68, 0.1); border-color: rgba(239, 68, 68, 0.2); color: var(--accent-red);"><i class="fa-solid fa-triangle-exclamation"></i></div>
        <div class="msg-content" style="border-color: rgba(239, 68, 68, 0.15); background: rgba(239, 68, 68, 0.03);">
            <p>${formatMarkdown(text)}</p>
        </div>
    `;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function clearChat() {
    chatMessages.innerHTML = `
        <div class="chat-msg assistant-msg">
            <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
            <div class="msg-content">
                <p>Chat cleared. Ready for your queries.</p>
            </div>
        </div>
    `;
    resetAnalytics();
}

function resetAnalytics() {
    faithfulnessVal.innerText = "--";
    relevanceVal.innerText = "--";
    analyticsRoute.innerText = "--";
    analyticsSourceType.innerText = "--";
    citationsContainer.innerHTML = '<p class="empty-list-msg">Ask a query to view retrieved sources and metadata.</p>';
    evaluatorReasoningText.innerText = "No reasoning logs available yet. Submit a document query to trigger self-grading evaluation metrics.";
}

function updateAnalyticsDashboard(result) {
    // Scores formatting
    const fScore = result.metrics.faithfulness;
    const rScore = result.metrics.relevance;
    
    faithfulnessVal.innerText = fScore.toFixed(2);
    relevanceVal.innerText = rScore.toFixed(2);
    
    // Set color based on quality threshold
    faithfulnessVal.style.color = fScore >= 0.8 ? "var(--accent-emerald)" : fScore >= 0.5 ? "var(--accent-purple)" : "var(--accent-red)";
    relevanceVal.style.color = rScore >= 0.8 ? "var(--accent-emerald)" : rScore >= 0.5 ? "var(--accent-purple)" : "var(--accent-red)";

    analyticsRoute.innerText = result.route;
    analyticsSourceType.innerText = result.source_type;
    
    // Evaluator explanation
    evaluatorReasoningText.innerText = result.metrics.reasoning || "Self-evaluation completed successfully.";
    
    // Citations
    if (result.sources.length === 0) {
        citationsContainer.innerHTML = '<p class="empty-list-msg">No external citations references for this query.</p>';
    } else {
        citationsContainer.innerHTML = result.sources.map((source, index) => {
            const isUrl = source.startsWith("http");
            return `
                <div class="citation-card">
                    <span class="citation-source">
                        <span class="citation-index">[#${index + 1}]</span>
                        ${isUrl ? `<a href="${source}" target="_blank" style="color: var(--accent-cyan); text-decoration: underline;">Link Reference</a>` : escapeHTML(source)}
                    </span>
                    <span class="citation-text">Retrieved context chunk details referenced by the generator LLM.</span>
                </div>
            `;
        }).join("");
    }
}

// Simple Helper Formatters
function escapeHTML(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");
}

function formatMarkdown(text) {
    let clean = escapeHTML(text);
    // Simple bold formatter **text**
    clean = clean.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    // Simple single tick code formatter `code`
    clean = clean.replace(/`(.*?)`/g, "<code style='background: rgba(0,0,0,0.3); padding: 2px 6px; border-radius: 4px; font-family: monospace;'>$1</code>");
    // Simple linebreaks to paragraph elements
    return clean.split("\n").map(p => p.trim() ? `<p>${p}</p>` : "").join("");
}
