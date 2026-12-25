const THREAD_STORAGE_KEY = "travel_thread_id";

let currentThreadId = null;
try {
    currentThreadId = (localStorage.getItem(THREAD_STORAGE_KEY) || "").trim() || null;
} catch (_) {
    currentThreadId = null;
}

let latestAnswerMarkdown = "";
let isSending = false;
let isResetting = false;
let activeRestoreController = null;
let activeSendController = null;
let stateVersion = 0;
let listenersInitialized = false;

const BLOCKED_TAGS = new Set([
    "SCRIPT", "IFRAME", "OBJECT", "EMBED", "STYLE", "LINK", "META",
    "FORM", "INPUT", "BUTTON", "TEXTAREA", "SELECT", "OPTION", "SVG", "MATH"
]);

function isSafeUrl(url) {
    const cleaned = String(url || "").trim();
    if (!cleaned) {
        return false;
    }
    if (cleaned.startsWith("/") || cleaned.startsWith("#")) {
        return true;
    }
    try {
        const parsed = new URL(cleaned, window.location.origin);
        return parsed.protocol === "http:" || parsed.protocol === "https:" || parsed.protocol === "mailto:";
    } catch (_) {
        return false;
    }
}

function sanitizeHtml(rawHtml) {
    if (typeof DOMParser === "undefined") {
        // Fallback when DOMParser is unavailable: escape HTML completely.
        return String(rawHtml || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    const parser = new DOMParser();
    const doc = parser.parseFromString(String(rawHtml || ""), "text/html");
    const walker = doc.createTreeWalker(doc.body, NodeFilter.SHOW_ELEMENT);
    const toRemove = [];

    let node = walker.nextNode();
    while (node) {
        if (BLOCKED_TAGS.has(node.tagName)) {
            toRemove.push(node);
        } else {
            const attrs = Array.from(node.attributes || []);
            for (const attr of attrs) {
                const name = attr.name.toLowerCase();
                if (name.startsWith("on") || name === "style" || name === "srcdoc") {
                    node.removeAttribute(attr.name);
                } else if (name === "href" || name === "src") {
                    if (!isSafeUrl(attr.value)) {
                        node.removeAttribute(attr.name);
                    }
                }
            }
            if (node.tagName === "A" && node.hasAttribute("href")) {
                node.setAttribute("rel", "noopener noreferrer");
                node.setAttribute("target", "_blank");
            }
        }
        node = walker.nextNode();
    }

    for (const el of toRemove) {
        el.remove();
    }

    return doc.body.innerHTML;
}

function setPrompt(text) {
    if (isResetting) {
        return;
    }
    const input = document.getElementById("userInput");
    if (input) {
        input.value = text;
        input.focus();
    }
}

function setLoading(isLoading) {
    isSending = isLoading;
    const sendBtn = document.getElementById("sendBtn");
    const newTripBtn = document.getElementById("newTripBtn");
    const btnText = document.getElementById("btnText");
    const btnLoader = document.getElementById("btnLoader");

    if (sendBtn) {
        sendBtn.disabled = isLoading || isResetting;
    }
    // Keep + New Trip usable while a request is in flight so users can cancel safely.
    if (newTripBtn) {
        newTripBtn.disabled = isResetting;
    }
    if (btnText && btnLoader) {
        if (isLoading) {
            btnText.classList.add("hidden");
            btnLoader.classList.remove("hidden");
        } else {
            btnText.classList.remove("hidden");
            btnLoader.classList.add("hidden");
        }
    }
}

function setRestoring(isRestoring) {
    const restoreStatus = document.getElementById("restoreStatus");
    if (!restoreStatus) {
        return;
    }
    if (isRestoring) {
        restoreStatus.classList.remove("hidden");
    } else {
        restoreStatus.classList.add("hidden");
    }
}

function showError(message) {
    const errorBox = document.getElementById("errorBox");
    if (!errorBox) {
        return;
    }
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
}

function hideError() {
    const errorBox = document.getElementById("errorBox");
    if (!errorBox) {
        return;
    }
    errorBox.classList.add("hidden");
    errorBox.textContent = "";
}

function cancelActiveRestore() {
    if (activeRestoreController) {
        activeRestoreController.abort();
        activeRestoreController = null;
    }
    setRestoring(false);
}

function cancelActiveSend() {
    if (activeSendController) {
        activeSendController.abort();
        activeSendController = null;
    }
}

function clearSavedThreadId() {
    currentThreadId = null;
    try {
        localStorage.removeItem(THREAD_STORAGE_KEY);
    } catch (_) {
        // Ignore storage access errors in restricted browser contexts.
    }
}

function saveThreadId(threadId) {
    currentThreadId = threadId;
    try {
        localStorage.setItem(THREAD_STORAGE_KEY, threadId);
    } catch (_) {
        // Ignore storage access errors in restricted browser contexts.
    }
}

function showResult(answer, threadId, options = {}) {
    const { scroll = true } = options;
    latestAnswerMarkdown = typeof answer === "string" ? answer : "";

    const resultSection = document.getElementById("resultSection");
    const resultBox = document.getElementById("resultBox");
    const threadInfo = document.getElementById("threadInfo");

    if (!resultSection || !resultBox || !threadInfo) {
        return;
    }

    if (typeof marked !== "undefined" && typeof marked.parse === "function") {
        resultBox.innerHTML = sanitizeHtml(marked.parse(latestAnswerMarkdown));
    } else {
        resultBox.textContent = latestAnswerMarkdown;
    }

    threadInfo.textContent = `Thread ID: ${threadId}`;
    resultSection.classList.remove("hidden");

    if (scroll) {
        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });
    }
}

function hideResult() {
    latestAnswerMarkdown = "";
    const resultSection = document.getElementById("resultSection");
    const resultBox = document.getElementById("resultBox");
    const threadInfo = document.getElementById("threadInfo");

    if (resultBox) {
        resultBox.innerHTML = "";
    }
    if (threadInfo) {
        threadInfo.textContent = "Thread ID: -";
    }
    if (resultSection) {
        resultSection.classList.add("hidden");
    }
}

function startNewTrip() {
    if (isResetting) {
        return;
    }

    isResetting = true;
    stateVersion += 1;

    const sendBtn = document.getElementById("sendBtn");
    const newTripBtn = document.getElementById("newTripBtn");
    if (sendBtn) {
        sendBtn.disabled = true;
    }
    if (newTripBtn) {
        newTripBtn.disabled = true;
    }

    try {
        cancelActiveRestore();
        cancelActiveSend();
        setLoading(false);
        clearSavedThreadId();
        hideError();
        hideResult();

        const input = document.getElementById("userInput");
        if (input) {
            input.value = "";
            input.focus();
        }
    } finally {
        isResetting = false;
        setLoading(false);
    }
}

async function restoreConversation() {
    let savedThreadId = null;
    try {
        savedThreadId = (localStorage.getItem(THREAD_STORAGE_KEY) || "").trim() || null;
    } catch (_) {
        return;
    }

    if (!savedThreadId) {
        currentThreadId = null;
        return;
    }

    currentThreadId = savedThreadId;
    cancelActiveRestore();

    const versionAtStart = ++stateVersion;
    const controller = new AbortController();
    activeRestoreController = controller;
    setRestoring(true);

    try {
        const response = await fetch(`/api/history/${encodeURIComponent(savedThreadId)}`, {
            method: "GET",
            signal: controller.signal
        });

        if (versionAtStart !== stateVersion) {
            return;
        }

        if (response.status === 404 || response.status === 400) {
            clearSavedThreadId();
            hideResult();
            hideError();
            return;
        }

        let data = null;
        try {
            data = await response.json();
        } catch (_) {
            data = null;
        }

        if (!response.ok || !data || !data.success || typeof data.thread_id !== "string") {
            // Preserve travel_thread_id on temporary server/database errors.
            showError(
                "Could not restore your previous travel plan right now. " +
                "Your saved trip is still safe — please refresh to try again."
            );
            return;
        }

        saveThreadId(data.thread_id);
        hideError();

        if (typeof data.answer === "string" && data.answer.trim()) {
            showResult(data.answer, data.thread_id, { scroll: false });
        } else {
            hideResult();
        }
    } catch (error) {
        if (error && error.name === "AbortError") {
            return;
        }
        if (versionAtStart !== stateVersion) {
            return;
        }
        // Preserve travel_thread_id on transient network errors.
        showError(
            "Could not restore your previous travel plan right now. " +
            "Your saved trip is still safe — please refresh to try again."
        );
    } finally {
        if (activeRestoreController === controller) {
            activeRestoreController = null;
            setRestoring(false);
        }
    }
}

async function sendMessage() {
    if (isSending || isResetting) {
        return;
    }

    hideError();

    const input = document.getElementById("userInput");
    const message = input ? input.value.trim() : "";

    if (!message) {
        showError("Please enter your travel request first.");
        return;
    }

    cancelActiveRestore();
    cancelActiveSend();

    const versionAtStart = ++stateVersion;
    const controller = new AbortController();
    activeSendController = controller;
    const threadIdForRequest = currentThreadId;
    setLoading(true);

    try {
        const response = await fetch("/api/travel", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            signal: controller.signal,
            body: JSON.stringify({
                message: message,
                thread_id: threadIdForRequest
            })
        });

        let data = null;
        try {
            data = await response.json();
        } catch (_) {
            throw new Error("Received an invalid response from the server.");
        }

        if (versionAtStart !== stateVersion) {
            return;
        }

        if (!response.ok || !data || !data.success) {
            throw new Error((data && data.error) || "Something went wrong.");
        }

        if (typeof data.thread_id !== "string" || !data.thread_id.trim()) {
            throw new Error("Received an invalid thread ID from the server.");
        }

        saveThreadId(data.thread_id);
        showResult(data.answer, data.thread_id, { scroll: true });
    } catch (error) {
        if (error && error.name === "AbortError") {
            return;
        }
        if (versionAtStart !== stateVersion) {
            return;
        }
        showError(error.message || "Something went wrong.");
    } finally {
        if (activeSendController === controller) {
            activeSendController = null;
            if (versionAtStart === stateVersion) {
                setLoading(false);
            }
        }
    }
}

function copyThreadId() {
    if (!currentThreadId) {
        return;
    }
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
        showError("Clipboard copy is not supported in this browser.");
        return;
    }

    navigator.clipboard.writeText(currentThreadId)
        .then(() => {
            const btn = document.getElementById("copyThreadBtn");
            if (!btn) {
                return;
            }
            const oldText = btn.textContent;
            btn.textContent = "Copied!";
            setTimeout(() => {
                btn.textContent = oldText;
            }, 1400);
        })
        .catch(() => {
            showError("Could not copy Thread ID.");
        });
}

function copyResult() {
    const resultBox = document.getElementById("resultBox");
    const text = resultBox ? resultBox.innerText : "";

    if (!text) {
        return;
    }
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
        showError("Clipboard copy is not supported in this browser.");
        return;
    }

    navigator.clipboard.writeText(text)
        .then(() => {
            const copyBtn = document.querySelector(".copy-btn");
            if (!copyBtn) {
                return;
            }
            const oldText = copyBtn.textContent;

            copyBtn.textContent = "Copied!";

            setTimeout(() => {
                copyBtn.textContent = oldText;
            }, 1400);
        })
        .catch(() => {
            showError("Could not copy result.");
        });
}

function downloadPDF() {
    const pdfContent = document.getElementById("pdfContent");

    if (!latestAnswerMarkdown || !pdfContent) {
        showError("No travel plan available to download.");
        return;
    }

    const downloadBtn = document.querySelector(".download-btn");
    const oldText = downloadBtn ? downloadBtn.textContent : "Download PDF";

    if (downloadBtn) {
        downloadBtn.textContent = "Preparing PDF...";
        downloadBtn.disabled = true;
    }

    const options = {
        margin: 0.5,
        filename: "ai-travel-plan.pdf",
        image: {
            type: "jpeg",
            quality: 0.98
        },
        html2canvas: {
            scale: 2,
            useCORS: true,
            backgroundColor: "#ffffff"
        },
        jsPDF: {
            unit: "in",
            format: "a4",
            orientation: "portrait"
        },
        pagebreak: {
            mode: ["avoid-all", "css", "legacy"]
        }
    };

    html2pdf()
        .set(options)
        .from(pdfContent)
        .save()
        .then(() => {
            if (downloadBtn) {
                downloadBtn.textContent = oldText;
                downloadBtn.disabled = false;
            }
        })
        .catch(() => {
            if (downloadBtn) {
                downloadBtn.textContent = oldText;
                downloadBtn.disabled = false;
            }
            showError("Could not download PDF.");
        });
}

function initializeApp() {
    if (listenersInitialized) {
        return;
    }
    listenersInitialized = true;

    document.addEventListener("keydown", function(event) {
        if (event.ctrlKey && event.key === "Enter") {
            sendMessage();
        }
    });

    restoreConversation();
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initializeApp, { once: true });
} else {
    initializeApp();
}
