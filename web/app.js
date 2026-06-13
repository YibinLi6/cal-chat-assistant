const sessionId = crypto.randomUUID();
const thread = document.getElementById("thread");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const subtitle = document.getElementById("subtitle");
const suggestionsEl = document.getElementById("suggestions");
const resetBtn = document.getElementById("reset");

let busy = false;

const TOOL_LABELS = {
  find_available_slots: "Checking availability",
  list_bookings: "Looking at your calendar",
  create_booking: "Booking the event",
  cancel_booking: "Cancelling the event",
  reschedule_booking: "Moving the event",
};

const DEFAULT_SUGGESTIONS = [
  "What's on my calendar this week?",
  "Book a 30-min intro with a candidate Thursday afternoon",
  "Move my next meeting to later in the day",
];

init();

async function init() {
  showEmptyState();
  try {
    const res = await fetch("/api/context");
    const ctx = await res.json();
    const tags = [ctx.user_name, ctx.time_zone, `${ctx.provider}/${ctx.calendar}`].filter(Boolean);
    subtitle.textContent = tags.join(" · ");
    renderSuggestions(DEFAULT_SUGGESTIONS);
  } catch {
    subtitle.textContent = "Ready";
    renderSuggestions(DEFAULT_SUGGESTIONS);
  }
}

function showEmptyState() {
  thread.innerHTML = `
    <div class="empty">
      <h2>Let's sort your calendar.</h2>
      <p>Just say what you want — book, reschedule, cancel, or see what's coming up.</p>
    </div>`;
}

function clearEmptyState() {
  const e = thread.querySelector(".empty");
  if (e) e.remove();
}

function renderSuggestions(items) {
  suggestionsEl.innerHTML = "";
  items.forEach((text) => {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = () => {
      input.value = text;
      form.requestSubmit();
    };
    suggestionsEl.appendChild(b);
  });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text || busy) return;
  input.value = "";
  autoGrow();
  await sendMessage(text);
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});
input.addEventListener("input", autoGrow);

function autoGrow() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

resetBtn.addEventListener("click", async () => {
  if (busy) return;
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  showEmptyState();
  renderSuggestions(DEFAULT_SUGGESTIONS);
});

async function sendMessage(text) {
  busy = true;
  sendBtn.disabled = true;
  suggestionsEl.innerHTML = "";
  clearEmptyState();

  addUserBubble(text);
  const { stack, bubble } = addAssistantStack();
  const typing = showTyping(bubble);

  let assistantText = "";
  const chips = {};
  let firstTokenSeen = false;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });

    for await (const event of readNdjson(res)) {
      if (event.type === "status") {
        // model is thinking — keep the typing indicator until real content arrives
        continue;
      }
      if (event.type === "tool_call") {
        if (typing.parentElement) typing.remove();
        const chip = addToolChip(stack, bubble, event.name);
        chips[event.name] = chip;
      } else if (event.type === "tool_result") {
        const chip = chips[event.name];
        if (chip) markChipDone(chip, event.result);
      } else if (event.type === "text") {
        if (!firstTokenSeen) {
          if (typing.parentElement) typing.remove();
          firstTokenSeen = true;
        }
        assistantText += event.text;
        bubble.innerHTML = renderMarkdown(assistantText);
        scrollDown();
      } else if (event.type === "error") {
        if (typing.parentElement) typing.remove();
        bubble.classList.add("error-bubble");
        bubble.textContent = "⚠️ " + event.text;
      }
      scrollDown();
    }
  } catch (err) {
    if (typing.parentElement) typing.remove();
    bubble.classList.add("error-bubble");
    bubble.textContent = "⚠️ Connection error: " + err.message;
  } finally {
    if (typing.parentElement) typing.remove();
    if (!assistantText && !bubble.classList.contains("error-bubble")) {
      bubble.textContent = "(no response)";
    }
    busy = false;
    sendBtn.disabled = false;
    input.focus();
    scrollDown();
  }
}

/* ── DOM builders ───────────────────────────────────────────── */
function addUserBubble(text) {
  const msg = document.createElement("div");
  msg.className = "msg user";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  msg.appendChild(bubble);
  thread.appendChild(msg);
  scrollDown();
}

function addAssistantStack() {
  const msg = document.createElement("div");
  msg.className = "msg assistant";
  const stack = document.createElement("div");
  stack.className = "stack";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  stack.appendChild(bubble);
  msg.appendChild(stack);
  thread.appendChild(msg);
  return { stack, bubble };
}

function showTyping(bubble) {
  const typing = document.createElement("div");
  typing.className = "typing";
  typing.innerHTML = "<span></span><span></span><span></span>";
  bubble.appendChild(typing);
  return typing;
}

function addToolChip(stack, bubble, name) {
  const chip = document.createElement("div");
  chip.className = "tool-chip";
  chip.innerHTML = `<span class="spin"></span><span class="label">${TOOL_LABELS[name] || name}…</span>`;
  stack.insertBefore(chip, bubble);
  scrollDown();
  return chip;
}

function markChipDone(chip, result) {
  chip.classList.add("done");
  const label = chip.querySelector(".label");
  const ok = !(result && result.error);
  chip.innerHTML = `<span class="check">${ok ? "✓" : "✕"}</span>` + `<span class="label">${label.textContent.replace(/…$/, "")}</span>`;
  if (!ok) chip.style.color = "#9a2f2f";
}

/* ── helpers ────────────────────────────────────────────────── */
async function* readNdjson(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line) yield JSON.parse(line);
    }
  }
  if (buffer.trim()) yield JSON.parse(buffer.trim());
}

function renderMarkdown(text) {
  const esc = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return esc
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank" rel="noopener">$1</a>');
}

function scrollDown() {
  thread.scrollTop = thread.scrollHeight;
}
