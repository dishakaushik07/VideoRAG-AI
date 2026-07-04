const chatArea = document.querySelector("#chatArea");
const chatForm = document.querySelector("#chatForm");
const questionInput = document.querySelector("#questionInput");
const loadingIndicator = document.querySelector("#loadingIndicator");

const labels = {
  user: "You",
  assistant: "VideoRAG AI",
};

function appendText(parent, tagName, text, className = "") {
  const element = document.createElement(tagName);
  if (className) {
    element.className = className;
  }
  element.textContent = text;
  parent.appendChild(element);
  return element;
}

function appendMessage(role, content, source = null) {
  const article = document.createElement("article");
  article.className = `message ${role}`;

  appendText(article, "span", labels[role] || role, "message-label");

  if (role === "assistant") {
    const details = document.createElement("dl");
    details.className = "answer-grid";

    appendDetail(details, "✅ AI Answer", content);
    appendDetail(details, "✅ Video Name", source?.video_name || "Not available");
    appendDetail(
      details,
      "✅ Timestamp",
      source?.timestamp || "Not available",
      source?.watch_url || "",
    );
    appendDetail(
      details,
      "✅ Transcript snippet",
      source?.transcript_snippet || "Not available",
    );

    article.appendChild(details);
  } else {
    appendText(article, "p", content);
  }

  chatArea.appendChild(article);
  chatArea.scrollTop = chatArea.scrollHeight;
}

function appendDetail(parent, label, value, href = "") {
  appendText(parent, "dt", label);
  const detail = document.createElement("dd");
  if (href) {
    const link = document.createElement("a");
    link.href = href;
    link.textContent = value;
    detail.appendChild(link);
  } else {
    detail.textContent = value;
  }
  parent.appendChild(detail);
}

function appendError(message) {
  const article = document.createElement("article");
  article.className = "message error";
  appendText(article, "span", "Error", "message-label");
  appendText(article, "p", message);
  chatArea.appendChild(article);
  chatArea.scrollTop = chatArea.scrollHeight;
}

function setLoading(isLoading) {
  loadingIndicator.hidden = !isLoading;
  chatForm.querySelector("button").disabled = isLoading;
}

function autoResizeInput() {
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`;
}

async function loadHistory() {
  const response = await fetch("/history?format=json");
  if (!response.ok) {
    return;
  }

  const data = await response.json();
  data.history.forEach((item) => {
    appendMessage("user", item.question);
    appendMessage("assistant", item.answer, item.source);
  });
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = questionInput.value.trim();
  if (!question) {
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  autoResizeInput();
  setLoading(true);

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();

    if (!response.ok) {
      appendError(data.error || "The RAG pipeline could not answer.");
      return;
    }

    appendMessage("assistant", data.answer, data.source);
  } catch (error) {
    appendError("Could not reach the Flask backend.");
  } finally {
    setLoading(false);
    questionInput.focus();
  }
});

questionInput.addEventListener("input", autoResizeInput);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

loadHistory();
