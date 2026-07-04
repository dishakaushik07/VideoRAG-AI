const clearHistoryButton = document.querySelector("#clearHistory");
const historyList = document.querySelector("#historyList");

clearHistoryButton?.addEventListener("click", async () => {
  const response = await fetch("/history", { method: "DELETE" });
  if (!response.ok) {
    return;
  }

  historyList.innerHTML = "";
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = "No chat history yet.";
  historyList.appendChild(empty);
});
