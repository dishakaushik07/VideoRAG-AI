const uploadForm = document.querySelector("#uploadForm");
const uploadInput = document.querySelector("#videoUpload");
const uploadStatus = document.querySelector("#uploadStatus");
const uploadSteps = document.querySelector("#uploadSteps");

function setStatus(message, isError = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error-text", isError);
}

function addStep(message) {
  const item = document.createElement("li");
  item.textContent = message;
  uploadSteps.appendChild(item);
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  uploadSteps.innerHTML = "";

  const file = uploadInput.files[0];
  if (!file) {
    setStatus("Please choose a video file.", true);
    return;
  }

  const formData = new FormData();
  formData.append("video", file);

  const button = uploadForm.querySelector("button");
  button.disabled = true;
  setStatus("Uploading and indexing. This can take a while.");
  addStep(`Selected ${file.name}`);

  try {
    const response = await fetch("/admin/upload", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    uploadSteps.innerHTML = "";
    (data.steps || []).forEach(addStep);
    setStatus(data.message || "Upload complete.", !response.ok || !data.ok);

    if (response.ok && data.ok) {
      uploadForm.reset();
    }
  } catch (error) {
    setStatus("Upload failed before reaching the Flask backend.", true);
  } finally {
    button.disabled = false;
  }
});
