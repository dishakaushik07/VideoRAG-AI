const player = document.querySelector("#videoPlayer");

player?.addEventListener("loadedmetadata", () => {
  const start = Number(player.dataset.start || 0);
  if (start > 0 && Number.isFinite(start)) {
    player.currentTime = start;
  }
});
