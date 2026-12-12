try {
  const saved = localStorage.getItem("opencode-kb-color-scheme");
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta && (saved === "light" || saved === "dark")) {
    meta.content = saved;
  }
} catch (_) {
  // Storage may be disabled in strict privacy mode.
}
