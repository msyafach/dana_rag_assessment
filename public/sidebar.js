// Left navigation sidebar for the two app modes (Chainlit chat profiles).
// Clicking an item selects the matching profile in Chainlit's own profile
// dropdown (#chat-profiles), which stays in the DOM but is hidden by CSS.
// If the current chat has messages, Chainlit asks for confirmation as usual.
(() => {
  const ITEMS = [
    {
      profile: "Chat",
      label: "Chat",
      hint: "Ask the documents",
      icon: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    },
    {
      profile: "Manage documents",
      label: "Manage documents",
      hint: "Upload, re-index, delete",
      icon:
        '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>' +
        '<polyline points="14 2 14 8 20 8"/><line x1="12" y1="18" x2="12" y2="12"/>' +
        '<polyline points="9 15 12 12 15 15"/>',
    },
  ];

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const trigger = () => document.getElementById("chat-profiles");
  const currentProfile = () => (trigger()?.innerText || "").trim();

  function svg(paths) {
    return (
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
      'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths + "</svg>"
    );
  }

  function pointer(el, type) {
    el.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, pointerType: "mouse" }));
  }

  async function switchTo(profile) {
    const t = trigger();
    if (!t || currentProfile() === profile) return;
    document.body.classList.add("rag-switching");
    try {
      pointer(t, "pointerdown"); // Radix Select opens on pointerdown
      let item = null;
      for (let i = 0; i < 20 && !item; i++) {
        await sleep(25);
        item = document.querySelector(`[data-test="select-item:${profile}"]`);
      }
      if (!item) return;
      pointer(item, "pointerdown");
      pointer(item, "pointerup");
      item.click();
    } finally {
      await sleep(50);
      document.body.classList.remove("rag-switching");
    }
  }

  function build() {
    const nav = document.createElement("nav");
    nav.id = "rag-nav";
    nav.setAttribute("aria-label", "Main");
    nav.innerHTML =
      '<div class="rag-brand"><div class="rag-brand-title">Multimodal Document RAG</div>' +
      '<div class="rag-brand-sub">Docling · Chroma · DuckDB</div></div>' +
      '<div class="rag-section">Menu</div>' +
      ITEMS.map(
        (it) =>
          `<button type="button" class="rag-item" data-profile="${it.profile}" title="${it.label}">` +
          svg(it.icon) +
          `<span class="rag-item-text"><span>${it.label}</span>` +
          `<span class="rag-item-hint">${it.hint}</span></span></button>`
      ).join("") +
      '<div class="rag-footer">LLM: Ollama, Gemini or DeepSeek.<br>Pick one in the chat settings.</div>';
    nav.addEventListener("click", (e) => {
      const btn = e.target.closest("button.rag-item");
      if (btn) switchTo(btn.dataset.profile);
    });
    document.body.appendChild(nav);
    document.body.classList.add("rag-has-nav");
    return nav;
  }

  function sync(nav) {
    const active = currentProfile();
    nav.querySelectorAll("button.rag-item").forEach((b) => {
      if (b.dataset.profile === active) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
  }

  function start() {
    const nav = document.getElementById("rag-nav") || build();
    sync(nav);
    // The React app re-renders the header; keep the highlight in step with it.
    new MutationObserver(() => sync(nav)).observe(document.getElementById("root") || document.body, {
      subtree: true,
      childList: true,
      characterData: true,
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
