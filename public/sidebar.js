// Left sidebar with two menus:
//   Chat              -> the Chainlit chat (the React app in #root)
//   Manage documents  -> a regular page drawn here, over the chat area. It talks to
//                        the REST API in src/rag/manage_api.py (/rag-api/...).
(() => {
  const API = "/rag-api";
  const VIEW_KEY = "rag-view";
  const ICONS = {
    chat: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    manage:
      '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>' +
      '<polyline points="14 2 14 8 20 8"/><line x1="12" y1="18" x2="12" y2="12"/>' +
      '<polyline points="9 15 12 12 15 15"/>',
    upload:
      '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/>' +
      '<line x1="12" y1="3" x2="12" y2="15"/>',
  };
  const ITEMS = [
    { view: "chat", label: "Chat", hint: "Ask the documents", icon: ICONS.chat },
    { view: "manage", label: "Manage documents", hint: "Upload, re-index, delete", icon: ICONS.manage },
  ];

  const svg = (paths) =>
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths + "</svg>";
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const fmtDate = (iso) => (iso ? iso.replace("T", " ").slice(0, 16) : "");

  async function api(path, options = {}) {
    const res = await fetch(API + path, { credentials: "same-origin", ...options });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) { /* not JSON */ }
      throw new Error(detail);
    }
    return res.json();
  }

  // ------------------------------------------------------------------ sidebar
  function buildNav() {
    const nav = document.createElement("nav");
    nav.id = "rag-nav";
    nav.setAttribute("aria-label", "Main");
    nav.innerHTML =
      '<div class="rag-brand"><div class="rag-brand-title">Multimodal Document RAG</div>' +
      '<div class="rag-brand-sub">Docling · Chroma · DuckDB</div></div>' +
      '<div class="rag-section">Menu</div>' +
      ITEMS.map(
        (it) =>
          `<button type="button" class="rag-item" data-view="${it.view}" title="${it.label}">` +
          svg(it.icon) +
          `<span class="rag-item-text"><span>${it.label}</span>` +
          `<span class="rag-item-hint">${it.hint}</span></span></button>`
      ).join("") +
      '<div class="rag-footer">LLM: Ollama, Gemini or DeepSeek.<br>Pick one in the chat settings.</div>';
    nav.addEventListener("click", (e) => {
      const btn = e.target.closest("button.rag-item");
      if (btn) show(btn.dataset.view);
    });
    document.body.appendChild(nav);
    document.body.classList.add("rag-has-nav");
  }

  function show(view) {
    sessionStorage.setItem(VIEW_KEY, view);
    document.body.classList.toggle("rag-manage-open", view === "manage");
    document.querySelectorAll("#rag-nav button.rag-item").forEach((b) => {
      if (b.dataset.view === view) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    if (view === "manage") manage.open();
    else manage.close();
  }

  // ------------------------------------------------------------- manage page
  const manage = (() => {
    let root, els, timer = null, opened = false, loadedOptions = false;
    let lastStatus = {}; // job id -> status, to notice finished jobs
    let confirmId = null; // doc id waiting for delete confirmation

    function build() {
      root = document.createElement("section");
      root.id = "rag-manage";
      root.setAttribute("aria-label", "Manage documents");
      root.innerHTML = `
        <div class="rm-wrap">
          <header class="rm-head">
            <h1>Manage documents</h1>
            <p>Files are parsed with Docling (layout, OCR, tables, figures) and indexed into
               Chroma and DuckDB. Once a file is done you can ask about it in Chat.</p>
          </header>

          <div class="rm-drop" tabindex="0" role="button" aria-label="Upload documents">
            ${svg(ICONS.upload)}
            <div class="rm-drop-title">Drop files here or <u>browse</u></div>
            <div class="rm-drop-sub" data-ref="types">PDF, DOCX, PPTX, HTML, Markdown, images</div>
            <input type="file" multiple hidden data-ref="input">
          </div>

          <details class="rm-options">
            <summary>Ingestion options</summary>
            <label><input type="checkbox" data-opt="force"> Re-index files that are already indexed</label>
            <label><input type="checkbox" data-opt="reparse"> Run Docling again (ignore the saved parse)</label>
            <label><input type="checkbox" data-opt="describe_figures"> <span data-ref="figlabel">Describe figures with the vision model</span></label>
            <label><input type="checkbox" data-opt="full_page_ocr"> Full-page OCR (scans with a broken text layer)</label>
          </details>

          <div class="rm-notice" data-ref="notice" hidden></div>

          <section class="rm-block" data-ref="jobsblock" hidden>
            <h2>Jobs</h2>
            <ul class="rm-jobs" data-ref="jobs"></ul>
          </section>

          <section class="rm-block">
            <div class="rm-block-head">
              <h2>Indexed documents <span class="rm-count" data-ref="count"></span></h2>
              <button type="button" class="rm-btn rm-ghost" data-act="refresh">Refresh</button>
            </div>
            <div class="rm-table-wrap">
              <table class="rm-table">
                <thead><tr><th>Document</th><th class="num">Pages</th><th class="num">Chunks</th>
                  <th class="num">Tables</th><th class="num">Figures</th><th>Ingested</th><th></th></tr></thead>
                <tbody data-ref="docs"><tr><td colspan="7" class="rm-empty">Loading…</td></tr></tbody>
              </table>
            </div>
          </section>
        </div>`;
      document.body.appendChild(root);
      els = {};
      root.querySelectorAll("[data-ref]").forEach((n) => (els[n.dataset.ref] = n));
      els.drop = root.querySelector(".rm-drop");

      els.drop.addEventListener("click", () => els.input.click());
      els.drop.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.input.click(); }
      });
      els.input.addEventListener("change", () => {
        upload([...els.input.files]);
        els.input.value = "";
      });
      ["dragenter", "dragover"].forEach((t) =>
        els.drop.addEventListener(t, (e) => { e.preventDefault(); els.drop.classList.add("over"); }));
      ["dragleave", "drop"].forEach((t) =>
        els.drop.addEventListener(t, (e) => { e.preventDefault(); els.drop.classList.remove("over"); }));
      els.drop.addEventListener("drop", (e) => upload([...e.dataTransfer.files]));

      root.addEventListener("click", (e) => {
        const b = e.target.closest("button[data-act]");
        if (!b) return;
        const { act, id } = b.dataset;
        if (act === "refresh") loadDocs();
        else if (act === "reindex") reindex(id, b);
        else if (act === "delete") { confirmId = id; loadDocs(); }
        else if (act === "cancel") { confirmId = null; loadDocs(); }
        else if (act === "confirm") remove(id, b);
      });
    }

    const opt = (name) => root.querySelector(`[data-opt="${name}"]`).checked;

    function notice(text, kind = "info") {
      els.notice.textContent = text;
      els.notice.className = "rm-notice " + kind;
      els.notice.hidden = !text;
    }

    async function loadOptions() {
      const o = await api("/options");
      els.input.accept = o.supported.join(",");
      els.types.textContent = `${o.supported.join(", ")} · up to ${o.max_upload_mb} MB each`;
      els.figlabel.textContent = `Describe figures with the vision model (${o.picture_model})`;
      root.querySelector('[data-opt="describe_figures"]').checked = o.describe_figures;
      root.querySelector('[data-opt="full_page_ocr"]').checked = o.full_page_ocr;
      loadedOptions = true;
    }

    async function loadDocs() {
      let docs;
      try { docs = await api("/documents"); } catch (err) { notice(`Could not load documents: ${err.message}`, "error"); return; }
      els.count.textContent = docs.length ? `(${docs.length})` : "";
      if (!docs.length) {
        els.docs.innerHTML = '<tr><td colspan="7" class="rm-empty">No documents yet. Upload one above.</td></tr>';
        return;
      }
      els.docs.innerHTML = docs.map((d) => {
        const actions = confirmId === d.doc_id
          ? `<span class="rm-confirm">Delete for good?</span>
             <button type="button" class="rm-btn rm-danger" data-act="confirm" data-id="${esc(d.doc_id)}">Delete</button>
             <button type="button" class="rm-btn rm-ghost" data-act="cancel">Cancel</button>`
          : `<button type="button" class="rm-btn rm-ghost" data-act="reindex" data-id="${esc(d.doc_id)}">Re-index</button>
             <button type="button" class="rm-btn rm-ghost rm-danger-text" data-act="delete" data-id="${esc(d.doc_id)}">Delete</button>`;
        return `<tr>
          <td><div class="rm-name">${esc(d.filename)}</div><div class="rm-id">${esc(d.doc_id.slice(0, 8))}</div></td>
          <td class="num">${d.num_pages}</td><td class="num">${d.num_chunks}</td>
          <td class="num">${d.num_tables}</td><td class="num">${d.num_pictures}</td>
          <td class="rm-date">${esc(fmtDate(d.ingested_at))}</td>
          <td class="rm-actions"><div>${actions}</div></td></tr>`;
      }).join("");
    }

    const STATUS = { queued: "Queued", running: "Working", done: "Done", skipped: "Skipped", failed: "Failed" };

    async function loadJobs() {
      let jobs;
      try { jobs = await api("/jobs"); } catch (_) { return false; }
      els.jobsblock.hidden = !jobs.length;
      let finished = false;
      const openLogs = new Set([...els.jobs.querySelectorAll("details[open]")].map((d) => d.dataset.id));
      els.jobs.innerHTML = jobs.map((j) => {
        const prev = lastStatus[j.id];
        if (prev && prev !== j.status && !["queued", "running"].includes(j.status)) finished = true;
        lastStatus[j.id] = j.status;
        const last = j.summary || (j.log.length ? j.log[j.log.length - 1].replace(/^\S+ /, "") : "Waiting for the worker…");
        return `<li class="rm-job ${j.status}">
          <span class="rm-badge">${STATUS[j.status] || j.status}</span>
          <div class="rm-job-body">
            <div class="rm-job-title">${j.kind === "reindex" ? "Re-index" : "Ingest"} <b>${esc(j.filename)}</b></div>
            <div class="rm-job-last">${esc(last)}</div>
            ${j.log.length ? `<details data-id="${esc(j.id)}"${openLogs.has(j.id) ? " open" : ""}><summary>Log</summary><pre>${esc(j.log.join("\n"))}</pre></details>` : ""}
          </div></li>`;
      }).join("");
      if (finished) loadDocs();
      return jobs.some((j) => ["queued", "running"].includes(j.status));
    }

    function schedule(active) {
      clearTimeout(timer);
      if (!opened) return;
      timer = setTimeout(async () => schedule(await loadJobs()), active ? 1500 : 6000);
    }

    async function upload(files) {
      if (!files.length) return;
      const form = new FormData();
      files.forEach((f) => form.append("files", f, f.name));
      ["force", "reparse", "describe_figures", "full_page_ocr"].forEach((k) => form.append(k, opt(k)));
      notice(`Uploading ${files.length} file(s)…`);
      try {
        const res = await api("/documents", { method: "POST", body: form });
        const skipped = res.rejected.map((r) => `${r.filename} (${r.reason})`);
        notice(
          (res.jobs.length ? `${res.jobs.length} file(s) queued.` : "Nothing was queued.") +
            (skipped.length ? ` Skipped: ${skipped.join(", ")}.` : ""),
          skipped.length ? "warn" : "info"
        );
      } catch (err) {
        notice(`Upload failed: ${err.message}`, "error");
      }
      schedule(await loadJobs());
    }

    async function reindex(id, btn) {
      btn.disabled = true;
      try {
        await api(`/documents/${encodeURIComponent(id)}/reindex`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            reparse: opt("reparse"), describe_figures: opt("describe_figures"), full_page_ocr: opt("full_page_ocr"),
          }),
        });
        notice("Re-index queued.");
      } catch (err) {
        notice(`Re-index failed: ${err.message}`, "error");
      }
      btn.disabled = false;
      schedule(await loadJobs());
    }

    async function remove(id, btn) {
      btn.disabled = true;
      try {
        const res = await api(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
        notice(`Deleted ${res.filename}.`);
      } catch (err) {
        notice(`Delete failed: ${err.message}`, "error");
      }
      confirmId = null;
      loadDocs();
    }

    return {
      async open() {
        if (!root) build();
        opened = true;
        root.hidden = false;
        try { if (!loadedOptions) await loadOptions(); } catch (err) { notice(`Could not reach the server: ${err.message}`, "error"); }
        loadDocs();
        schedule(await loadJobs());
      },
      close() {
        opened = false;
        clearTimeout(timer);
        if (root) root.hidden = true;
      },
    };
  })();

  function start() {
    if (!document.getElementById("rag-nav")) buildNav();
    show(sessionStorage.getItem(VIEW_KEY) === "manage" ? "manage" : "chat");
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
