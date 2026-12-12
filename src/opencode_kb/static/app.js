(() => {
  "use strict";

  const THEME_STORAGE_KEY = "opencode-kb-color-scheme";

  const CHANNEL_LABELS = {
    doc_semantic: "语义摘要",
    fts_bm25: "全文词频",
    fts_and_boost: "多词精准",
    trigram: "子串匹配",
    vector: "向量语义",
  };

  const state = {
    view: "search",
    scope: "all",
    topic: "",
    tag: "",
    currentDoc: null,
    pendingDeleteDoc: null,
    pendingEditDoc: null,
    wikiMode: "INDEX",
    topics: [],
    docs: [],
    opsBusy: false,
    searchQuery: "",
    searchExtra: "",
    reqSeq: { search: 0, doc: 0, wiki: 0 },
    aborts: { search: null, doc: null, wiki: null },
  };

  const els = {
    navLinks: Array.from(document.querySelectorAll(".nav-link")),
    views: {
      search: document.getElementById("view-search"),
      wiki: document.getElementById("view-wiki"),
      note: document.getElementById("view-note"),
      ops: document.getElementById("view-ops"),
    },
    headerSummary: document.getElementById("header-summary"),
    statusBanner: document.getElementById("status-banner"),
    topicList: document.getElementById("topic-list"),
    tagList: document.getElementById("tag-list"),
    clearFiltersBtn: document.getElementById("clear-filters-btn"),
    scopeRadios: Array.from(document.querySelectorAll('input[name="scope-filter"]')),
    searchForm: document.getElementById("search-form"),
    searchQuery: document.getElementById("search-query"),
    searchExtra: document.getElementById("search-extra"),
    searchRerank: document.getElementById("search-rerank"),
    resultsHeading: document.getElementById("results-heading"),
    resultsMeta: document.getElementById("results-meta"),
    resultsList: document.getElementById("results-list"),
    readerTitle: document.getElementById("reader-title"),
    readerMeta: document.getElementById("reader-meta"),
    readerTabs: document.getElementById("reader-tabs"),
    openEditMetaBtn: document.getElementById("open-edit-meta-btn"),
    readerAppendNoteBtn: document.getElementById("reader-append-note-btn"),
    openDeleteBtn: document.getElementById("open-delete-btn"),
    tablist: document.querySelector("#reader-tabs .tablist"),
    tabButtons: Array.from(document.querySelectorAll("#reader-tabs .tablist > button")),
    tabPanels: Array.from(document.querySelectorAll('#reader-tabs > [role="tabpanel"]')),
    activeSectionBar: document.getElementById("active-section-bar"),
    activeSectionLabel: document.getElementById("active-section-label"),
    showFullDocBtn: document.getElementById("show-full-doc-btn"),
    docMarkdown: document.getElementById("doc-markdown"),
    sectionsList: document.getElementById("sections-list"),
    assetsGallery: document.getElementById("assets-gallery"),
    wikiModeRadios: Array.from(document.querySelectorAll('input[name="wiki-mode"]')),
    wikiTopicWrap: document.getElementById("wiki-topic-wrap"),
    wikiTopicSelect: document.getElementById("wiki-topic-select"),
    wikiMarkdown: document.getElementById("wiki-markdown"),
    noteForm: document.getElementById("note-form"),
    noteModeRadios: Array.from(document.querySelectorAll('input[name="note-mode"]')),
    noteTitle: document.getElementById("note-title"),
    noteTopic: document.getElementById("note-topic"),
    noteTags: document.getElementById("note-tags"),
    noteContent: document.getElementById("note-content"),
    noteUseLlm: document.getElementById("note-use-llm"),
    existingNotesList: document.getElementById("existing-notes-list"),
    existingTopicsList: document.getElementById("existing-topics-list"),
    uploadDropzone: document.getElementById("upload-dropzone"),
    uploadInput: document.getElementById("upload-input"),
    uploadUseLlm: document.getElementById("upload-use-llm"),
    btnIngestRaw: document.getElementById("btn-ingest-raw"),
    btnPrune: document.getElementById("btn-prune"),
    btnRebuild: document.getElementById("btn-rebuild"),
    btnDoctor: document.getElementById("btn-doctor"),
    btnLint: document.getElementById("btn-lint"),
    btnEnrich: document.getElementById("btn-enrich"),
    opsSummary: document.getElementById("ops-summary"),
    opsCards: document.getElementById("ops-cards"),
    opsRawDetails: document.getElementById("ops-raw-details"),
    opsOutput: document.getElementById("ops-output"),
    termsForm: document.getElementById("terms-form"),
    termsInput: document.getElementById("terms-input"),
    btnAddTerms: document.getElementById("btn-add-terms"),
    failuresBlock: document.getElementById("failures-block"),
    failuresList: document.getElementById("failures-list"),
    btnClearFailures: document.getElementById("btn-clear-failures"),
    themeRadios: Array.from(document.querySelectorAll('input[name="color-scheme-choice"]')),
    themeSystemLabel: document.getElementById("theme-system-label"),
    deleteDialog: document.getElementById("delete-dialog"),
    deleteDialogDesc: document.getElementById("delete-dialog-desc"),
    deleteFilesCheckbox: document.getElementById("delete-files-checkbox"),
    editMetaDialog: document.getElementById("edit-meta-dialog"),
    editMetaDesc: document.getElementById("edit-meta-desc"),
    editMetaTopic: document.getElementById("edit-meta-topic"),
    editMetaTags: document.getElementById("edit-meta-tags"),
    editMetaSummary: document.getElementById("edit-meta-summary"),
    rebuildDialog: document.getElementById("rebuild-dialog"),
    rebuildUseLlmCheckbox: document.getElementById("rebuild-use-llm-checkbox"),
    lightboxDialog: document.getElementById("lightbox-dialog"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxCaption: document.getElementById("lightbox-caption"),
  };

  function setStatus(message, kind = "info") {
    els.statusBanner.textContent = message;
    els.statusBanner.dataset.kind = kind;
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_) {
      data = { error: text || `HTTP ${resp.status}` };
    }
    if (!resp.ok) {
      throw new Error(data.error || `请求失败（HTTP ${resp.status}）`);
    }
    return data;
  }

  function safeDecodeUri(value) {
    try {
      return decodeURIComponent(value);
    } catch (_) {
      return value;
    }
  }

  function appendInlineNodes(parent, line) {
    const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\[([^\]]+)\]\(([^)]+)\))/g;
    let lastIdx = 0;
    let match;
    while ((match = tokenRe.exec(line)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(line.slice(lastIdx, match.index)));
      }
      const raw = match[0];
      if (raw.startsWith("`")) {
        const code = document.createElement("code");
        code.textContent = raw.slice(1, -1);
        parent.appendChild(code);
      } else if (raw.startsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = raw.slice(2, -2);
        parent.appendChild(strong);
      } else {
        const label = match[2];
        const href = match[3];
        const isAllowedHref =
          (href.startsWith("/") && !href.startsWith("//")) ||
          href.startsWith("#") ||
          href.startsWith("./") ||
          href.startsWith("../docs/") ||
          href.startsWith("../notes/");
        if (isAllowedHref) {
          const a = document.createElement("a");
          a.textContent = label;
          a.href = href;
          parent.appendChild(a);
        } else {
          parent.appendChild(document.createTextNode(`${label} (${href})`));
        }
      }
      lastIdx = tokenRe.lastIndex;
    }
    if (lastIdx < line.length) {
      parent.appendChild(document.createTextNode(line.slice(lastIdx)));
    }
  }

  function safeAssetUrl(rawSrc) {
    const cleaned = rawSrc.trim().replace(/\\/g, "/");
    if (cleaned.startsWith("/api/assets/")) {
      return cleaned;
    }
    const stripped = cleaned.replace(/^\.?\//, "").replace(/^docs\/assets\//, "").replace(/^assets\//, "");
    if (!stripped || stripped.includes("..")) {
      return "";
    }
    return "/api/assets/" + stripped.split("/").map(encodeURIComponent).join("/");
  }

  function openLightbox(url, captionText) {
    if (!url || !els.lightboxDialog) return;
    els.lightboxImg.src = url;
    els.lightboxImg.alt = captionText || "原图预览";
    els.lightboxCaption.textContent = captionText || "";
    els.lightboxDialog.showModal();
  }

  function makeImageZoomable(imgEl, url, captionText) {
    imgEl.tabIndex = 0;
    imgEl.setAttribute("role", "button");
    imgEl.title = "点击放大查看原图";
    imgEl.addEventListener("click", () => openLightbox(url, captionText));
    imgEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openLightbox(url, captionText);
      }
    });
  }

  function renderMarkdownToElement(container, markdown) {
    const frag = document.createDocumentFragment();
    const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      if (!line.trim() || /^\s*<!--.*-->\s*$/.test(line)) {
        i += 1;
        continue;
      }

      const fenceMatch = line.match(/^\s*(`{3,}|~{3,})(.*)$/);
      if (fenceMatch) {
        const fenceChar = fenceMatch[1][0];
        const fenceLen = fenceMatch[1].length;
        const lang = fenceMatch[2].trim();
        const codeLines = [];
        i += 1;
        while (i < lines.length) {
          const closeMatch = lines[i].match(/^\s*(`{3,}|~{3,})\s*$/);
          if (closeMatch && closeMatch[1][0] === fenceChar && closeMatch[1].length >= fenceLen) {
            i += 1;
            break;
          }
          codeLines.push(lines[i]);
          i += 1;
        }
        const codeText = codeLines.join("\n");
        const blockWrap = document.createElement("div");
        blockWrap.className = "code-block";

        const headerBar = document.createElement("div");
        headerBar.className = "code-header";
        const langEl = document.createElement("span");
        langEl.className = "code-lang";
        langEl.textContent = lang || "code";
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn-copy-code";
        copyBtn.textContent = "复制代码";
        copyBtn.addEventListener("click", async () => {
          try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
              await navigator.clipboard.writeText(codeText);
            }
            copyBtn.textContent = "已复制";
            setTimeout(() => {
              copyBtn.textContent = "复制代码";
            }, 1500);
          } catch (_) {
            setStatus("当前浏览器上下文限制剪贴板访问，请手动复制。", "info");
          }
        });
        headerBar.append(langEl, copyBtn);

        const pre = document.createElement("pre");
        const code = document.createElement("code");
        if (lang) code.dataset.lang = lang;
        code.textContent = codeText;
        pre.appendChild(code);
        blockWrap.append(headerBar, pre);
        frag.appendChild(blockWrap);
        continue;
      }

      const headingMatch = line.match(/^(#{1,6})\s+(.+?)\s*$/);
      if (headingMatch) {
        const level = Math.min(6, headingMatch[1].length);
        const h = document.createElement(`h${level}`);
        appendInlineNodes(h, headingMatch[2]);
        frag.appendChild(h);
        i += 1;
        continue;
      }

      if (/^\s*---+\s*$/.test(line)) {
        frag.appendChild(document.createElement("hr"));
        i += 1;
        continue;
      }

      const imgMatch = line.trim().match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
      if (imgMatch) {
        const url = safeAssetUrl(imgMatch[2]);
        if (url) {
          const figure = document.createElement("figure");
          figure.className = "doc-figure";
          const img = document.createElement("img");
          img.src = url;
          img.alt = imgMatch[1] || "文档附图";
          img.loading = "lazy";
          makeImageZoomable(img, url, imgMatch[1] || "文档附图");
          figure.appendChild(img);
          if (imgMatch[1]) {
            const cap = document.createElement("figcaption");
            cap.textContent = imgMatch[1];
            figure.appendChild(cap);
          }
          frag.appendChild(figure);
        }
        i += 1;
        continue;
      }

      if (
        line.includes("|") &&
        i + 1 < lines.length &&
        /^\s*\|?[\s:\-]+\|[\s:\-|]*$/.test(lines[i + 1])
      ) {
        const parseRow = (rowLine) => {
          let trimmed = rowLine.trim();
          if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
          if (trimmed.endsWith("|")) {
            let bsCount = 0;
            for (let p = trimmed.length - 2; p >= 0 && trimmed[p] === "\\"; p -= 1) {
              bsCount += 1;
            }
            if (bsCount % 2 === 0) {
              trimmed = trimmed.slice(0, -1);
            }
          }
          const cells = [];
          let current = "";
          for (let k = 0; k < trimmed.length; k += 1) {
            if (trimmed[k] === "\\" && k + 1 < trimmed.length && trimmed[k + 1] === "|") {
              current += "|";
              k += 1;
            } else if (trimmed[k] === "|") {
              cells.push(current.trim());
              current = "";
            } else {
              current += trimmed[k];
            }
          }
          cells.push(current.trim());
          return cells;
        };

        const tableWrap = document.createElement("div");
        tableWrap.className = "table-wrap";
        const table = document.createElement("table");
        const thead = document.createElement("thead");
        const headTr = document.createElement("tr");
        for (const cellText of parseRow(lines[i])) {
          const th = document.createElement("th");
          appendInlineNodes(th, cellText);
          headTr.appendChild(th);
        }
        thead.appendChild(headTr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        i += 2;
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          const tr = document.createElement("tr");
          for (const cellText of parseRow(lines[i])) {
            const td = document.createElement("td");
            appendInlineNodes(td, cellText);
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
          i += 1;
        }
        table.appendChild(tbody);
        tableWrap.appendChild(table);
        frag.appendChild(tableWrap);
        continue;
      }

      if (line.trim().startsWith(">")) {
        const bq = document.createElement("blockquote");
        const quoteLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
          i += 1;
        }
        appendInlineNodes(bq, quoteLines.join(" "));
        frag.appendChild(bq);
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const ul = document.createElement("ul");
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          const li = document.createElement("li");
          appendInlineNodes(li, lines[i].replace(/^\s*[-*]\s+/, ""));
          ul.appendChild(li);
          i += 1;
        }
        frag.appendChild(ul);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const ol = document.createElement("ol");
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          const li = document.createElement("li");
          appendInlineNodes(li, lines[i].replace(/^\s*\d+\.\s+/, ""));
          ol.appendChild(li);
          i += 1;
        }
        frag.appendChild(ol);
        continue;
      }

      const paraLines = [line];
      i += 1;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,6})\s+/.test(lines[i]) &&
        !/^\s*(`{3,}|~{3,})/.test(lines[i]) &&
        !/^\s*---+\s*$/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*>/.test(lines[i]) &&
        !/^\s*!\[/.test(lines[i]) &&
        !(
          lines[i].includes("|") &&
          i + 1 < lines.length &&
          /^\s*\|?[\s:\-]+\|[\s:\-|]*$/.test(lines[i + 1])
        )
      ) {
        paraLines.push(lines[i]);
        i += 1;
      }
      const p = document.createElement("p");
      appendInlineNodes(p, paraLines.join(" "));
      frag.appendChild(p);
    }

    container.replaceChildren(frag);
  }

  function syncUrlHash() {
    const params = new URLSearchParams();
    params.set("view", state.view);
    if (state.view === "search" && state.currentDoc && state.currentDoc.doc_id) {
      params.set("doc", state.currentDoc.doc_id);
    }
    const targetHash = `#${params.toString()}`;
    if (window.location.hash !== targetHash) {
      try {
        history.replaceState(null, "", targetHash);
      } catch (_) {}
    }
  }

  function switchView(viewName) {
    state.view = viewName;
    for (const btn of els.navLinks) {
      const isCurrent = btn.dataset.view === viewName;
      if (isCurrent) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    }
    for (const [key, section] of Object.entries(els.views)) {
      section.hidden = key !== viewName;
    }
    syncUrlHash();
    if (viewName === "wiki") {
      loadWiki();
    }
  }

  function selectReaderTab(tabBtn) {
    for (const btn of els.tabButtons) {
      const selected = btn === tabBtn;
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      btn.toggleAttribute("focusgroupstart", selected);
    }
    for (const panel of els.tabPanels) {
      const ownsPanel = panel.getAttribute("aria-labelledby") === tabBtn.id;
      if (ownsPanel) {
        panel.hidden = false;
        panel.setAttribute("tabindex", "0");
      } else {
        panel.hidden = "until-found";
        panel.removeAttribute("tabindex");
      }
    }
  }

  function initReaderTabs() {
    for (const btn of els.tabButtons) {
      btn.addEventListener("click", () => selectReaderTab(btn));
    }
    if (els.tablist) {
      els.tablist.addEventListener("keydown", (e) => {
        if ("focusGroup" in HTMLElement.prototype || e.defaultPrevented) return;
        const idx = els.tabButtons.indexOf(document.activeElement);
        if (idx === -1) return;
        let nextIdx = -1;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % els.tabButtons.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + els.tabButtons.length) % els.tabButtons.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = els.tabButtons.length - 1;
        if (nextIdx !== -1) {
          e.preventDefault();
          const target = els.tabButtons[nextIdx];
          target.focus();
          selectReaderTab(target);
        }
      });
    }
    for (const panel of els.tabPanels) {
      panel.addEventListener("beforematch", () => {
        const ownerId = panel.getAttribute("aria-labelledby");
        const btn = els.tabButtons.find((b) => b.id === ownerId);
        if (btn) selectReaderTab(btn);
      });
    }
  }

  async function refreshStatusAndFilters() {
    const [statusData, topicsData, notesData] = await Promise.all([
      apiFetch("/api/status"),
      apiFetch("/api/topics"),
      apiFetch("/api/docs?only_notes=true&limit=200"),
    ]);

    const llmLabel = statusData.llm_available
      ? `模型在线（${statusData.llm_model}）`
      : "离线词法模式";
    els.headerSummary.textContent = `文档 ${statusData.total_docs} · 笔记 ${statusData.total_notes} · ${llmLabel}`;

    state.topics = topicsData.topics || [];
    renderFilterList(els.topicList, state.topics, "topic", state.topic);
    renderFilterList(els.tagList, topicsData.tags || [], "tag", state.tag);
    els.clearFiltersBtn.hidden = !(state.topic || state.tag || state.scope !== "all");

    // Populate Wiki topic selector and shared topic datalist
    const currentTopicVal = els.wikiTopicSelect.value;
    els.wikiTopicSelect.replaceChildren();
    if (els.existingTopicsList) {
      els.existingTopicsList.replaceChildren();
    }
    for (const t of state.topics) {
      const opt = document.createElement("option");
      opt.value = t.topic;
      opt.textContent = `${t.topic}（${t.doc_count}）`;
      els.wikiTopicSelect.appendChild(opt);
      if (els.existingTopicsList) {
        const dataOpt = document.createElement("option");
        dataOpt.value = t.topic;
        els.existingTopicsList.appendChild(dataOpt);
      }
    }
    if (currentTopicVal && state.topics.some((t) => t.topic === currentTopicVal)) {
      els.wikiTopicSelect.value = currentTopicVal;
    }

    // Populate datalist and note cache for append mode
    state.docs = notesData.items || [];
    els.existingNotesList.replaceChildren();
    for (const item of state.docs) {
      const opt = document.createElement("option");
      opt.value = item.title;
      els.existingNotesList.appendChild(opt);
    }

    // Render ingestion failures if any
    const failures = statusData.failures || [];
    els.failuresBlock.hidden = failures.length === 0;
    els.failuresList.replaceChildren();
    for (const f of failures) {
      const li = document.createElement("li");
      li.textContent = `${f.source_path} — ${f.error}（${f.failed_at}）`;
      els.failuresList.appendChild(li);
    }
  }

  function renderFilterList(listEl, rows, kind, activeValue) {
    listEl.replaceChildren();
    if (!rows.length) {
      const li = document.createElement("li");
      li.className = "filter-empty";
      li.textContent = kind === "topic" ? "暂无主题" : "暂无标签";
      listEl.appendChild(li);
      return;
    }
    for (const row of rows) {
      const label = kind === "topic" ? row.topic : row.tag;
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-btn";
      if (activeValue && activeValue.toLowerCase() === label.toLowerCase()) {
        btn.setAttribute("aria-pressed", "true");
      } else {
        btn.setAttribute("aria-pressed", "false");
      }
      const nameSpan = document.createElement("span");
      nameSpan.textContent = kind === "tag" ? `#${label}` : label;
      const countSpan = document.createElement("span");
      countSpan.className = "count-num";
      countSpan.textContent = String(row.doc_count);
      btn.append(nameSpan, countSpan);

      btn.addEventListener("click", () => {
        if (kind === "topic") {
          state.topic = state.topic === label ? "" : label;
        } else {
          state.tag = state.tag === label ? "" : label;
        }
        if (state.view !== "search") switchView("search");
        refreshStatusAndFilters().then(() => runSearchOrBrowse());
      });

      li.appendChild(btn);
      listEl.appendChild(li);
    }
  }

  function buildHighlightNeedles() {
    const raw = `${state.searchQuery || ""} ${state.searchExtra || ""}`;
    const parts = raw
      .split(/[\s,，;；]+/)
      .map((t) => t.trim())
      .filter((t) => t.length >= 2);
    const seen = new Set();
    const out = [];
    for (const p of parts) {
      const low = p.toLowerCase();
      if (!seen.has(low)) {
        seen.add(low);
        out.push(low);
      }
    }
    out.sort((a, b) => b.length - a.length);
    return out;
  }

  function appendHighlightedText(parent, text, needles) {
    const str = String(text || "");
    if (!str || !needles.length) {
      parent.appendChild(document.createTextNode(str));
      return;
    }
    const lower = str.toLowerCase();
    let cursor = 0;
    while (cursor < str.length) {
      let bestPos = -1;
      let bestLen = 0;
      for (const needle of needles) {
        const idx = lower.indexOf(needle, cursor);
        if (idx !== -1 && (bestPos === -1 || idx < bestPos || (idx === bestPos && needle.length > bestLen))) {
          bestPos = idx;
          bestLen = needle.length;
        }
      }
      if (bestPos === -1) {
        parent.appendChild(document.createTextNode(str.slice(cursor)));
        break;
      }
      if (bestPos > cursor) {
        parent.appendChild(document.createTextNode(str.slice(cursor, bestPos)));
      }
      const mark = document.createElement("mark");
      mark.className = "search-mark";
      mark.textContent = str.slice(bestPos, bestPos + bestLen);
      parent.appendChild(mark);
      cursor = bestPos + bestLen;
    }
  }

  function renderResultsList(items, isSearchResult) {
    els.resultsList.replaceChildren();
    if (!items.length) {
      const li = document.createElement("li");
      li.className = "result-empty";
      li.textContent = isSearchResult
        ? "未检索到匹配条目，可尝试补充同义词或切换筛选范围。"
        : "当前知识库为空，可在“入库与维护”上传文件或“沉淀笔记”新增第一条知识。";
      els.resultsList.appendChild(li);
      return;
    }

    const needles = isSearchResult ? buildHighlightNeedles() : [];
    for (const item of items) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "result-card";
      btn.dataset.docId = item.doc_id;
      if (state.currentDoc && state.currentDoc.doc_id === item.doc_id) {
        btn.setAttribute("aria-current", "true");
      }

      const titleEl = document.createElement("strong");
      titleEl.className = "result-title";
      appendHighlightedText(titleEl, item.title, needles);

      const metaParts = [item.is_note ? "笔记" : (item.source_type || "文档").toUpperCase(), item.topic];
      if (item.section_path) metaParts.push(item.section_path);
      if (item.page_num) metaParts.push(`第 ${item.page_num} 页`);
      if (Array.isArray(item.tags) && item.tags.length) {
        metaParts.push(`#${item.tags.join(" #")}`);
      }

      const metaEl = document.createElement("span");
      metaEl.className = "result-meta";
      metaEl.textContent = metaParts.filter(Boolean).join(" · ");

      const excerptEl = document.createElement("span");
      excerptEl.className = "result-snippet";
      appendHighlightedText(excerptEl, item.snippet || item.summary || "", needles);

      const channels = Array.isArray(item.matched_channels) ? item.matched_channels : [];
      if (channels.length || item.reranked) {
        const badgesEl = document.createElement("span");
        badgesEl.className = "result-badges";
        for (const ch of channels) {
          const badge = document.createElement("span");
          badge.className = "badge";
          badge.textContent = CHANNEL_LABELS[ch] || ch;
          badgesEl.appendChild(badge);
        }
        if (item.reranked) {
          const rerankBadge = document.createElement("span");
          rerankBadge.className = "badge badge-rerank";
          rerankBadge.textContent = "DeepSeek 精排";
          badgesEl.appendChild(rerankBadge);
        }
        btn.append(titleEl, metaEl, badgesEl, excerptEl);
      } else {
        btn.append(titleEl, metaEl, excerptEl);
      }

      btn.addEventListener("click", () => openDocument(item.doc_id, item.section_path || null));
      li.appendChild(btn);
      els.resultsList.appendChild(li);
    }
  }

  async function runSearchOrBrowse() {
    const seq = ++state.reqSeq.search;
    if (state.aborts.search) state.aborts.search.abort();
    const ctrl = new AbortController();
    state.aborts.search = ctrl;

    const query = els.searchQuery.value.trim();
    const extra = els.searchExtra.value.trim();
    state.searchQuery = query;
    state.searchExtra = extra;

    const params = new URLSearchParams();
    if (state.topic) params.set("topic", state.topic);
    if (state.tag) params.set("tag", state.tag);
    if (state.scope === "notes") params.set("only_notes", "true");

    try {
      if (!query) {
        const data = await apiFetch(`/api/docs?${params.toString()}`, { signal: ctrl.signal });
        if (seq !== state.reqSeq.search) return;
        els.resultsHeading.textContent = "条目浏览";
        els.resultsMeta.textContent = `共 ${data.total} 条`;
        renderResultsList(data.items || [], false);
        return;
      }

      params.set("q", query);
      if (extra) params.set("extra", extra);
      params.set("rerank", els.searchRerank.checked ? "true" : "false");

      const data = await apiFetch(`/api/search?${params.toString()}`, { signal: ctrl.signal });
      if (seq !== state.reqSeq.search) return;
      els.resultsHeading.textContent = "检索结果";
      const expandedInfo =
        data.auto_expanded_terms && data.auto_expanded_terms.length
          ? ` · 自动扩词：${data.auto_expanded_terms.join(", ")}`
          : "";
      els.resultsMeta.textContent = `${data.total_hits} 条命中 · ${data.elapsed_ms} ms${expandedInfo}`;
      renderResultsList(data.hits || [], true);

      if (data.hits && data.hits.length && (!state.currentDoc || !data.hits.some((h) => h.doc_id === state.currentDoc.doc_id))) {
        openDocument(data.hits[0].doc_id, data.hits[0].section_path || null);
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      throw err;
    }
  }

  async function openDocument(docId, section = null) {
    const seq = ++state.reqSeq.doc;
    if (state.aborts.doc) state.aborts.doc.abort();
    const ctrl = new AbortController();
    state.aborts.doc = ctrl;

    const params = new URLSearchParams();
    if (section && section !== "正文") {
      params.set("section", section);
    }
    const qs = params.toString();
    const url = `/api/doc/${encodeURIComponent(docId)}${qs ? `?${qs}` : ""}`;

    let doc;
    try {
      doc = await apiFetch(url, { signal: ctrl.signal });
    } catch (err) {
      if (err && err.name === "AbortError") return;
      throw err;
    }
    if (seq !== state.reqSeq.doc) return;

    state.currentDoc = doc;

    els.readerTitle.textContent = doc.title;
    const tagsStr = doc.tags && doc.tags.length ? ` · 标签: ${doc.tags.join(", ")}` : "";
    els.readerMeta.textContent = `ID: ${doc.doc_id} · 主题: ${doc.topic} · 路径: ${doc.md_path}${tagsStr}`;
    els.readerTabs.hidden = false;
    els.openEditMetaBtn.hidden = false;
    els.readerAppendNoteBtn.hidden = !doc.is_note;
    els.openDeleteBtn.hidden = false;

    if (doc.section && doc.section_found) {
      els.activeSectionBar.hidden = false;
      els.activeSectionLabel.textContent = `当前章节：${doc.section}`;
    } else {
      els.activeSectionBar.hidden = true;
    }

    renderMarkdownToElement(els.docMarkdown, doc.content || "");
    renderSectionsList(doc);
    renderAssetsGallery(doc);
    selectReaderTab(els.tabButtons[0]);
    syncUrlHash();

    // Highlight active result card
    for (const btn of els.resultsList.querySelectorAll(".result-card")) {
      if (btn.dataset.docId === doc.doc_id) {
        btn.setAttribute("aria-current", "true");
      } else {
        btn.removeAttribute("aria-current");
      }
    }
  }

  function renderSectionsList(doc) {
    els.sectionsList.replaceChildren();
    const sections = doc.available_sections || [];
    if (!sections.length) {
      const li = document.createElement("li");
      li.textContent = "该文档未检测到多级 Markdown 标题。";
      els.sectionsList.appendChild(li);
      return;
    }
    for (const sec of sections) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "section-jump-btn";
      btn.textContent = sec;
      btn.addEventListener("click", () => openDocument(doc.doc_id, sec));
      li.appendChild(btn);
      els.sectionsList.appendChild(li);
    }
  }

  function renderAssetsGallery(doc) {
    els.assetsGallery.replaceChildren();
    const urls = doc.asset_urls || [];
    if (!urls.length) {
      const p = document.createElement("p");
      p.className = "hint-text";
      p.textContent = "该条目没有提取的截图或图表附件。";
      els.assetsGallery.appendChild(p);
      return;
    }
    urls.forEach((url, idx) => {
      const fig = document.createElement("figure");
      fig.className = "asset-card";
      const img = document.createElement("img");
      img.src = url;
      const capText = (doc.assets && doc.assets[idx]) || `附图 ${idx + 1}`;
      img.alt = `${doc.title} ${capText}`;
      img.loading = "lazy";
      makeImageZoomable(img, url, capText);
      const cap = document.createElement("figcaption");
      cap.textContent = capText;
      fig.append(img, cap);
      els.assetsGallery.appendChild(fig);
    });
  }

  function setWikiMode(mode) {
    state.wikiMode = mode;
    for (const radio of els.wikiModeRadios) {
      radio.checked = radio.value === mode;
    }
    els.wikiTopicWrap.hidden = mode !== "TOPIC";
  }

  async function loadWiki(topicOverride = null) {
    const seq = ++state.reqSeq.wiki;
    if (state.aborts.wiki) state.aborts.wiki.abort();
    const ctrl = new AbortController();
    state.aborts.wiki = ctrl;

    let topicParam = "";
    if (topicOverride) {
      topicParam = topicOverride;
    } else if (state.wikiMode === "TAGS") {
      topicParam = "TAGS";
    } else if (state.wikiMode === "TOPIC") {
      topicParam = els.wikiTopicSelect.value || "";
    }
    const qs = topicParam ? `?topic=${encodeURIComponent(topicParam)}` : "";
    try {
      const data = await apiFetch(`/api/wiki${qs}`, { signal: ctrl.signal });
      if (seq !== state.reqSeq.wiki) return;
      renderMarkdownToElement(els.wikiMarkdown, data.content || "");
    } catch (err) {
      if (err && err.name === "AbortError") return;
      throw err;
    }
  }

  function setOpsBusy(busy) {
    state.opsBusy = busy;
    const buttons = [
      els.btnIngestRaw,
      els.btnPrune,
      els.btnRebuild,
      els.btnDoctor,
      els.btnLint,
      els.btnEnrich,
      els.btnClearFailures,
      els.btnAddTerms,
    ];
    for (const btn of buttons) {
      if (btn) btn.disabled = busy;
    }
    if (els.uploadInput) {
      els.uploadInput.disabled = busy;
    }
  }

  function makeOpsCard(label, value, status = "ok", hint = "") {
    const card = document.createElement("div");
    card.className = `ops-card ops-card-${status}`;
    const titleEl = document.createElement("span");
    titleEl.className = "ops-card-label";
    titleEl.textContent = label;
    const valEl = document.createElement("strong");
    valEl.className = "ops-card-value";
    valEl.textContent = value;
    card.append(titleEl, valEl);
    if (hint) {
      const hintEl = document.createElement("span");
      hintEl.className = "ops-card-hint";
      hintEl.textContent = hint;
      card.appendChild(hintEl);
    }
    return card;
  }

  function renderOpsCards(actionKey, data) {
    if (!els.opsCards) return;
    els.opsCards.replaceChildren();
    if (!data || typeof data !== "object") {
      els.opsCards.hidden = true;
      return;
    }
    const cards = [];
    if (actionKey === "doctor") {
      cards.push(
        makeOpsCard(
          "SQLite 完整性",
          data.db_integrity_ok ? "通过" : "异常",
          data.db_integrity_ok ? "ok" : "err",
          `SQLite ${data.sqlite_version || ""}`
        ),
        makeOpsCard(
          "分词引擎",
          data.uses_jieba ? "jieba 分词" : "内置零依赖分词",
          "ok",
          `Python ${data.python_version || ""}`
        ),
        makeOpsCard(
          "内网模型",
          data.llm_ping_ok === true
            ? `在线（${data.llm_model}）`
            : data.llm_configured
              ? "配置异常/离线"
              : "未配置（纯词法模式）",
          data.llm_ping_ok === true ? "ok" : data.llm_configured ? "warn" : "ok",
          data.llm_ping_message || ""
        )
      );
    } else if (actionKey === "lint") {
      const s = data.summary || {};
      cards.push(
        makeOpsCard("扫描条目", String(s.total_entries ?? 0), "ok"),
        makeOpsCard("严重错误", String(s.errors ?? 0), (s.errors ?? 0) > 0 ? "err" : "ok"),
        makeOpsCard("警告项", String(s.warnings ?? 0), (s.warnings ?? 0) > 0 ? "warn" : "ok"),
        makeOpsCard("待语义补全", String(s.fallback_entries ?? 0), (s.fallback_entries ?? 0) > 0 ? "warn" : "ok")
      );
      for (const issue of (data.issues || []).slice(0, 6)) {
        const sev = issue.severity === "error" ? "err" : issue.severity === "warning" ? "warn" : "ok";
        cards.push(makeOpsCard(issue.code || "检查项", issue.message || "", sev, issue.path || issue.doc_id || ""));
      }
    } else if (actionKey === "enrich") {
      cards.push(
        makeOpsCard("模型状态", data.llm_available ? "在线" : "未配置/离线", data.llm_available ? "ok" : "warn"),
        makeOpsCard("已补全条目", String(data.enriched ?? 0), "ok"),
        makeOpsCard("跳过", String(data.skipped ?? 0), "ok"),
        makeOpsCard("失败", String(data.failed ?? 0), (data.failed ?? 0) > 0 ? "err" : "ok")
      );
    } else if (actionKey === "ingest") {
      cards.push(
        makeOpsCard("扫描文件", String(data.scanned ?? 0), "ok"),
        makeOpsCard("新增/更新", String(data.ingested ?? 0), "ok"),
        makeOpsCard("跳过未改", String(data.skipped ?? 0), "ok"),
        makeOpsCard("失败", String(data.failed ?? 0), (data.failed ?? 0) > 0 ? "err" : "ok")
      );
    }
    if (cards.length) {
      els.opsCards.replaceChildren(...cards);
      els.opsCards.hidden = false;
    } else {
      els.opsCards.hidden = true;
    }
  }

  function setOpsResult(summaryText, detailObjOrText, kind = "ok", actionKey = "") {
    els.opsSummary.textContent = summaryText;
    els.opsSummary.dataset.kind = kind;
    els.opsSummary.hidden = false;
    renderOpsCards(actionKey, typeof detailObjOrText === "object" ? detailObjOrText : null);
    if (detailObjOrText !== undefined && detailObjOrText !== null && detailObjOrText !== "") {
      els.opsRawDetails.hidden = false;
      els.opsOutput.textContent =
        typeof detailObjOrText === "string"
          ? detailObjOrText
          : JSON.stringify(detailObjOrText, null, 2);
    } else {
      els.opsRawDetails.hidden = true;
      els.opsOutput.textContent = "";
    }
  }

  function formatOpsSummary(actionKey, data) {
    if (actionKey === "ingest") {
      return `增量扫描完成：共扫描 ${data.scanned ?? 0} 个文件，新入库/更新 ${data.ingested ?? 0} 条，跳过未变更 ${data.skipped ?? 0} 条，失败 ${data.failed ?? 0} 条。`;
    }
    if (actionKey === "prune") {
      const docsN = (data.pruned_docs || []).length;
      const assetsN = (data.pruned_asset_dirs || []).length;
      return `失效清理完成：移除 ${docsN} 条失效索引记录，清理 ${assetsN} 个孤儿附图目录。`;
    }
    if (actionKey === "rebuild") {
      const failedN = data.failed ?? 0;
      return `索引全量重建完成：成功重建 ${data.rebuilt_entries ?? 0} 条记录${failedN ? `，失败 ${failedN} 条` : ""}。`;
    }
    if (actionKey === "doctor") {
      const dbText = data.db_integrity_ok ? "正常" : "异常";
      const tokText = data.uses_jieba ? "jieba 分词" : "纯 Python 内置分词";
      let llmText = "未配置";
      if (data.llm_configured) {
        if (data.llm_ping_ok === true) llmText = `在线（${data.llm_model}）`;
        else if (data.llm_ping_ok === false) llmText = `不可达（${data.llm_ping_message || "请检查网关"}）`;
        else llmText = `已配置（${data.llm_model}）`;
      }
      const vecText = data.embedding_enabled ? "已启用" : "未启用";
      return `系统自检结论：数据库完整性${dbText} · ${tokText} · 模型${llmText} · 向量检索${vecText}。`;
    }
    if (actionKey === "lint") {
      const s = data.summary || {};
      return `知识库体检完成：共扫描 ${s.total_entries ?? 0} 条，发现 ${s.errors ?? 0} 个错误、${s.warnings ?? 0} 个警告、${s.fallback_entries ?? 0} 条待语义补全。`;
    }
    if (actionKey === "enrich") {
      if (!data.llm_available) {
        return data.message || "内网模型当前未配置或离线，暂未补全离线条目。";
      }
      return `离线语义补全完成：共补全 ${data.enriched ?? 0} 条，跳过 ${data.skipped ?? 0} 条，失败 ${data.failed ?? 0} 条。`;
    }
    if (actionKey === "clear-failures") {
      return `已清空 ${data.cleared ?? 0} 条解析失败记录。`;
    }
    if (actionKey === "terms") {
      return `分词词典已更新：新增 ${data.added_count ?? 0} 个专有名词并立即热重载生效。`;
    }
    return "维护操作执行完成。";
  }

  async function handleFilesUpload(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || state.opsBusy) return;

    const useLlm = els.uploadUseLlm.checked ? "true" : "false";
    const summaryLines = [];
    let okCount = 0;
    let errCount = 0;

    setOpsBusy(true);
    setStatus(`正在上传并解析 ${files.length} 个文件…`, "info");

    try {
      for (const file of files) {
        try {
          const buf = await file.arrayBuffer();
          const url = `/api/upload?filename=${encodeURIComponent(file.name)}&use_llm=${useLlm}`;
          const res = await apiFetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: buf,
          });
          okCount += 1;
          summaryLines.push(
            `[成功] ${file.name} -> 已存入 ${res.saved_raw_path}（入库 ${res.ingested}，跳过 ${res.skipped}，失败 ${res.failed}）`
          );
        } catch (err) {
          errCount += 1;
          summaryLines.push(`[失败] ${file.name} -> ${err.message}`);
        }
      }

      const summaryHeadline =
        errCount === 0
          ? `批量上传完成：共 ${files.length} 个文件全部处理成功。`
          : okCount > 0
            ? `批量上传部分完成：成功 ${okCount} 个，失败 ${errCount} 个。`
            : `批量上传失败：${errCount} 个文件均未能入库。`;

      setOpsResult(summaryHeadline, summaryLines.join("\n"), errCount === 0 ? "ok" : "error");
      setStatus(summaryHeadline, errCount === 0 ? "ok" : "error");
      if (okCount > 0) {
        await refreshStatusAndFilters();
        await runSearchOrBrowse();
      }
    } finally {
      setOpsBusy(false);
    }
  }

  function attachLightDismissFallback(dialog) {
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e)) dialog.close();
    });
  }

  function initDeleteDialog() {
    const dialog = els.deleteDialog;
    attachLightDismissFallback(dialog);

    els.openDeleteBtn.addEventListener("click", () => {
      if (!state.currentDoc) return;
      state.pendingDeleteDoc = state.currentDoc;
      els.deleteDialogDesc.textContent = `条目《${state.currentDoc.title}》（${state.currentDoc.doc_id}）`;
      els.deleteFilesCheckbox.checked = false;
      dialog.showModal();
    });

    dialog.addEventListener("close", async () => {
      const action = dialog.returnValue;
      dialog.returnValue = "";
      const target = state.pendingDeleteDoc;
      state.pendingDeleteDoc = null;
      if (action !== "confirm" || !target) return;

      const deleteFiles = els.deleteFilesCheckbox.checked ? "true" : "false";
      try {
        await apiFetch(
          `/api/doc/${encodeURIComponent(target.doc_id)}?delete_files=${deleteFiles}`,
          { method: "DELETE" }
        );
        state.currentDoc = null;
        els.readerTitle.textContent = "在左侧选择一条记录开始精读";
        els.readerMeta.textContent = "";
        els.readerTabs.hidden = true;
        els.openEditMetaBtn.hidden = true;
        els.readerAppendNoteBtn.hidden = true;
        els.openDeleteBtn.hidden = true;
        syncUrlHash();
        setStatus(`已删除《${target.title}》。`, "ok");
        await refreshStatusAndFilters();
        await runSearchOrBrowse();
      } catch (err) {
        setStatus(err.message, "error");
      }
    });
  }

  function initEditMetaDialog() {
    const dialog = els.editMetaDialog;
    attachLightDismissFallback(dialog);

    els.openEditMetaBtn.addEventListener("click", () => {
      if (!state.currentDoc) return;
      state.pendingEditDoc = state.currentDoc;
      els.editMetaDesc.textContent = `条目《${state.currentDoc.title}》（${state.currentDoc.doc_id}）`;
      els.editMetaTopic.value = state.currentDoc.topic || "";
      els.editMetaTags.value = Array.isArray(state.currentDoc.tags)
        ? state.currentDoc.tags.join(", ")
        : "";
      els.editMetaSummary.value = state.currentDoc.summary || "";
      dialog.showModal();
    });

    dialog.addEventListener("close", async () => {
      const action = dialog.returnValue;
      dialog.returnValue = "";
      const target = state.pendingEditDoc;
      state.pendingEditDoc = null;
      if (action !== "confirm" || !target) return;

      try {
        const res = await apiFetch(`/api/doc/${encodeURIComponent(target.doc_id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            topic: els.editMetaTopic.value.trim(),
            tags: els.editMetaTags.value,
            summary: els.editMetaSummary.value.trim(),
          }),
        });
        setStatus(`已更新《${res.title}》的分类与标签（主题：${res.topic}）。`, "ok");
        await refreshStatusAndFilters();
        await runSearchOrBrowse();
        await openDocument(res.doc_id);
      } catch (err) {
        setStatus(err.message, "error");
      }
    });
  }

  function initLightboxDialog() {
    const dialog = els.lightboxDialog;
    attachLightDismissFallback(dialog);
    dialog.addEventListener("close", () => {
      dialog.returnValue = "";
    });
  }

  function initThemeControls() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");

    const updateSystemHint = () => {
      els.themeSystemLabel.textContent = `跟随系统（当前${mediaQuery.matches ? "深色" : "浅色"}）`;
    };
    updateSystemHint();
    mediaQuery.addEventListener("change", updateSystemHint);

    const syncUiFromStorage = () => {
      let stored = "";
      try {
        stored = localStorage.getItem(THEME_STORAGE_KEY) || "";
      } catch (_) {}
      const effective = stored === "light" || stored === "dark" ? stored : "system";
      if (meta) {
        meta.content = effective === "system" ? "light dark" : effective;
      }
      for (const radio of els.themeRadios) {
        radio.checked = radio.value === effective;
      }
    };

    syncUiFromStorage();

    for (const radio of els.themeRadios) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        const val = radio.value;
        try {
          if (val === "system") {
            localStorage.removeItem(THEME_STORAGE_KEY);
          } else {
            localStorage.setItem(THEME_STORAGE_KEY, val);
          }
        } catch (_) {}
        if (meta) {
          meta.content = val === "system" ? "light dark" : val;
        }
      });
    }

    window.addEventListener("storage", (e) => {
      if (e.key === THEME_STORAGE_KEY) {
        syncUiFromStorage();
      }
    });
  }

  function bindEvents() {
    for (const btn of els.navLinks) {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    }

    document.getElementById("brand-link").addEventListener("click", (e) => {
      e.preventDefault();
      switchView("search");
    });

    for (const radio of els.scopeRadios) {
      radio.addEventListener("change", async () => {
        if (!radio.checked) return;
        state.scope = radio.value;
        await refreshStatusAndFilters();
        await runSearchOrBrowse();
      });
    }

    els.clearFiltersBtn.addEventListener("click", async () => {
      state.topic = "";
      state.tag = "";
      state.scope = "all";
      els.scopeRadios.forEach((r) => {
        r.checked = r.value === "all";
      });
      await refreshStatusAndFilters();
      await runSearchOrBrowse();
    });

    els.searchForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await runSearchOrBrowse();
      } catch (err) {
        setStatus(err.message, "error");
      }
    });

    els.showFullDocBtn.addEventListener("click", () => {
      if (state.currentDoc) {
        openDocument(state.currentDoc.doc_id, null);
      }
    });

    const setNoteMode = (mode) => {
      for (const radio of els.noteModeRadios) {
        radio.checked = radio.value === mode;
      }
    };

    const autofillNoteFromTitle = (titleText) => {
      const needle = String(titleText || "").trim();
      if (!needle) return;
      const matched = (state.docs || []).find(
        (d) => d && (d.is_note === undefined || d.is_note) && String(d.title || "").trim() === needle
      );
      if (matched) {
        els.noteTopic.value = matched.topic || "经验沉淀";
        els.noteTags.value = Array.isArray(matched.tags) ? matched.tags.join(", ") : "";
      }
    };

    els.readerAppendNoteBtn.addEventListener("click", () => {
      const doc = state.currentDoc;
      if (!doc || !doc.is_note) return;
      setNoteMode("append");
      els.noteTitle.value = doc.title || "";
      els.noteTopic.value = doc.topic || "经验沉淀";
      els.noteTags.value = Array.isArray(doc.tags) ? doc.tags.join(", ") : "";
      switchView("note");
      els.noteContent.focus();
      setStatus(`已切换至追加模式：将追加到笔记《${doc.title}》末尾。`, "info");
    });

    els.noteTitle.addEventListener("input", () => autofillNoteFromTitle(els.noteTitle.value));
    els.noteTitle.addEventListener("change", () => autofillNoteFromTitle(els.noteTitle.value));

    for (const radio of els.wikiModeRadios) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        setWikiMode(radio.value);
        loadWiki().catch((err) => setStatus(err.message, "error"));
      });
    }

    els.wikiTopicSelect.addEventListener("change", () => {
      loadWiki().catch((err) => setStatus(err.message, "error"));
    });

    els.wikiMarkdown.addEventListener("click", async (e) => {
      const link = e.target.closest("a[href]");
      if (!link) return;
      const href = link.getAttribute("href") || "";
      if (href.startsWith("./")) {
        e.preventDefault();
        const target = safeDecodeUri(href.slice(2)).split("#")[0].trim();
        const upper = target.toUpperCase();
        if (upper === "INDEX.MD") {
          setWikiMode("INDEX");
          loadWiki().catch((err) => setStatus(err.message, "error"));
        } else if (upper === "TAGS.MD") {
          setWikiMode("TAGS");
          loadWiki().catch((err) => setStatus(err.message, "error"));
        } else if (target.toLowerCase().endsWith(".md")) {
          const slug = target.slice(0, -3);
          setWikiMode("TOPIC");
          const optMatch = Array.from(els.wikiTopicSelect.options).find(
            (o) => o.value.toLowerCase() === slug.toLowerCase()
          );
          if (optMatch) {
            els.wikiTopicSelect.value = optMatch.value;
          }
          loadWiki(slug).catch((err) => setStatus(err.message, "error"));
        }
        return;
      }

      if (href.startsWith("../docs/") || href.startsWith("../notes/")) {
        e.preventDefault();
        const mdPath = safeDecodeUri(href.slice(3)).split("#")[0].trim();
        if (!mdPath) return;
        try {
          switchView("search");
          await openDocument(mdPath);
        } catch (err) {
          setStatus(err.message, "error");
        }
      }
    });

    els.noteForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const modeRadio = els.noteModeRadios.find((r) => r.checked);
      const mode = modeRadio ? modeRadio.value : "overwrite";
      const topicVal = els.noteTopic.value.trim();
      try {
        const res = await apiFetch("/api/notes", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: els.noteTitle.value,
            topic: topicVal || null,
            tags: els.noteTags.value,
            content: els.noteContent.value,
            mode,
            use_llm: els.noteUseLlm.checked,
          }),
        });
        setStatus(`笔记《${res.title}》已${mode === "append" ? "追加并" : "保存并"}刷新索引。`, "ok");
        els.noteContent.value = "";
        await refreshStatusAndFilters();
        await runSearchOrBrowse();
      } catch (err) {
        setStatus(err.message, "error");
      }
    });

    els.uploadInput.addEventListener("change", (e) => {
      handleFilesUpload(e.target.files).catch((err) => setStatus(err.message, "error"));
      e.target.value = "";
    });

    els.uploadDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        if (e.target === els.uploadInput) return;
        e.preventDefault();
        els.uploadInput.click();
      }
    });

    els.uploadDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.uploadDropzone.classList.add("is-dragover");
    });
    els.uploadDropzone.addEventListener("dragleave", () => {
      els.uploadDropzone.classList.remove("is-dragover");
    });
    els.uploadDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.uploadDropzone.classList.remove("is-dragover");
      handleFilesUpload(e.dataTransfer.files).catch((err) => setStatus(err.message, "error"));
    });

    const runOpsAction = async (actionKey, label, fn) => {
      if (state.opsBusy) return;
      setOpsBusy(true);
      setStatus(`正在执行：${label}…`, "info");
      try {
        const data = await fn();
        const summaryText = formatOpsSummary(actionKey, data);
        setOpsResult(summaryText, data, "ok", actionKey);
        setStatus(`${label}完成。`, "ok");
        await refreshStatusAndFilters();
        await runSearchOrBrowse();
      } catch (err) {
        setOpsResult(`${label}失败：${err.message}`, "", "error", actionKey);
        setStatus(err.message, "error");
      } finally {
        setOpsBusy(false);
      }
    };

    els.btnIngestRaw.addEventListener("click", () =>
      runOpsAction("ingest", "扫描 raw/ 增量入库", () =>
        apiFetch("/api/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ use_llm: els.uploadUseLlm.checked }),
        })
      )
    );
    els.btnPrune.addEventListener("click", () =>
      runOpsAction("prune", "清理失效记录", () => apiFetch("/api/prune", { method: "POST" }))
    );

    attachLightDismissFallback(els.rebuildDialog);
    els.btnRebuild.addEventListener("click", () => {
      if (state.opsBusy || !els.rebuildDialog) return;
      els.rebuildUseLlmCheckbox.checked = false;
      els.rebuildDialog.showModal();
    });
    els.rebuildDialog.addEventListener("close", () => {
      const action = els.rebuildDialog.returnValue;
      els.rebuildDialog.returnValue = "";
      if (action !== "confirm") return;
      const useLlm = Boolean(els.rebuildUseLlmCheckbox.checked);
      runOpsAction("rebuild", "全量重建索引", () =>
        apiFetch("/api/rebuild", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ use_llm: useLlm }),
        })
      );
    });

    els.btnDoctor.addEventListener("click", () =>
      runOpsAction("doctor", "系统自检 (Doctor)", () => apiFetch("/api/doctor?check_llm=true"))
    );
    els.btnLint.addEventListener("click", () =>
      runOpsAction("lint", "知识库体检 (Lint)", () =>
        apiFetch("/api/lint", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ with_llm: false }),
        })
      )
    );
    els.btnEnrich.addEventListener("click", () =>
      runOpsAction("enrich", "补全离线语义 (Enrich)", () =>
        apiFetch("/api/enrich", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ only_fallback: true }),
        })
      )
    );
    els.btnClearFailures.addEventListener("click", () =>
      runOpsAction("clear-failures", "清空失败记录", () => apiFetch("/api/clear-failures", { method: "POST" }))
    );

    els.termsForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const terms = els.termsInput.value
        .replace(/，/g, ",")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      if (!terms.length) return;
      await runOpsAction("terms", "添加专有名词到分词词典", async () => {
        const res = await apiFetch("/api/terms", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ terms }),
        });
        els.termsInput.value = "";
        return res;
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
      const active = document.activeElement;
      const tag = active ? active.tagName : "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (active && active.isContentEditable)) {
        return;
      }
      if (document.querySelector("dialog[open]")) return;
      e.preventDefault();
      if (state.view !== "search") {
        switchView("search");
      }
      els.searchQuery.focus();
      els.searchQuery.select();
    });
  }

  async function applyHashState() {
    const raw = window.location.hash.replace(/^#/, "");
    if (!raw || !raw.includes("=")) return;
    const params = new URLSearchParams(raw);
    const view = params.get("view");
    const docId = params.get("doc");
    if (view && els.views[view]) {
      switchView(view);
    }
    if (docId) {
      try {
        await openDocument(docId);
      } catch (_) {}
    }
  }

  async function bootstrap() {
    initThemeControls();
    initReaderTabs();
    initDeleteDialog();
    initEditMetaDialog();
    initLightboxDialog();
    bindEvents();
    window.addEventListener("hashchange", () => {
      applyHashState();
    });
    try {
      await refreshStatusAndFilters();
      await runSearchOrBrowse();
      await applyHashState();
    } catch (err) {
      setStatus(`初始化失败：${err.message}`, "error");
    }
  }

  bootstrap();
})();
