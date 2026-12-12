"""Static contract and strict-CSP / zero-CDN tests for the Web Console UI (Milestone 2B)."""

from __future__ import annotations

import re
from pathlib import Path

from starlette.testclient import TestClient

from opencode_kb.config import KBConfig
from opencode_kb.pipeline import KnowledgeBaseService
from opencode_kb.web import create_web_app

STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "opencode_kb" / "static"


def test_static_assets_zero_cdn_and_no_external_urls() -> None:
    files = sorted(p for p in STATIC_DIR.iterdir() if p.is_file())
    assert files, "Expected static assets directory to contain files"

    forbidden_patterns = (
        re.compile(r"https?://", re.IGNORECASE),
        re.compile(r"(?<![:\w])//(?:cdn|fonts|unpkg|jsdelivr|cdnjs)", re.IGNORECASE),
    )

    for path in files:
        content = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            match = pat.search(content)
            assert match is None, f"Found forbidden external URL pattern {match.group(0)!r} in {path.name}"


def test_index_html_strict_csp_compliance() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    # Every <script> tag must reference a local /assets/ file and contain no inline JS.
    script_tags = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.IGNORECASE | re.DOTALL)
    assert len(script_tags) >= 2
    for attrs, body in script_tags:
        assert re.search(r'\bsrc\s*=\s*"/assets/[^"]+"', attrs), f"Unexpected script src attrs: {attrs}"
        assert body.strip() == "", f"Inline script body is forbidden under strict CSP: {body!r}"

    # No <style> tags, inline style= attributes, or on*= event handlers.
    assert re.search(r"<style\b", html, re.IGNORECASE) is None
    assert re.search(r"\sstyle\s*=", html, re.IGNORECASE) is None
    assert re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE) is None


def test_app_js_no_unsafe_dom_injection() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert forbidden not in js, f"Unsafe DOM/JS construct {forbidden!r} found in app.js"


def test_ui_contracts_badges_highlight_wiki_and_note_loop() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # 1) Result card active highlight fix
    assert "dataset.docId" in js
    assert 'setAttribute("aria-current", "true")' in js
    assert '.result-card[aria-current="true"]' in css

    # 2) Plain-language channel badges & DeepSeek rerank badge
    for channel_key, label in (
        ("doc_semantic", "语义摘要"),
        ("fts_bm25", "全文词频"),
        ("fts_and_boost", "多词精准"),
        ("trigram", "子串匹配"),
        ("vector", "向量语义"),
    ):
        assert channel_key in js
        assert label in js
    assert "DeepSeek 精排" in js
    assert ".result-badges" in css
    assert ".badge-rerank" in css

    # 3) Wiki SPA navigation (including ../docs/ and ../notes/ + decodeURIComponent)
    assert "../docs/" in js
    assert "../notes/" in js
    assert "decodeURIComponent" in js
    assert "INDEX.MD" in js
    assert "TAGS.MD" in js

    # 4) Note read-write loop (append button + title auto-fill from state.docs)
    assert 'id="reader-append-note-btn"' in html
    assert "readerAppendNoteBtn" in js
    assert "doc.is_note" in js
    assert "state.docs" in js
    assert "autofillNoteFromTitle" in js

    # 5) Upload/ops resilience, Chinese summary, keyboard shortcuts & Markdown improvements
    assert 'id="ops-summary"' in html
    assert "setOpsBusy" in js
    assert "formatOpsSummary" in js
    assert "uploadDropzone" in js
    assert 'e.key === "Enter" || e.key === " "' in js
    assert 'e.key !== "/"' in js
    assert "#{1,6}" in js


def test_web_ui_served_html_and_headers(tmp_path: Path) -> None:
    cfg = KBConfig(kb_root=tmp_path / "kb")
    svc = KnowledgeBaseService(cfg)
    svc.init_workspace()
    client = TestClient(create_web_app(cfg, service=svc))

    resp = client.get("/")
    assert resp.status_code == 200
    assert "reader-append-note-btn" in resp.text
    assert "ops-summary" in resp.text
    csp = resp.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "style-src 'self'" in csp


def test_v22_workbench_aria_dialogs_ops_cards_and_no_legacy_bloat() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # Accessible WAI-ARIA tablist & tabs
    assert 'role="tablist"' in html
    assert 'role="tab"' in html
    assert 'aria-controls="panel-content"' in html
    assert 'focusGroup' in js

    # New native dialogs without redundant ARIA modal attributes
    for dialog_id in ("delete-dialog", "edit-meta-dialog", "rebuild-dialog", "lightbox-dialog"):
        assert f'id="{dialog_id}"' in html
    for dialog_tag in re.findall(r"<dialog\b[^>]*>", html, re.IGNORECASE):
        assert 'role="dialog"' not in dialog_tag
        assert 'aria-modal=' not in dialog_tag

    # Workbench affordances & CSS counterparts
    for marker in ("btn-lint", "btn-enrich", "open-edit-meta-btn", "ops-cards", "ops-raw-details"):
        assert marker in html
    for js_marker in ("search-mark", "code-block", "table-wrap", "openLightbox", "renderOpsCards"):
        assert js_marker in js
    for css_marker in (".code-block", ".table-wrap", "mark.search-mark", ".ops-cards", "#lightbox-dialog[open]"):
        assert css_marker in css
