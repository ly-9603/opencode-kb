# Changelog

All notable changes to `opencode-kb` will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to Semantic Versioning.

## [2.2.0] - 2026-12-13

### Added
- **10-Tool Multimodal MCP Server, Resources & Prompts**: added `kb_read_asset(asset_path)` returning MCP `Image` payloads for extracted architectural diagrams/scanned pages and `kb_update_doc(doc_id, topic?, tags?, summary?)` for metadata updates; added 3 `kb://` resources/templates (`kb://wiki/index`, `kb://wiki/tags`, `kb://doc/{doc_id}`) and 2 structured prompts (`kb_research_topic`, `kb_capture_troubleshooting_note`).
- **Workflow CLI Suite**: added `update-doc`, `enrich`, `lint`, `init-opencode`, and polling `watch` subcommands to streamline intranet batch curation and `opencode` workspace bootstrapping.
- **Pure-Stdlib Extra Parsers**: added native parsers for `.html`/`.htm` (stripping `<script>`/`<style>` while preserving headings, code, and tables), `.csv`/`.tsv`, `.xml`, and `.log`.
- **Local Web Security & Workbench APIs**: added local `Host` allowlist (`127.0.0.1`/`localhost`/`::1` and non-wildcard bound host) plus mutating `Origin`/`Sec-Fetch-Site: cross-site` `403` CSRF protection, `POST /api/ingest` path boundary checks against `kb_root` + `web.allowed_ingest_roots`, and new `PATCH /api/doc/{doc_id}`, `POST /api/lint`, and `POST /api/enrich` routes.
- **Workbench UI Upgrades (`opencode-kb ui`)**: added inline metadata editor modal (`#edit-meta-dialog`), diagram lightbox modal (`#lightbox-dialog`), rebuild confirmation modal (`#rebuild-dialog`), one-click code block copy toolbar, scrollable wide Markdown tables, `<mark>` search term highlights, URL hash state sync, and structured Chinese summary cards for Ops/Doctor/Lint/Enrich with collapsed raw JSON `<details>`.
- **Jieba CI Verification**: added `test-jieba` GitHub Actions job installing `.[cn,dev]` alongside the 4-cell Windows/Linux Python matrix.

### Changed
- **Storage & Indexing Performance**: reused search SQLite connections in `storage.py`, batched write transactions, switched FTS5 cleanup to `rowid`-indexed deletes, and added two-phase vector search.
- **Retrieval Quality & Chunking**: prepended zero-cost `[title > section]` context during chunk indexing, filtered rerank noise candidates, enabled weak-hit auto-expansion alongside zero-hit expansion, refined C++/C#/.NET tokenization, and preserved balanced variable-length code fences when splitting chunks.
- **Core Hardening & Workflow Services**: added UTF-8 byte-safe slug truncation, Windows reserved-name guards, `kb_root` symlink/containment safety checks, and frontmatter metadata writeback on rebuild.

### Fixed
- **Parsers & LLM Resilience**: fixed PDF vision heading demotion so section slicing (e.g., `第 1 页`) remains intact, improved XLSX empty-row skipping and PPTX `PicturePlaceholder` image extraction, fixed embedded JSON extraction inside code fences, and prevented CJK query tokenization bleed.

## [2.1.0] - 2026-12-12

### Added
- **MCP Tool Metadata & Parameters**: annotated all 8 `FastMCP` tools with readable `title` and `ToolAnnotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`), added optional `use_llm: bool = True` and structured error output to `kb_ingest`, and upgraded dependency lower bound to `mcp>=1.10.0,<2.0.0`.
- **Smart Encoding & Chinese Office Support**: added zero-dependency `read_text_smart()` (`utf-8-sig` -> `utf-8` -> `gb18030` -> fallback) across text parsing, note reading/appending, index rebuild, and CLI `--file`; added Chinese Word heading styles (`标题`, `标题 1`..`4`) and recursive PPTX `GroupShape` parsing.
- **Web Console SPA & Note Append Workflow**: added plain-language Chinese channel badges (`语义摘要`, `全文词频`, `多词精准`, `子串匹配`, `向量语义`, `DeepSeek 精排`), interactive Wiki SPA navigation (`./INDEX.md`, `./TAGS.md`, `./<slug>.md`, `../docs/...`, `../notes/...`), reader `"追加到此笔记"` shortcut, note title auto-fill for `topic`/`tags`, `/` search shortcut, keyboard-accessible upload dropzone, and per-file upload error isolation.
- **CLI & Regression Suite**: added `opencode-kb --version` and dedicated CLI regression tests (`tests/test_cli.py`), plus expanded test coverage for retrieval attribution, GB18030/BOM/Office parsing, orphan asset cleanup, exact-match delete safety, MCP annotations, and Web Console streaming/zero-CDN contracts.

### Changed
- **Web Console Non-Blocking Execution & Streaming Upload Guard**: offloaded blocking `kb.*` routes to Starlette/AnyIO threadpools and enforced early `413` rejection via `Content-Length` pre-check plus streaming byte-limit enforcement in `/api/upload`.
- **Pipeline Thread Safety & Batch Embeddings**: guarded `KnowledgeBaseService` write operations and Wiki refreshes with `threading.RLock`, batched `embed_texts` calls in chunks of 32, and kept `PRAGMA journal_mode=WAL` initialization in `ensure_schema()` while tuning per-connection `busy_timeout`, `synchronous=NORMAL`, and `foreign_keys=ON`.
- **Agent & Config Examples**: cleaned non-schema `_comment_remote_example` from `opencode.json.example` (documented remote HTTP MCP config in `README.md`), and expanded `AGENTS.md.example` with `kb_status`, empty-search `extra_terms` retry, and `available_sections` slice reading guidance.

### Fixed
- **Retrieval Precision & Rerank Stability**: prevented `doc_semantic` hits from polluting Chunk 0 when chunk-level hits exist for the same document, reused mixed tokenization in `_make_snippet`, normalized full-width ASCII and Chinese punctuation in `tokenizer.py`, preserved safe line overlap in long-paragraph `chunker.py` splits, widened rerank snippet/summary context, and hardened `<think>` stripping + `raw_decode` JSON extraction in `llm_client.py`.
- **Note Append, Safe Deletion & Rebuild Resilience**: preserved original note `topic` when `topic` is omitted in `append` mode (CLI, MCP, Web, and service), disabled fuzzy substring matching in `delete_doc` (`allow_fuzzy=False` + escaped `LIKE`), pruned stale per-doc assets on re-ingestion, preserved frontmatter `source_path`/`source_type` on canonical re-ingest, escaped `|` in `WikiManager` Markdown tables, isolated single-file parse errors during `rebuild_index`, and validated `LLM_TIMEOUT_SECONDS > 0` in `load_config`.
- **Web UI Highlights & Markdown Tables**: fixed `.result-card` `aria-current="true"` selection state and supported escaped `\|` cells and `#{1,6}` headings in the Web Markdown renderer.

## [2.0.0] - 2026-12-12

### Breaking Changes
- **Dropped v0.1.0 schema migration baggage**: bumped SQLite `PRAGMA user_version` to `200` and removed legacy `v1 -> v2` migration helpers; existing pre-2.0 workspaces should recreate their disposable index cleanly with `opencode-kb rebuild`.
- **Lean `chunks_fts` schema**: removed redundant document-level columns (`summary_tok`, `synonyms_tok`, `questions_tok`) from `chunks_fts`; document-level semantic retrieval is served exclusively by `docs_fts`.

### Added
- **Zero-CDN Intranet Local Web Console (`opencode-kb ui`)**: built on `Starlette` + `Uvicorn` with strict CSP & security headers, supporting:
  - Instant search (`检索与精读`) with synonym expansion, rerank toggle, latency display, integrated chapter navigation (`章节目录`), and extracted diagram preview (`/api/assets/...`).
  - `Wiki 地图` browser (`INDEX.md`, `TAGS.md`, and per-topic pages).
  - `沉淀笔记` editor supporting `overwrite` and `append` modes with existing-title autocomplete.
  - `入库与维护` workbench with drag-and-drop file upload (`/api/upload`), raw scan, prune, rebuild, Doctor diagnostics, custom dictionary management, failure log clearing, and 3-state OS-aware light/dark appearance settings.
- **Core & CLI Additions**: `upload_and_ingest()`, `list_tags()`, `clear_failures()`, `resolve_asset_path()`, `read_doc()` always returning `available_sections`, plus `opencode-kb tags`, `opencode-kb clear-failures`, and `opencode-kb ui`.
- **GitHub Actions CI**: automated Windows + Linux (`ubuntu-latest`, `windows-latest`) test matrix and MCP `stdio` hygiene verification.

## [0.2.0] - 2026-12-12

### Added
- 4-channel weighted RRF hybrid retrieval (`docs_fts`, `chunks_fts`, `AND`-boost, separated ASCII+CJK `trigram`), `tag`/`only_notes` filtering, and zero-hit DeepSeek query expansion.
- Optional intranet Embedding HTTP API hook backed by pure-Python `array('f')` `chunk_vectors`.
- DeepSeek retry with exponential backoff, TOC-aware enrichment for long documents, smart PDF header-logo filtering + vector diagram detection, SHA-256 image deduplication, and parallel vision batching.
- Table header preservation in `chunk_markdown`, `TAGS.md` generation, `append`-mode notes, `list_docs`, `delete_doc`, `prune_missing`, `add_custom_terms`, and `doctor`.
- Secret isolation (`init_workspace` never persists API keys) and atomic file writes (`atomic_write_text`).

## [0.1.0] - 2026-12-03

### Added
- Initial release of zero-weight, pure-PyPI, Windows/Linux personal knowledge base with PDF/Office/Markdown/code parsing, SQLite FTS5 hybrid search, LLM-Wiki, 6-tool `FastMCP` server, and `opencode-kb` CLI.
