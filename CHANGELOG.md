# Changelog

All notable changes to `opencode-kb` will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to Semantic Versioning.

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
