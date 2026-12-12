"""Command-line interface for initializing, ingesting, searching, managing, and serving opencode-kb."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from opencode_kb import __version__
from opencode_kb.config import load_config
from opencode_kb.parsers import read_text_smart
from opencode_kb.pipeline import KnowledgeBaseService
from opencode_kb.server import create_mcp_server


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opencode-kb",
        description="Zero-weight cross-platform personal AI knowledge base for OpenCode",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"opencode-kb {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--kb-root", help="Knowledge base root directory")
        p.add_argument("--config", help="Path to kb_config.yaml")

    p_init = sub.add_parser("init", help="Initialize a knowledge base directory")
    add_common_flags(p_init)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or directory (default: raw/)")
    add_common_flags(p_ingest)
    p_ingest.add_argument("path", nargs="?", default=None, help="File or directory to ingest")
    p_ingest.add_argument("--force", action="store_true", help="Re-ingest unchanged files")
    p_ingest.add_argument("--no-llm", action="store_true", help="Skip all LLM calls")

    p_search = sub.add_parser("search", help="Search the knowledge base")
    add_common_flags(p_search)
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--topic", help="Restrict search to a topic")
    p_search.add_argument("--tag", help="Restrict search to a tag")
    p_search.add_argument("--notes-only", action="store_true", help="Only search notes")
    p_search.add_argument("--extra", action="append", default=[], help="Extra query expansion term")
    p_search.add_argument("--top-k", type=int, default=8, help="Max results")
    p_search.add_argument("--no-rerank", action="store_true", help="Disable LLM reranking")

    p_read = sub.add_parser("read", help="Read a document or section by doc_id")
    add_common_flags(p_read)
    p_read.add_argument("doc_id", help="Document ID, relative md_path, or title")
    p_read.add_argument("--section", help="Section heading filter")
    p_read.add_argument("--max-chars", type=int, default=30000, help="Character limit")

    p_note = sub.add_parser("save-note", help="Save, update, or append a knowledge note")
    add_common_flags(p_note)
    p_note.add_argument("--title", required=True, help="Note title")
    p_note.add_argument(
        "--topic",
        default=None,
        help="Topic name (defaults to '经验沉淀' on new notes, or preserves existing topic on --append)",
    )
    p_note.add_argument("--tags", default="", help="Comma-separated tags")
    p_note.add_argument("--content", help="Note body text")
    p_note.add_argument("--file", help="Read note body from text file (UTF-8/GB18030)")
    p_note.add_argument("--append", action="store_true", help="Append to existing note instead of overwriting")
    p_note.add_argument("--no-llm", action="store_true", help="Skip LLM enrichment")

    p_wiki = sub.add_parser("wiki", help="Print LLM-Wiki INDEX.md, TAGS, or topic page")
    add_common_flags(p_wiki)
    p_wiki.add_argument("topic", nargs="?", default=None, help="Optional topic name or TAGS")
    p_wiki.add_argument("--max-chars", type=int, default=25000, help="Character limit")

    p_list = sub.add_parser("list", help="List documents and notes")
    add_common_flags(p_list)
    p_list.add_argument("--topic", help="Filter by topic")
    p_list.add_argument("--tag", help="Filter by tag")
    p_list.add_argument("--notes-only", action="store_true", help="List only notes")
    p_list.add_argument("--limit", type=int, default=50, help="Max items")

    p_tags = sub.add_parser("tags", help="List all indexed tags and counts")
    add_common_flags(p_tags)

    p_del = sub.add_parser("delete", help="Delete a document or note from the index")
    add_common_flags(p_del)
    p_del.add_argument("doc_id", help="Document ID, relative md_path, or title")
    p_del.add_argument(
        "--delete-files",
        action="store_true",
        help="Also remove canonical Markdown and assets directory",
    )

    p_prune = sub.add_parser("prune", help="Prune stale records and orphaned assets")
    add_common_flags(p_prune)

    p_clear_fail = sub.add_parser("clear-failures", help="Clear recorded ingestion failures")
    add_common_flags(p_clear_fail)

    p_term = sub.add_parser("add-term", help="Add custom terms to .kb/custom_dict.txt")
    add_common_flags(p_term)
    p_term.add_argument("terms", nargs="+", help="One or more intranet domain terms")

    p_doctor = sub.add_parser("doctor", help="Run diagnostic checks on runtime and DB integrity")
    add_common_flags(p_doctor)
    p_doctor.add_argument("--check-llm", action="store_true", help="Send a live ping to the LLM endpoint")

    p_rebuild = sub.add_parser("rebuild", help="Rebuild SQLite index and Wiki from docs/ + notes/")
    add_common_flags(p_rebuild)
    p_rebuild.add_argument("--use-llm", action="store_true", help="Re-run LLM enrichment during rebuild")

    p_update = sub.add_parser("update-doc", help="Update topic, tags, summary, or title for an indexed entry")
    add_common_flags(p_update)
    p_update.add_argument("doc_id", help="Exact doc_id, relative md_path, source_path, or title")
    p_update.add_argument("--topic", default=None, help="New topic name")
    p_update.add_argument("--tags", default=None, help="Comma-separated replacement tags")
    p_update.add_argument("--summary", default=None, help="New summary text")
    p_update.add_argument("--title", default=None, help="New title")

    p_enrich = sub.add_parser("enrich", help="Run DeepSeek semantic enrichment on fallback/offline entries")
    add_common_flags(p_enrich)
    p_enrich.add_argument("--all", action="store_true", help="Re-enrich all entries instead of only fallback ones")
    p_enrich.add_argument("--limit", type=int, default=None, help="Max entries to enrich in one run")

    p_lint = sub.add_parser("lint", help="Audit knowledge base consistency and orphan assets")
    add_common_flags(p_lint)
    p_lint.add_argument("--with-llm", action="store_true", help="Include optional DeepSeek consistency hints")

    p_init_oc = sub.add_parser("init-opencode", help="Generate opencode.json and AGENTS.md snippets")
    add_common_flags(p_init_oc)
    p_init_oc.add_argument("--project-dir", default=".", help="Target project directory (default: current dir)")
    p_init_oc.add_argument("--force", action="store_true", help="Overwrite existing opencode-kb entries")

    p_watch = sub.add_parser("watch", help="Poll raw/ directory and ingest changes automatically")
    add_common_flags(p_watch)
    p_watch.add_argument("--interval", type=float, default=3.0, help="Polling interval in seconds (default: 3.0)")
    p_watch.add_argument("--no-llm", action="store_true", help="Skip all LLM calls during watch ingestion")
    p_watch.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")

    p_status = sub.add_parser("status", help="Show knowledge base statistics")
    add_common_flags(p_status)

    p_serve = sub.add_parser("serve", help="Run MCP server")
    add_common_flags(p_serve)
    p_serve.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8181)

    p_ui = sub.add_parser("ui", help="Run local zero-CDN Web Console")
    add_common_flags(p_ui)
    p_ui.add_argument("--host", default=None, help="Bind host (default from config: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=None, help="Bind port (default from config: 8182)")
    p_ui.add_argument("--open", action="store_true", help="Open Web Console in default browser")

    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(kb_root=args.kb_root, config_path=args.config)

    if args.command == "serve":
        mcp = create_mcp_server(config=cfg, host=args.host, port=args.port)
        mcp.run(transport=args.transport)
        return 0

    if args.command == "ui":
        from opencode_kb.web import run_web_console

        run_web_console(cfg, host=args.host, port=args.port, open_browser=args.open)
        return 0

    service = KnowledgeBaseService(cfg)

    if args.command == "init":
        _print_json(service.init_workspace())
        return 0

    if args.command == "ingest":
        res = service.ingest_path(
            target_path=args.path,
            force=args.force,
            use_llm=not args.no_llm,
        )
        _print_json(res)
        return 0 if res["failed"] == 0 else 1

    if args.command == "search":
        res = service.search(
            query=args.query,
            extra_terms=args.extra or None,
            topic=args.topic,
            tag=args.tag,
            only_notes=args.notes_only,
            top_k=args.top_k,
            rerank=not args.no_rerank,
        )
        _print_json(res)
        return 0

    if args.command == "read":
        res = service.read_doc(
            doc_id=args.doc_id,
            section=args.section,
            max_chars=args.max_chars,
        )
        _print_json(res)
        return 0 if res.get("found") else 1

    if args.command == "save-note":
        if args.file:
            body = read_text_smart(Path(args.file))
        elif args.content is not None:
            body = args.content
        else:
            parser.error("save-note requires --content or --file")
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        res = service.save_note(
            title=args.title,
            content=body,
            topic=args.topic,
            tags=tags,
            use_llm=not args.no_llm,
            mode="append" if args.append else "overwrite",
        )
        _print_json(res)
        return 0

    if args.command == "wiki":
        print(service.browse_wiki(topic=args.topic, max_chars=args.max_chars))
        return 0

    if args.command == "list":
        _print_json(
            service.list_docs(
                topic=args.topic,
                tag=args.tag,
                only_notes=args.notes_only,
                limit=args.limit,
            )
        )
        return 0

    if args.command == "tags":
        _print_json(service.list_tags())
        return 0

    if args.command == "delete":
        res = service.delete_doc(doc_id=args.doc_id, delete_files=args.delete_files)
        _print_json(res)
        return 0 if res.get("deleted") else 1

    if args.command == "prune":
        _print_json(service.prune_missing())
        return 0

    if args.command == "clear-failures":
        _print_json(service.clear_failures())
        return 0

    if args.command == "add-term":
        _print_json(service.add_custom_terms(args.terms))
        return 0

    if args.command == "doctor":
        _print_json(service.doctor(check_llm=args.check_llm))
        return 0

    if args.command == "rebuild":
        _print_json(service.rebuild_index(use_llm=args.use_llm))
        return 0

    if args.command == "update-doc":
        parsed_tags = (
            [t.strip() for t in args.tags.replace("，", ",").split(",") if t.strip()]
            if args.tags is not None
            else None
        )
        res = service.update_doc_metadata(
            doc_id=args.doc_id,
            topic=args.topic,
            tags=parsed_tags,
            summary=args.summary,
            title=args.title,
        )
        _print_json(res)
        return 0 if res.get("updated") else 1

    if args.command == "enrich":
        res = service.enrich_docs(only_fallback=not args.all, limit=args.limit)
        _print_json(res)
        return 0 if res.get("failed", 0) == 0 else 1

    if args.command == "lint":
        res = service.lint_kb(with_llm=args.with_llm)
        _print_json(res)
        return 0 if res.get("ok") else 1

    if args.command == "init-opencode":
        _print_json(service.init_opencode_config(project_dir=args.project_dir, force=args.force))
        return 0

    if args.command == "watch":
        _print_json(
            service.watch_raw(
                interval=args.interval,
                use_llm=not args.no_llm,
                once=args.once,
            )
        )
        return 0

    if args.command == "status":
        _print_json(service.status())
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
