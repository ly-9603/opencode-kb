"""End-to-end ingestion, upload, read-write note loop, lifecycle management, and diagnostics."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import platform
import re
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from opencode_kb.chunker import chunk_markdown
from opencode_kb.config import (
    KBConfig,
    atomic_write_bytes,
    atomic_write_text,
    safe_slug,
    to_posix_rel,
)
from opencode_kb.llm_client import DocumentEnrichment, LLMClient
from opencode_kb.parsers import SUPPORTED_EXTENSIONS, parse_file, read_text_smart, split_frontmatter
from opencode_kb.search import HybridSearcher
from opencode_kb.storage import KBStorage, utc_now_iso
from opencode_kb.tokenizer import HybridTokenizer
from opencode_kb.wiki import WikiManager

logger = logging.getLogger(__name__)

_SKIP_DIR_NAMES = frozenset({".kb", ".git", "__pycache__", "node_modules", ".venv", "venv", "wiki", "assets"})
_SKIP_ROOT_FILES = frozenset({"kb_config.yaml", "kb_config.yml", "opencode.json"})
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
_MD_ASSET_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def _coerce_str_list(value: Any) -> list[str]:
    """Normalize YAML/LLM tag or synonym fields from string or sequence into a deduplicated list."""
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,，;；]+", value)
        raw_items = [p.strip() for p in parts]
    elif isinstance(value, (list, tuple, set)):
        raw_items = [str(item).strip() for item in value]
    else:
        raw_items = [str(value).strip()]

    result: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


class UploadTooLargeError(ValueError):
    """Raised when an uploaded file exceeds web.max_upload_mb."""


class KnowledgeBaseService:
    """High-level facade coordinating parsing, enrichment, indexing, wiki, and search."""

    def __init__(self, config: KBConfig, llm: LLMClient | None = None) -> None:
        self.config = config
        self.llm = llm or LLMClient(config)
        self.storage = KBStorage(config.db_path)
        self.tokenizer = HybridTokenizer(custom_dict_path=config.custom_dict_path)
        self.searcher = HybridSearcher(
            storage=self.storage,
            tokenizer=self.tokenizer,
            config=config,
            llm=self.llm,
        )
        self.wiki = WikiManager(wiki_dir=config.wiki_dir, storage=self.storage)
        self._write_lock = threading.RLock()

    def init_workspace(self) -> dict[str, Any]:
        """Create workspace directory structure, sanitized config, custom dict, DB, and Wiki."""
        with self._write_lock:
            for d in (
                self.config.kb_root,
                self.config.raw_dir,
                self.config.docs_dir,
                self.config.assets_dir,
                self.config.notes_dir,
                self.config.wiki_dir,
                self.config.meta_dir,
            ):
                d.mkdir(parents=True, exist_ok=True)

            if not self.config.custom_dict_path.is_file():
                atomic_write_text(
                    self.config.custom_dict_path,
                    "# 每行一个内网专有名词或技术缩写（用于中文分词与词库增强）\n"
                    "DeepSeek\n"
                    "OpenCode\n"
                    "FastMCP\n"
                    "Kubernetes\n"
                    "PostgreSQL\n",
                )
                self.tokenizer.load_custom_dict(self.config.custom_dict_path)

            if not self.config.config_file_path.is_file():
                cfg_dump = self.config.model_dump(mode="json")
                cfg_dump.pop("kb_root", None)
                if isinstance(cfg_dump.get("llm"), dict):
                    cfg_dump["llm"]["api_key"] = ""
                if isinstance(cfg_dump.get("embedding"), dict):
                    cfg_dump["embedding"]["api_key"] = ""
                atomic_write_text(
                    self.config.config_file_path,
                    yaml.safe_dump(cfg_dump, allow_unicode=True, sort_keys=False),
                )

            self.storage.ensure_schema()
            if not (self.config.wiki_dir / "INDEX.md").is_file():
                self.wiki.refresh_all()

            return {
                "kb_root": str(self.config.kb_root),
                "raw_dir": str(self.config.raw_dir),
                "docs_dir": str(self.config.docs_dir),
                "notes_dir": str(self.config.notes_dir),
                "wiki_index": str(self.config.wiki_dir / "INDEX.md"),
                "db_path": str(self.config.db_path),
            }

    @staticmethod
    def _compute_sha256(file_path: Path) -> str:
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    def _deterministic_doc_id(self, file_path: Path) -> str:
        rel = to_posix_rel(file_path, self.config.kb_root)
        short = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]
        return f"{safe_slug(file_path.stem, max_len=50)}-{short}"

    @staticmethod
    def _write_canonical_markdown(dest_path: Path, frontmatter: dict[str, Any], body: str) -> None:
        yaml_text = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
        content = f"---\n{yaml_text}\n---\n\n{body.strip()}\n"
        atomic_write_text(dest_path, content)

    def _index_canonical_document(
        self,
        *,
        doc_id: str,
        source_path: str | None,
        md_rel_path: str,
        source_type: str,
        content_hash: str,
        enrichment: DocumentEnrichment,
        body_markdown: str,
        page_count: int,
        assets: list[str],
        is_note: bool,
        created_at: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        synonyms_text = ", ".join(enrichment.synonyms)
        questions_text = " | ".join(enrichment.hypothetical_questions)
        tags_text = " ".join(enrichment.tags)

        chunks = chunk_markdown(
            body_markdown,
            max_chars=self.config.chunking.max_chars,
            overlap_chars=self.config.chunking.overlap_chars,
        )
        if not chunks:
            chunks = chunk_markdown(
                f"# {enrichment.title}\n\n{enrichment.summary or enrichment.title}",
                max_chars=self.config.chunking.max_chars,
                overlap_chars=self.config.chunking.overlap_chars,
            )

        chunk_rows = [
            {
                "chunk_index": ch.chunk_index,
                "section_path": ch.section_path,
                "page_num": ch.page_num,
                "content": ch.content,
                "section_tok": self.tokenizer.tokenize_for_index(ch.section_path),
                "content_tok": self.tokenizer.tokenize_for_index(
                    f"{enrichment.title} {ch.section_path}\n{ch.content}"
                ),
            }
            for ch in chunks
        ]

        doc_tokens = {
            "title_tok": self.tokenizer.tokenize_for_index(enrichment.title),
            "tags_tok": self.tokenizer.tokenize_for_index(tags_text),
            "summary_tok": self.tokenizer.tokenize_for_index(enrichment.summary),
            "synonyms_tok": self.tokenizer.tokenize_for_index(synonyms_text),
            "questions_tok": self.tokenizer.tokenize_for_index(questions_text),
        }

        doc_record = {
            "doc_id": doc_id,
            "source_path": source_path,
            "md_path": md_rel_path,
            "source_type": source_type,
            "content_hash": content_hash,
            "title": enrichment.title,
            "topic": enrichment.topic,
            "tags": enrichment.tags,
            "summary": enrichment.summary,
            "synonyms": synonyms_text,
            "hypothetical_questions": questions_text,
            "word_count": len(body_markdown),
            "page_count": page_count,
            "assets": assets,
            "is_note": is_note,
            "created_at": created_at,
            "updated_at": updated_at,
        }
        chunk_ids = self.storage.upsert_document(doc_record, chunk_rows, doc_tokens)

        if self.llm.is_embedding_available() and chunk_ids:
            texts = [f"[{enrichment.title} > {c['section_path']}]\n{c['content']}" for c in chunk_rows]
            vecs: list[list[float]] = []
            batch_size = 32
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                batch_vecs = self.llm.embed_texts(batch)
                if len(batch_vecs) != len(batch):
                    vecs = []
                    break
                vecs.extend(batch_vecs)
            if len(vecs) == len(chunk_ids):
                self.storage.upsert_chunk_vectors(
                    doc_id=doc_id,
                    model=self.config.embedding.model.strip(),
                    rows=list(zip(chunk_ids, vecs)),
                )

    def _collect_files(self, target: Path) -> list[Path]:
        resolved_target = target.resolve()
        if target.is_file():
            if resolved_target == self.config.config_file_path.resolve():
                return []
            return [target] if target.suffix.lower() in SUPPORTED_EXTENSIONS else []
        if not target.is_dir():
            raise FileNotFoundError(f"找不到目标路径：{target}")

        is_kb_root = resolved_target == self.config.kb_root.resolve()
        skip_dirs = _SKIP_DIR_NAMES | ({"docs", "notes"} if is_kb_root else set())
        cfg_resolved = self.config.config_file_path.resolve()

        collected: list[Path] = []
        for item in sorted(target.rglob("*")):
            if not item.is_file():
                continue
            if item.resolve() == cfg_resolved:
                continue
            rel_parts = item.relative_to(target).parts
            if is_kb_root and len(rel_parts) == 1 and item.name.lower() in _SKIP_ROOT_FILES:
                continue
            if any(part in skip_dirs or part.startswith(".") for part in rel_parts[:-1]):
                continue
            if item.suffix.lower() in SUPPORTED_EXTENSIONS:
                collected.append(item)
        return collected

    def _resolve_target_path(self, target_path: str | Path | None) -> Path:
        if target_path is None or str(target_path).strip() == "":
            return self.config.raw_dir
        raw_p = Path(target_path).expanduser()
        if raw_p.is_absolute():
            return raw_p
        kb_rel = (self.config.kb_root / raw_p).resolve()
        if kb_rel.exists():
            return kb_rel
        return raw_p.resolve()

    def _is_under_dir(self, path: Path, parent: Path) -> bool:
        try:
            path.resolve().relative_to(parent.resolve())
            return True
        except ValueError:
            return False

    def is_ingest_path_allowed_for_web(self, target_path: str | Path | None) -> tuple[bool, Path]:
        """Check whether Web POST /api/ingest may access target_path."""
        resolved = self._resolve_target_path(target_path)
        allowed_roots = [self.config.kb_root]
        for entry in self.config.web.allowed_ingest_roots:
            raw_entry = str(entry).strip()
            if raw_entry:
                allowed_roots.append(Path(raw_entry).expanduser())
        for root in allowed_roots:
            if self._is_under_dir(resolved, root):
                return True, resolved
        return False, resolved

    def resolve_asset_path(self, rel_path: str) -> Path | None:
        """Safely resolve an extracted asset image path inside docs/assets/."""
        norm = rel_path.replace("\\", "/").strip().lstrip("/")
        for prefix in ("docs/assets/", "assets/"):
            if norm.startswith(prefix):
                norm = norm[len(prefix) :]
                break
        if not norm:
            return None
        candidate = (self.config.assets_dir / norm).resolve()
        if not self._is_under_dir(candidate, self.config.assets_dir):
            return None
        if not candidate.is_file():
            return None
        return candidate

    def upload_and_ingest(
        self,
        filename: str,
        data: bytes,
        force: bool = False,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Save an uploaded file safely into raw/ and run incremental ingestion."""
        clean_name = Path(filename.strip()).name
        if not clean_name:
            raise ValueError("文件名不能为空，请选择需要入库的文件。")
        if not data:
            raise ValueError("上传的文件内容为空。")

        max_bytes = self.config.web.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise UploadTooLargeError(
                f"文件体积超出上限（最大允许 {self.config.web.max_upload_mb} MB）。"
            )

        ext = Path(clean_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"暂不支持 {ext or '无后缀'} 文件。目前支持 PDF、Word、PPT、Excel、Markdown 及常见代码/文本文件。"
            )

        with self._write_lock:
            self.init_workspace()
            data_hash = hashlib.sha256(data).hexdigest()
            stem = safe_slug(Path(clean_name).stem, max_len=70)
            dest = self.config.raw_dir / f"{stem}{ext}"
            if dest.exists() and not force and self._compute_sha256(dest) != data_hash:
                dest = self.config.raw_dir / f"{stem}-{data_hash[:8]}{ext}"
            atomic_write_bytes(dest, data)
            result = self.ingest_path(target_path=dest, force=force, use_llm=use_llm)
            result["saved_raw_path"] = to_posix_rel(dest, self.config.kb_root)
            return result

    def ingest_path(
        self,
        target_path: str | Path | None = None,
        force: bool = False,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Incrementally parse, enrich, index, optimize, and refresh Wiki for a file or directory."""
        with self._write_lock:
            self.init_workspace()
            self.tokenizer.reload_if_changed()
            resolved = self._resolve_target_path(target_path)
            files = self._collect_files(resolved)

            ingested_ids: list[str] = []
            skipped_count = 0
            errors: list[dict[str, str]] = []

            with self.storage.batch_transaction():
                for file_path in files:
                    source_rel = to_posix_rel(file_path, self.config.kb_root)
                    try:
                        file_hash = self._compute_sha256(file_path)
                        existing = self.storage.get_doc_by_source_path(source_rel)
                        if existing is not None and existing["content_hash"] == file_hash and not force:
                            skipped_count += 1
                            continue

                        is_already_canonical = self._is_under_dir(
                            file_path, self.config.docs_dir
                        ) or self._is_under_dir(file_path, self.config.notes_dir)
                        is_note = self._is_under_dir(file_path, self.config.notes_dir)

                        doc_id = (
                            existing["doc_id"]
                            if existing is not None
                            else self._deterministic_doc_id(file_path)
                        )
                        llm_for_parse = self.llm if use_llm else None
                        parsed = parse_file(
                            file_path=file_path,
                            doc_id=doc_id,
                            assets_root=self.config.assets_dir,
                            config=self.config,
                            llm=llm_for_parse,
                        )

                        fm = parsed.existing_frontmatter
                        if fm.get("doc_id") and is_already_canonical:
                            doc_id = str(fm["doc_id"])

                        doc_assets_dir = self.config.assets_dir / doc_id
                        if doc_assets_dir.is_dir() and self._is_under_dir(
                            doc_assets_dir, self.config.assets_dir
                        ):
                            expected_assets = {
                                (self.config.kb_root / a).resolve()
                                for a in parsed.assets
                                if str(a).strip()
                            }
                            for asset_file in list(doc_assets_dir.rglob("*")):
                                if asset_file.is_file() and asset_file.resolve() not in expected_assets:
                                    try:
                                        asset_file.unlink()
                                    except OSError:
                                        pass

                        default_topic = str(fm.get("topic") or "未分类").strip() or "未分类"
                        default_tags = _coerce_str_list(fm.get("tags"))

                        has_prebuilt_enrichment = bool(fm.get("summary")) and (
                            bool(fm.get("synonyms")) or bool(fm.get("hypothetical_questions"))
                        )
                        if has_prebuilt_enrichment and not force:
                            enrichment = DocumentEnrichment(
                                title=parsed.title,
                                topic=default_topic,
                                tags=default_tags,
                                summary=str(fm.get("summary") or ""),
                                synonyms=_coerce_str_list(fm.get("synonyms")),
                                hypothetical_questions=_coerce_str_list(
                                    fm.get("hypothetical_questions")
                                ),
                            )
                        elif use_llm and self.config.llm.enable_enrichment and self.llm.is_available():
                            existing_topics = [str(t["topic"]) for t in self.storage.list_topics()]
                            enrichment = self.llm.enrich_document(
                                title=parsed.title,
                                content=parsed.markdown,
                                existing_topics=existing_topics,
                                default_topic=default_topic,
                                default_tags=default_tags,
                            )
                            if fm.get("title"):
                                enrichment.title = str(fm["title"]).strip()
                            if fm.get("topic"):
                                enrichment.topic = default_topic
                            if default_tags:
                                enrichment.tags = list(dict.fromkeys([*default_tags, *enrichment.tags]))
                        else:
                            enrichment = LLMClient.fallback_enrichment(
                                title=parsed.title,
                                content=parsed.markdown,
                                default_topic=default_topic,
                                default_tags=default_tags,
                            )

                        now = utc_now_iso()
                        if is_already_canonical and file_path.suffix.lower() in {".md", ".markdown"}:
                            md_path = file_path
                            md_rel_path = to_posix_rel(md_path, self.config.kb_root)
                        else:
                            topic_slug = safe_slug(enrichment.topic, max_len=60)
                            md_path = self.config.docs_dir / topic_slug / f"{doc_id}.md"
                            md_rel_path = to_posix_rel(md_path, self.config.kb_root)

                            if existing is not None and existing["md_path"] != md_rel_path:
                                old_md = self.config.kb_root / existing["md_path"]
                                if old_md.is_file() and self._is_under_dir(old_md, self.config.docs_dir):
                                    try:
                                        old_md.unlink()
                                    except OSError:
                                        pass

                            frontmatter = {
                                "doc_id": doc_id,
                                "title": enrichment.title,
                                "topic": enrichment.topic,
                                "tags": enrichment.tags,
                                "summary": enrichment.summary,
                                "synonyms": enrichment.synonyms,
                                "hypothetical_questions": enrichment.hypothetical_questions,
                                "source_path": source_rel,
                                "source_type": parsed.source_type,
                                "content_hash": file_hash,
                                "page_count": parsed.page_count,
                                "assets": parsed.assets,
                                "is_note": False,
                                "updated_at": now,
                            }
                            self._write_canonical_markdown(md_path, frontmatter, parsed.markdown)

                        effective_source_path = (
                            str(fm.get("source_path") or source_rel).strip() or source_rel
                            if (is_already_canonical and fm)
                            else source_rel
                        )
                        effective_source_type = (
                            str(fm.get("source_type") or parsed.source_type).strip() or parsed.source_type
                            if (is_already_canonical and fm)
                            else parsed.source_type
                        )
                        effective_page_count = (
                            int(fm.get("page_count") or parsed.page_count)
                            if (is_already_canonical and fm)
                            else parsed.page_count
                        )
                        effective_is_note = (
                            bool(fm.get("is_note", is_note))
                            if (is_already_canonical and fm)
                            else is_note
                        )

                        self._index_canonical_document(
                            doc_id=doc_id,
                            source_path=effective_source_path,
                            md_rel_path=md_rel_path,
                            source_type=effective_source_type,
                            content_hash=file_hash,
                            enrichment=enrichment,
                            body_markdown=parsed.markdown,
                            page_count=effective_page_count,
                            assets=parsed.assets,
                            is_note=effective_is_note,
                            created_at=(
                                str(fm["created_at"])
                                if (is_already_canonical and fm.get("created_at"))
                                else None
                            ),
                            updated_at=now,
                        )
                        ingested_ids.append(doc_id)
                    except Exception as exc:
                        logger.exception("Failed ingesting %s", file_path)
                        self.storage.record_failure(source_rel, str(exc))
                        errors.append({"source_path": source_rel, "error": str(exc)})

            if ingested_ids:
                self.storage.optimize()
                self.wiki.refresh_all()
            elif not (self.config.wiki_dir / "INDEX.md").is_file():
                self.wiki.refresh_all()

            return {
                "target": str(resolved),
                "scanned": len(files),
                "ingested": len(ingested_ids),
                "skipped": skipped_count,
                "failed": len(errors),
                "ingested_doc_ids": ingested_ids,
                "errors": errors,
            }

    def save_note(
        self,
        title: str,
        content: str,
        topic: str | None = None,
        tags: list[str] | None = None,
        use_llm: bool = True,
        mode: str = "overwrite",
    ) -> dict[str, Any]:
        """Save, overwrite, or append an experience note, index it, and refresh the Wiki."""
        if mode not in {"overwrite", "append"}:
            raise ValueError("写入模式仅支持覆盖（overwrite）或追加（append）。")

        with self._write_lock:
            self.init_workspace()
            self.tokenizer.reload_if_changed()
            clean_title = title.strip()
            if not clean_title:
                raise ValueError("笔记标题不能为空。")
            if not content.strip():
                raise ValueError("笔记正文不能为空。")
            clean_tags = [t.strip() for t in (tags or []) if t.strip()]

            base_doc_id = f"note-{safe_slug(clean_title, max_len=60)}"
            existing_by_title = self.storage.find_doc_flexible(clean_title, allow_fuzzy=False)
            if (
                existing_by_title is not None
                and existing_by_title.get("is_note")
                and str(existing_by_title.get("title") or "").strip() == clean_title
            ):
                doc_id = str(existing_by_title["doc_id"])
                existing = existing_by_title
            else:
                candidate_doc = self.storage.get_doc(base_doc_id)
                if (
                    candidate_doc is None
                    or str(candidate_doc.get("title") or "").strip() == clean_title
                ):
                    doc_id = base_doc_id
                    existing = candidate_doc
                else:
                    disambig = hashlib.sha256(clean_title.encode("utf-8")).hexdigest()[:6]
                    doc_id = f"{base_doc_id[:72]}-{disambig}"
                    existing = self.storage.get_doc(doc_id)
            raw_topic = (topic or "").strip()
            if raw_topic:
                clean_topic = raw_topic
            elif mode == "append" and existing is not None:
                clean_topic = str(existing.get("topic") or "").strip() or "经验沉淀"
            else:
                clean_topic = "经验沉淀"
            now = utc_now_iso()

            body = content.strip()
            merged_tags = list(clean_tags)
            if mode == "append" and existing is not None:
                old_path = self.config.kb_root / existing["md_path"]
                if old_path.is_file():
                    _, existing_body = split_frontmatter(read_text_smart(old_path))
                    existing_body = existing_body.strip()
                    if existing_body:
                        body = f"{existing_body}\n\n---\n\n### 追加记录 ({now})\n\n{body}"
                merged_tags = list(dict.fromkeys([*(existing.get("tags") or []), *clean_tags]))

            if use_llm and self.config.llm.enable_enrichment and self.llm.is_available():
                existing_topics = [str(t["topic"]) for t in self.storage.list_topics()]
                enrichment = self.llm.enrich_document(
                    title=clean_title,
                    content=body,
                    existing_topics=existing_topics,
                    default_topic=clean_topic,
                    default_tags=merged_tags,
                )
                enrichment.title = clean_title
                enrichment.topic = clean_topic
                enrichment.tags = list(dict.fromkeys([*merged_tags, *enrichment.tags]))
            else:
                enrichment = LLMClient.fallback_enrichment(
                    title=clean_title,
                    content=body,
                    default_topic=clean_topic,
                    default_tags=merged_tags,
                )

            topic_slug = safe_slug(clean_topic, max_len=60)
            note_path = self.config.notes_dir / topic_slug / f"{doc_id}.md"
            note_rel_path = to_posix_rel(note_path, self.config.kb_root)

            if existing is not None and existing["md_path"] != note_rel_path:
                old_note = self.config.kb_root / existing["md_path"]
                if old_note.is_file() and self._is_under_dir(old_note, self.config.notes_dir):
                    try:
                        old_note.unlink()
                    except OSError:
                        pass

            created_at = existing["created_at"] if existing is not None else now
            content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()

            frontmatter = {
                "doc_id": doc_id,
                "title": enrichment.title,
                "topic": enrichment.topic,
                "tags": enrichment.tags,
                "summary": enrichment.summary,
                "synonyms": enrichment.synonyms,
                "hypothetical_questions": enrichment.hypothetical_questions,
                "source_path": note_rel_path,
                "source_type": "note",
                "content_hash": content_hash,
                "page_count": 1,
                "assets": [],
                "is_note": True,
                "created_at": created_at,
                "updated_at": now,
            }
            self._write_canonical_markdown(note_path, frontmatter, body)

            self._index_canonical_document(
                doc_id=doc_id,
                source_path=note_rel_path,
                md_rel_path=note_rel_path,
                source_type="note",
                content_hash=content_hash,
                enrichment=enrichment,
                body_markdown=body,
                page_count=1,
                assets=[],
                is_note=True,
                created_at=created_at,
                updated_at=now,
            )
            self.wiki.refresh_all()

            return {
                "doc_id": doc_id,
                "title": enrichment.title,
                "topic": enrichment.topic,
                "tags": enrichment.tags,
                "md_path": note_rel_path,
                "summary": enrichment.summary,
                "mode": mode,
                "updated_at": now,
            }

    @staticmethod
    def _scan_headings(lines: list[str]) -> list[tuple[int, int, str, str]]:
        in_fence = False
        fence_char = ""
        fence_len = 0
        heading_stack: list[tuple[int, str]] = []
        headings_meta: list[tuple[int, int, str, str]] = []

        for idx, line in enumerate(lines):
            if not in_fence:
                fm = _FENCE_OPEN_RE.match(line)
                if fm:
                    in_fence = True
                    fence_char = fm.group(1)[0]
                    fence_len = len(fm.group(1))
                    continue
            else:
                cm = _FENCE_CLOSE_RE.match(line)
                if cm and cm.group(1)[0] == fence_char and len(cm.group(1)) >= fence_len:
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
                continue

            hm = _HEADING_LINE_RE.match(line)
            if hm:
                level = len(hm.group(1))
                text = hm.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                path = " > ".join(item[1] for item in heading_stack)
                headings_meta.append((idx, level, text, path))

        return headings_meta

    @classmethod
    def _extract_section(cls, body: str, section_query: str) -> tuple[str | None, list[str]]:
        lines = body.splitlines()
        headings_meta = cls._scan_headings(lines)
        available = [item[3] for item in headings_meta]
        needle = section_query.strip().lower()
        match_item: tuple[int, int, str, str] | None = None

        for item in headings_meta:
            if item[2].lower() == needle or item[3].lower() == needle:
                match_item = item
                break
        if match_item is None:
            for item in headings_meta:
                if needle in item[3].lower():
                    match_item = item
                    break

        if match_item is None:
            return None, available

        start_idx, start_level, _, _ = match_item
        end_idx = len(lines)
        for next_idx, next_level, _, _ in headings_meta:
            if next_idx > start_idx and next_level <= start_level:
                end_idx = next_idx
                break

        return "\n".join(lines[start_idx:end_idx]).strip(), available

    def read_doc(
        self,
        doc_id: str,
        section: str | None = None,
        max_chars: int = 30000,
    ) -> dict[str, Any]:
        """Read full canonical Markdown or a specific heading section for a document."""
        doc = self.storage.find_doc_flexible(doc_id)
        if doc is None:
            return {"found": False, "error": f"找不到编号或标题为“{doc_id}”的文档或笔记。"}

        md_file = self.config.kb_root / doc["md_path"]
        if not md_file.is_file():
            return {
                "found": False,
                "error": f"索引中存在记录，但磁盘上已找不到对应文件（{doc['md_path']}）。建议执行一次失效记录清理。",
            }

        raw_md = read_text_smart(md_file)
        _, body = split_frontmatter(raw_md)

        selected_text = body.strip()
        available_sections = [item[3] for item in self._scan_headings(body.splitlines())]
        section_found = True

        if section and section.strip():
            extracted, available_sections = self._extract_section(body, section)
            if extracted is None:
                section_found = False
                selected_text = ""
            else:
                selected_text = extracted

        truncated = False
        if max_chars > 0 and len(selected_text) > max_chars:
            selected_text = (
                selected_text[:max_chars].rstrip()
                + "\n\n...*(已达到单次读取长度上限，建议选择具体章节分段阅读)*"
            )
            truncated = True

        result: dict[str, Any] = {
            "found": True,
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "topic": doc["topic"],
            "tags": doc["tags"],
            "is_note": doc["is_note"],
            "source_type": doc["source_type"],
            "md_path": doc["md_path"],
            "source_path": doc["source_path"],
            "updated_at": doc["updated_at"],
            "assets": list(doc["assets"]),
            "asset_paths": [str(self.config.kb_root / a) for a in doc["assets"]],
            "section": section,
            "section_found": section_found,
            "available_sections": available_sections,
            "truncated": truncated,
            "content": selected_text,
        }
        if not section_found:
            result["hint"] = "未找到指定章节，请从 available_sections 中选择精确章节名称。"
        return result

    def search(
        self,
        query: str,
        extra_terms: list[str] | None = None,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        top_k: int | None = None,
        rerank: bool = True,
    ) -> dict[str, Any]:
        """Execute hybrid retrieval and return structured candidate hits."""
        hits, auto_expanded = self.searcher.search_detailed(
            query=query,
            extra_terms=extra_terms,
            topic=topic,
            tag=tag,
            only_notes=only_notes,
            top_k=top_k,
            rerank=rerank,
        )
        return {
            "query": query,
            "extra_terms": extra_terms or [],
            "auto_expanded_terms": auto_expanded,
            "topic": topic,
            "tag": tag,
            "only_notes": only_notes,
            "total_hits": len(hits),
            "hits": hits,
        }

    def browse_wiki(self, topic: str | None = None, max_chars: int | None = None) -> str:
        """Read global INDEX.md, TAGS.md, or a specific topic Wiki page."""
        limit = self.config.search.wiki_max_chars if max_chars is None else max_chars
        return self.wiki.read_wiki(topic=topic, max_chars=limit)

    def list_docs(
        self,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List compact document/note metadata matching optional filters."""
        rows = self.storage.list_docs(topic=topic, tag=tag, only_notes=only_notes, limit=limit)
        items = [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "topic": r["topic"],
                "tags": r["tags"],
                "is_note": r["is_note"],
                "source_type": r["source_type"],
                "md_path": r["md_path"],
                "updated_at": r["updated_at"],
                "summary": r["summary"],
            }
            for r in rows
        ]
        return {"total": len(items), "items": items}

    def list_tags(self) -> dict[str, Any]:
        """List all indexed tags with document counts."""
        tags = self.storage.list_tags()
        return {"total": len(tags), "tags": tags}

    def clear_failures(self) -> dict[str, Any]:
        """Clear recorded ingestion failure log entries."""
        with self._write_lock:
            cleared = self.storage.clear_failures()
            return {"cleared": cleared}

    def delete_doc(self, doc_id: str, delete_files: bool = False) -> dict[str, Any]:
        """Delete a document or note from SQLite and optionally remove managed files."""
        with self._write_lock:
            doc = self.storage.find_doc_flexible(doc_id, allow_fuzzy=False)
            if doc is None:
                return {"deleted": False, "error": f"找不到要删除的条目：{doc_id}"}

            resolved_id = str(doc["doc_id"])
            self.storage.delete_document(resolved_id)

            deleted_files: list[str] = []
            if delete_files:
                md_path = self.config.kb_root / doc["md_path"]
                if md_path.is_file() and (
                    self._is_under_dir(md_path, self.config.docs_dir)
                    or self._is_under_dir(md_path, self.config.notes_dir)
                ):
                    try:
                        md_path.unlink()
                        deleted_files.append(doc["md_path"])
                    except OSError:
                        pass

                doc_assets = self.config.assets_dir / resolved_id
                if doc_assets.is_dir() and self._is_under_dir(doc_assets, self.config.assets_dir):
                    shutil.rmtree(doc_assets, ignore_errors=True)
                    deleted_files.append(to_posix_rel(doc_assets, self.config.kb_root))

            self.wiki.refresh_all()
            return {
                "deleted": True,
                "doc_id": resolved_id,
                "title": doc["title"],
                "deleted_files": deleted_files,
            }

    def prune_missing(self) -> dict[str, Any]:
        """Remove stale index records and orphaned asset directories."""
        with self._write_lock:
            docs = self.storage.list_docs()
            pruned_docs: list[str] = []

            for doc in docs:
                md_exists = (self.config.kb_root / doc["md_path"]).is_file()
                src_rel = str(doc.get("source_path") or "")
                raw_missing = src_rel.startswith("raw/") and not (self.config.kb_root / src_rel).is_file()
                if not md_exists or raw_missing:
                    doc_id = str(doc["doc_id"])
                    self.storage.delete_document(doc_id)
                    if raw_missing and md_exists:
                        md_file = self.config.kb_root / doc["md_path"]
                        if self._is_under_dir(md_file, self.config.docs_dir):
                            try:
                                md_file.unlink()
                            except OSError:
                                pass
                    pruned_docs.append(doc_id)

            active_ids = {str(d["doc_id"]) for d in self.storage.list_docs()}
            pruned_assets: list[str] = []
            if self.config.assets_dir.is_dir():
                for child in sorted(self.config.assets_dir.iterdir()):
                    if child.is_dir() and child.name not in active_ids:
                        shutil.rmtree(child, ignore_errors=True)
                        pruned_assets.append(child.name)

            if pruned_docs or pruned_assets:
                self.storage.optimize()
                self.wiki.refresh_all()

            return {
                "pruned_docs": pruned_docs,
                "pruned_asset_dirs": pruned_assets,
            }

    def add_custom_terms(self, terms: list[str]) -> dict[str, Any]:
        """Add intranet domain terms to .kb/custom_dict.txt and reload tokenizer."""
        with self._write_lock:
            self.init_workspace()
            added = self.tokenizer.add_terms(terms)
            return {
                "added": added,
                "added_count": len(added),
                "custom_dict_path": str(self.config.custom_dict_path),
            }

    def _cleanup_empty_dir(self, directory: Path, stop_root: Path) -> None:
        if directory.resolve() == stop_root.resolve():
            return
        if self._is_under_dir(directory, stop_root) and directory.is_dir():
            try:
                if not any(directory.iterdir()):
                    directory.rmdir()
            except OSError:
                pass

    def update_doc_metadata(
        self,
        doc_id: str,
        *,
        topic: str | None = None,
        tags: list[str] | None = None,
        summary: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Update topic, tags, summary, or title for an indexed document or note."""
        with self._write_lock:
            doc = self.storage.find_doc_flexible(doc_id, allow_fuzzy=False)
            if doc is None:
                return {"updated": False, "error": f"找不到条目：{doc_id}"}

            resolved_id = str(doc["doc_id"])
            old_md_rel = str(doc["md_path"])
            old_md_path = self.config.kb_root / old_md_rel
            if not old_md_path.is_file():
                return {
                    "updated": False,
                    "error": f"索引存在但规范 Markdown 文件不存在：{old_md_rel}",
                }

            raw_md = read_text_smart(old_md_path)
            fm, body = split_frontmatter(raw_md)
            is_note = bool(doc["is_note"])

            new_title = str(title).strip() if (title is not None and str(title).strip()) else str(doc["title"])
            new_topic = str(topic).strip() if (topic is not None and str(topic).strip()) else str(doc["topic"])
            new_tags = _coerce_str_list(tags) if tags is not None else _coerce_str_list(doc.get("tags"))
            new_summary = str(summary).strip() if summary is not None else str(doc.get("summary") or "")
            synonyms = _coerce_str_list(fm.get("synonyms")) or _coerce_str_list(doc.get("synonyms"))
            questions = _coerce_str_list(fm.get("hypothetical_questions")) or (
                [q.strip() for q in str(doc.get("hypothetical_questions") or "").split("|") if q.strip()]
            )

            base_dir = self.config.notes_dir if is_note else self.config.docs_dir
            topic_slug = safe_slug(new_topic, max_len=60)
            target_md_path = base_dir / topic_slug / old_md_path.name
            new_md_rel = to_posix_rel(target_md_path, self.config.kb_root)
            now = utc_now_iso()

            updated_fm = dict(fm)
            updated_fm.update(
                {
                    "doc_id": resolved_id,
                    "title": new_title,
                    "topic": new_topic,
                    "tags": new_tags,
                    "summary": new_summary,
                    "synonyms": synonyms,
                    "hypothetical_questions": questions,
                    "source_path": new_md_rel if is_note else str(doc.get("source_path") or fm.get("source_path") or old_md_rel),
                    "source_type": str(doc.get("source_type") or fm.get("source_type") or ("note" if is_note else "markdown")),
                    "content_hash": str(doc.get("content_hash") or fm.get("content_hash") or ""),
                    "page_count": int(doc.get("page_count") or fm.get("page_count") or 1),
                    "assets": list(doc.get("assets") or _coerce_str_list(fm.get("assets"))),
                    "is_note": is_note,
                    "created_at": str(doc.get("created_at") or fm.get("created_at") or now),
                    "updated_at": now,
                }
            )
            self._write_canonical_markdown(target_md_path, updated_fm, body)
            if old_md_path.resolve() != target_md_path.resolve() and old_md_path.is_file():
                try:
                    old_md_path.unlink()
                    self._cleanup_empty_dir(old_md_path.parent, base_dir)
                except OSError:
                    pass

            enrichment = DocumentEnrichment(
                title=new_title,
                topic=new_topic,
                tags=new_tags,
                summary=new_summary,
                synonyms=synonyms,
                hypothetical_questions=questions,
            )
            self._index_canonical_document(
                doc_id=resolved_id,
                source_path=str(updated_fm["source_path"]),
                md_rel_path=new_md_rel,
                source_type=str(updated_fm["source_type"]),
                content_hash=str(updated_fm["content_hash"]),
                enrichment=enrichment,
                body_markdown=body,
                page_count=int(updated_fm["page_count"]),
                assets=list(updated_fm["assets"]),
                is_note=is_note,
                created_at=str(updated_fm["created_at"]),
                updated_at=now,
            )
            self.wiki.refresh_all()
            return {
                "updated": True,
                "doc_id": resolved_id,
                "title": new_title,
                "topic": new_topic,
                "tags": new_tags,
                "summary": new_summary,
                "md_path": new_md_rel,
                "updated_at": now,
            }

    def rebuild_index(self, use_llm: bool = False) -> dict[str, Any]:
        """Rebuild kb_index.sqlite and wiki/ completely from docs/ and notes/ Markdown files."""
        with self._write_lock:
            self.init_workspace()
            self.tokenizer.reload_if_changed()

            md_files: list[tuple[Path, bool]] = []
            for root_dir, is_note in ((self.config.docs_dir, False), (self.config.notes_dir, True)):
                if not root_dir.is_dir():
                    continue
                for item in sorted(root_dir.rglob("*.md")):
                    if self._is_under_dir(item, self.config.assets_dir):
                        continue
                    md_files.append((item, is_note))

            rebuilt = 0
            errors: list[dict[str, str]] = []
            with self.storage.batch_transaction():
                self.storage.reset_all()
                for md_path, is_note in md_files:
                    md_rel = to_posix_rel(md_path, self.config.kb_root)
                    try:
                        raw = read_text_smart(md_path)
                        fm, body = split_frontmatter(raw)
                        doc_id = str(fm.get("doc_id") or self._deterministic_doc_id(md_path))
                        title = str(fm.get("title") or md_path.stem).strip()
                        topic = str(
                            fm.get("topic")
                            or (md_path.parent.name if md_path.parent.name not in ("docs", "notes") else "未分类")
                        ).strip()
                        tags = _coerce_str_list(fm.get("tags"))
                        content_hash = str(
                            fm.get("content_hash") or hashlib.sha256(body.encode("utf-8")).hexdigest()
                        )
                        created_at = str(fm.get("created_at") or utc_now_iso())
                        updated_at = str(fm.get("updated_at") or utc_now_iso())

                        if use_llm and self.config.llm.enable_enrichment and self.llm.is_available():
                            existing_topics = [str(t["topic"]) for t in self.storage.list_topics()]
                            enrichment = self.llm.enrich_document(
                                title=title,
                                content=body,
                                existing_topics=existing_topics,
                                default_topic=topic,
                                default_tags=tags,
                            )
                            enrichment.title = title
                            enrichment.topic = topic
                            enrichment.tags = list(dict.fromkeys([*tags, *enrichment.tags]))
                            updated_at = utc_now_iso()
                            fm_updated = dict(fm)
                            fm_updated.update(
                                {
                                    "doc_id": doc_id,
                                    "title": enrichment.title,
                                    "topic": enrichment.topic,
                                    "tags": enrichment.tags,
                                    "summary": enrichment.summary,
                                    "synonyms": enrichment.synonyms,
                                    "hypothetical_questions": enrichment.hypothetical_questions,
                                    "source_path": str(fm.get("source_path") or md_rel),
                                    "source_type": str(fm.get("source_type") or ("note" if is_note else "markdown")),
                                    "content_hash": content_hash,
                                    "page_count": int(fm.get("page_count") or 1),
                                    "assets": _coerce_str_list(fm.get("assets")),
                                    "is_note": bool(fm.get("is_note", is_note)),
                                    "created_at": created_at,
                                    "updated_at": updated_at,
                                }
                            )
                            self._write_canonical_markdown(md_path, fm_updated, body)
                        elif fm.get("summary") or fm.get("synonyms") or fm.get("hypothetical_questions"):
                            enrichment = DocumentEnrichment(
                                title=title,
                                topic=topic,
                                tags=tags,
                                summary=str(fm.get("summary") or ""),
                                synonyms=_coerce_str_list(fm.get("synonyms")),
                                hypothetical_questions=_coerce_str_list(fm.get("hypothetical_questions")),
                            )
                        else:
                            enrichment = LLMClient.fallback_enrichment(
                                title=title,
                                content=body,
                                default_topic=topic,
                                default_tags=tags,
                            )

                        self._index_canonical_document(
                            doc_id=doc_id,
                            source_path=str(fm.get("source_path") or md_rel),
                            md_rel_path=md_rel,
                            source_type=str(fm.get("source_type") or ("note" if is_note else "markdown")),
                            content_hash=content_hash,
                            enrichment=enrichment,
                            body_markdown=body,
                            page_count=int(fm.get("page_count") or 1),
                            assets=_coerce_str_list(fm.get("assets")),
                            is_note=bool(fm.get("is_note", is_note)),
                            created_at=created_at,
                            updated_at=updated_at,
                        )
                        rebuilt += 1
                    except Exception as exc:
                        logger.exception("Failed rebuilding index for %s", md_path)
                        errors.append({"md_path": md_rel, "error": str(exc)})

            self.storage.optimize()
            self.wiki.refresh_all()
            return {
                "rebuilt_entries": rebuilt,
                "failed": len(errors),
                "errors": errors,
                "db_path": str(self.config.db_path),
            }

    def enrich_docs(self, *, only_fallback: bool = True, limit: int | None = None) -> dict[str, Any]:
        """Run DeepSeek semantic enrichment on entries (optionally only fallback/offline items)."""
        llm_ready = self.config.llm.enable_enrichment and self.llm.is_available()
        with self._write_lock:
            self.init_workspace()
            docs = self.storage.list_docs()
            if not llm_ready:
                return {
                    "llm_available": False,
                    "scanned": len(docs),
                    "enriched": 0,
                    "skipped": len(docs),
                    "failed": 0,
                    "enriched_doc_ids": [],
                    "errors": [],
                    "message": "内网 DeepSeek 模型当前未配置或离线，无法补全语义增强。",
                }

            self.tokenizer.reload_if_changed()
            enriched_ids: list[str] = []
            skipped = 0
            errors: list[dict[str, str]] = []
            max_items = limit if (limit is not None and limit > 0) else None

            with self.storage.batch_transaction():
                for doc in docs:
                    if max_items is not None and len(enriched_ids) >= max_items:
                        break
                    doc_id = str(doc["doc_id"])
                    md_rel = str(doc["md_path"])
                    md_path = self.config.kb_root / md_rel
                    if not md_path.is_file():
                        skipped += 1
                        continue
                    has_synonyms = bool(str(doc.get("synonyms") or "").strip())
                    has_questions = bool(str(doc.get("hypothetical_questions") or "").strip())
                    if only_fallback and has_synonyms and has_questions:
                        skipped += 1
                        continue

                    try:
                        raw = read_text_smart(md_path)
                        fm, body = split_frontmatter(raw)
                        title = str(doc["title"]).strip()
                        topic = str(doc["topic"]).strip() or "未分类"
                        tags = _coerce_str_list(doc.get("tags"))
                        existing_topics = [str(t["topic"]) for t in self.storage.list_topics()]
                        enrichment = self.llm.enrich_document(
                            title=title,
                            content=body,
                            existing_topics=existing_topics,
                            default_topic=topic,
                            default_tags=tags,
                        )
                        enrichment.title = title
                        enrichment.topic = topic
                        enrichment.tags = list(dict.fromkeys([*tags, *enrichment.tags]))

                        now = utc_now_iso()
                        is_note = bool(doc["is_note"])
                        fm_updated = dict(fm)
                        fm_updated.update(
                            {
                                "doc_id": doc_id,
                                "title": enrichment.title,
                                "topic": enrichment.topic,
                                "tags": enrichment.tags,
                                "summary": enrichment.summary,
                                "synonyms": enrichment.synonyms,
                                "hypothetical_questions": enrichment.hypothetical_questions,
                                "source_path": str(doc.get("source_path") or md_rel),
                                "source_type": str(doc.get("source_type") or ("note" if is_note else "markdown")),
                                "content_hash": str(doc.get("content_hash") or ""),
                                "page_count": int(doc.get("page_count") or 1),
                                "assets": list(doc.get("assets") or []),
                                "is_note": is_note,
                                "created_at": str(doc.get("created_at") or now),
                                "updated_at": now,
                            }
                        )
                        self._write_canonical_markdown(md_path, fm_updated, body)
                        self._index_canonical_document(
                            doc_id=doc_id,
                            source_path=str(fm_updated["source_path"]),
                            md_rel_path=md_rel,
                            source_type=str(fm_updated["source_type"]),
                            content_hash=str(fm_updated["content_hash"]),
                            enrichment=enrichment,
                            body_markdown=body,
                            page_count=int(fm_updated["page_count"]),
                            assets=list(fm_updated["assets"]),
                            is_note=is_note,
                            created_at=str(fm_updated["created_at"]),
                            updated_at=now,
                        )
                        enriched_ids.append(doc_id)
                    except Exception as exc:
                        logger.exception("Failed enriching %s", doc_id)
                        errors.append({"doc_id": doc_id, "error": str(exc)})

            if enriched_ids:
                self.storage.optimize()
                self.wiki.refresh_all()

            return {
                "llm_available": True,
                "scanned": len(docs),
                "enriched": len(enriched_ids),
                "skipped": skipped,
                "failed": len(errors),
                "enriched_doc_ids": enriched_ids,
                "errors": errors,
            }

    def lint_kb(self, with_llm: bool = False) -> dict[str, Any]:
        """Audit knowledge base consistency, orphan assets, fallback entries, and broken links."""
        docs = self.storage.list_docs()
        issues: list[dict[str, str]] = []
        active_ids: set[str] = set()
        title_to_ids: dict[str, list[str]] = {}
        fallback_count = 0

        for doc in docs:
            doc_id = str(doc["doc_id"])
            active_ids.add(doc_id)
            title = str(doc["title"]).strip()
            title_to_ids.setdefault(title.lower(), []).append(doc_id)

            md_rel = str(doc["md_path"])
            md_file = self.config.kb_root / md_rel
            if not md_file.is_file():
                issues.append(
                    {
                        "code": "missing_canonical_md",
                        "severity": "error",
                        "doc_id": doc_id,
                        "path": md_rel,
                        "message": f"规范 Markdown 文件缺失：{md_rel}",
                    }
                )
            else:
                body_text = read_text_smart(md_file)
                for match in _MD_ASSET_LINK_RE.finditer(body_text):
                    ref = match.group(1).strip()
                    if ref.startswith(("docs/assets/", "assets/")) and self.resolve_asset_path(ref) is None:
                        issues.append(
                            {
                                "code": "broken_asset_link",
                                "severity": "warning",
                                "doc_id": doc_id,
                                "path": ref,
                                "message": f"文档中引用的图片资产不存在：{ref}",
                            }
                        )

            src_rel = str(doc.get("source_path") or "")
            if src_rel.startswith("raw/") and not (self.config.kb_root / src_rel).is_file():
                issues.append(
                    {
                        "code": "missing_raw_source",
                        "severity": "warning",
                        "doc_id": doc_id,
                        "path": src_rel,
                        "message": f"raw/ 原文件已不存在，建议确认是否删除或执行清理：{src_rel}",
                    }
                )

            if not str(doc.get("summary") or "").strip() or (
                not str(doc.get("synonyms") or "").strip()
                and not str(doc.get("hypothetical_questions") or "").strip()
            ):
                fallback_count += 1
                issues.append(
                    {
                        "code": "missing_semantic_enrichment",
                        "severity": "info",
                        "doc_id": doc_id,
                        "path": md_rel,
                        "message": f"条目“{title}”缺少同义词/语义增强，可在模型在线时运行补全。",
                    }
                )

        for _, dup_ids in title_to_ids.items():
            if len(dup_ids) > 1:
                issues.append(
                    {
                        "code": "duplicate_title",
                        "severity": "warning",
                        "doc_id": ", ".join(dup_ids),
                        "path": "",
                        "message": f"检测到重复标题条目：{', '.join(dup_ids)}",
                    }
                )

        orphan_assets = 0
        if self.config.assets_dir.is_dir():
            for child in sorted(self.config.assets_dir.iterdir()):
                if child.is_dir() and child.name not in active_ids:
                    orphan_assets += 1
                    issues.append(
                        {
                            "code": "orphan_asset_dir",
                            "severity": "warning",
                            "doc_id": child.name,
                            "path": to_posix_rel(child, self.config.kb_root),
                            "message": f"发现孤儿附图目录：{to_posix_rel(child, self.config.kb_root)}",
                        }
                    )

        uningested_raw = 0
        if self.config.raw_dir.is_dir():
            indexed_sources = {str(d.get("source_path") or "") for d in docs}
            for item in self._collect_files(self.config.raw_dir):
                rel = to_posix_rel(item, self.config.kb_root)
                if rel not in indexed_sources:
                    uningested_raw += 1
                    issues.append(
                        {
                            "code": "uningested_raw_file",
                            "severity": "info",
                            "doc_id": "",
                            "path": rel,
                            "message": f"raw/ 目录中有尚未入库的文件：{rel}",
                        }
                    )

        failures = self.storage.list_failures()
        for fail in failures:
            issues.append(
                {
                    "code": "ingest_failure",
                    "severity": "error",
                    "doc_id": "",
                    "path": str(fail["source_path"]),
                    "message": f"历史入库失败记录（{fail['source_path']}）：{fail['error']}",
                }
            )

        if with_llm and self.llm.is_available() and len(docs) > 1:
            sample_lines = [
                f"- [{d['doc_id']}] {d['title']}（主题：{d['topic']}）: {str(d.get('summary') or '')[:80]}"
                for d in docs[:30]
            ]
            prompt = (
                "请审阅以下知识库条目摘要列表，若发现明显主题冲突、过时重复或归类混乱，请用 JSON 输出建议。\n"
                '只输出 JSON：{"hints": ["建议1", ...]}（若无明显问题返回 {"hints": []}）\n\n'
                + "\n".join(sample_lines)
            )
            try:
                raw_resp = self.llm._chat([{"role": "user", "content": prompt}], max_tokens=512)
                parsed = self.llm._extract_json(raw_resp)
                if isinstance(parsed, dict) and isinstance(parsed.get("hints"), list):
                    for hint in parsed["hints"][:5]:
                        msg = str(hint).strip()
                        if msg:
                            issues.append(
                                {
                                    "code": "llm_consistency_hint",
                                    "severity": "info",
                                    "doc_id": "",
                                    "path": "",
                                    "message": msg,
                                }
                            )
            except Exception as exc:
                logger.warning("LLM lint hint skipped: %s", exc)

        error_count = sum(1 for i in issues if i["severity"] == "error")
        warning_count = sum(1 for i in issues if i["severity"] == "warning")
        return {
            "ok": error_count == 0,
            "summary": {
                "total_entries": len(docs),
                "total_issues": len(issues),
                "errors": error_count,
                "warnings": warning_count,
                "fallback_entries": fallback_count,
                "orphan_asset_dirs": orphan_assets,
                "uningested_raw_files": uningested_raw,
                "ingest_failures": len(failures),
            },
            "issues": issues,
        }

    def watch_raw(
        self,
        *,
        interval: float = 3.0,
        use_llm: bool = True,
        once: bool = False,
        max_cycles: int | None = None,
    ) -> dict[str, Any]:
        """Poll raw/ directory for changes and incrementally ingest/prune without extra dependencies."""
        self.init_workspace()
        poll_interval = max(0.5, float(interval))
        previous_snapshot: dict[str, tuple[int, int]] = {}
        cycles = 0
        total_ingested = 0
        total_pruned = 0

        def _snapshot_raw() -> dict[str, tuple[int, int]]:
            snap: dict[str, tuple[int, int]] = {}
            for path in self._collect_files(self.config.raw_dir):
                try:
                    st = path.stat()
                    snap[str(path)] = (int(st.st_size), int(st.st_mtime_ns))
                except OSError:
                    continue
            return snap

        try:
            while True:
                cycles += 1
                current = _snapshot_raw()
                changed_paths = [
                    path_str
                    for path_str, sig in current.items()
                    if previous_snapshot.get(path_str) != sig
                ]
                removed_paths = set(previous_snapshot.keys()) - set(current.keys())

                if cycles == 1 or changed_paths:
                    ingest_target: str | Path | None = None if cycles == 1 else None
                    if cycles == 1:
                        res = self.ingest_path(target_path=ingest_target, force=False, use_llm=use_llm)
                        total_ingested += int(res.get("ingested", 0))
                    else:
                        for changed in changed_paths:
                            res = self.ingest_path(target_path=changed, force=False, use_llm=use_llm)
                            total_ingested += int(res.get("ingested", 0))

                if removed_paths:
                    prune_res = self.prune_missing()
                    total_pruned += len(prune_res.get("pruned_docs", []))

                previous_snapshot = current
                if once or (max_cycles is not None and cycles >= max_cycles):
                    break
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            pass

        return {
            "cycles": cycles,
            "ingested": total_ingested,
            "pruned": total_pruned,
            "watched_dir": str(self.config.raw_dir),
        }

    def init_opencode_config(
        self,
        project_dir: str | Path = ".",
        force: bool = False,
    ) -> dict[str, Any]:
        """Generate ready-to-run opencode.json and AGENTS.md snippets for the current OS & Python."""
        self.init_workspace()
        target_dir = Path(project_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        opencode_path = target_dir / "opencode.json"
        if opencode_path.is_file() and not force:
            try:
                existing_cfg = json.loads(opencode_path.read_text(encoding="utf-8"))
                if not isinstance(existing_cfg, dict):
                    existing_cfg = {}
            except Exception:
                existing_cfg = {}
        else:
            existing_cfg = {}

        if "$schema" not in existing_cfg:
            existing_cfg["$schema"] = "https://opencode.ai/config.json"
        mcp_map = existing_cfg.get("mcp")
        if not isinstance(mcp_map, dict):
            mcp_map = {}
        mcp_map["opencode-kb"] = {
            "type": "local",
            "command": [
                sys.executable,
                "-m",
                "opencode_kb.server",
                "--kb-root",
                str(self.config.kb_root),
            ],
            "enabled": True,
        }
        existing_cfg["mcp"] = mcp_map
        atomic_write_text(opencode_path, json.dumps(existing_cfg, ensure_ascii=False, indent=2) + "\n")

        kb_snippet = (
            "<!-- opencode-kb:start -->\n"
            "## 个人知识库检索规则（opencode-kb）\n\n"
            "- 遇到架构设计、内网排障或私有术语问题时，先使用 `opencode-kb` MCP 工具核对，再回答。\n"
            "- 全局/对比问题先调用 `kb_browse_wiki`；具体排查调用 `kb_search`（可补充 2~5 个同义词到 `extra_terms`）。\n"
            "- 查到条目后调用 `kb_read_doc` 精读原文；涉及流程图/截图时调用 `kb_read_asset` 查看原图。\n"
            "- 解决新问题或发现文档偏差后，调用 `kb_save_note` 沉淀或 `kb_update_doc` 整理分类标签。\n"
            "<!-- opencode-kb:end -->"
        )
        agents_path = target_dir / "AGENTS.md"
        if agents_path.is_file() and not force:
            existing_agents = read_text_smart(agents_path)
            marker_re = re.compile(
                r"<!-- opencode-kb:start -->.*?<!-- opencode-kb:end -->",
                re.DOTALL,
            )
            if marker_re.search(existing_agents):
                updated_agents = marker_re.sub(kb_snippet, existing_agents)
            else:
                updated_agents = existing_agents.rstrip() + "\n\n" + kb_snippet + "\n"
            atomic_write_text(agents_path, updated_agents)
        else:
            atomic_write_text(agents_path, kb_snippet + "\n")

        return {
            "project_dir": str(target_dir),
            "kb_root": str(self.config.kb_root),
            "opencode_json": str(opencode_path),
            "agents_md": str(agents_path),
            "python_executable": sys.executable,
        }

    def doctor(self, check_llm: bool = False) -> dict[str, Any]:
        """Run diagnostic health checks on runtime dependencies, SQLite integrity, and LLM."""
        integrity_ok, integrity_msg = self.storage.check_integrity()
        deps: dict[str, bool] = {}
        for mod in (
            "mcp",
            "openai",
            "httpx",
            "starlette",
            "uvicorn",
            "pdfplumber",
            "pypdfium2",
            "docx",
            "pptx",
            "openpyxl",
            "yaml",
            "PIL",
            "jieba",
        ):
            try:
                importlib.import_module(mod)
                deps[mod] = True
            except Exception:
                deps[mod] = False

        dirs_ok = {
            "kb_root": self.config.kb_root.is_dir(),
            "raw_dir": self.config.raw_dir.is_dir(),
            "docs_dir": self.config.docs_dir.is_dir(),
            "notes_dir": self.config.notes_dir.is_dir(),
            "wiki_dir": self.config.wiki_dir.is_dir(),
            "config_file": self.config.config_file_path.is_file(),
        }

        report: dict[str, Any] = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "sqlite_version": sqlite3.sqlite_version,
            "db_integrity_ok": integrity_ok,
            "db_integrity_message": integrity_msg,
            "uses_jieba": self.tokenizer.uses_jieba,
            "dependencies": deps,
            "workspace_dirs": dirs_ok,
            "llm_configured": self.llm.is_available(),
            "llm_model": self.config.llm.model,
            "embedding_enabled": self.llm.is_embedding_available(),
        }

        if check_llm:
            ok, msg = self.llm.ping()
            report["llm_ping_ok"] = ok
            report["llm_ping_message"] = msg
        return report

    def status(self) -> dict[str, Any]:
        """Return knowledge base index statistics, runtime capabilities, and failures."""
        stats = self.storage.get_stats()
        return {
            **stats,
            "kb_root": str(self.config.kb_root),
            "db_path": str(self.config.db_path),
            "uses_jieba": self.tokenizer.uses_jieba,
            "llm_available": self.llm.is_available(),
            "llm_model": self.config.llm.model,
            "embedding_enabled": self.llm.is_embedding_available(),
            "failures": self.storage.list_failures(),
        }
