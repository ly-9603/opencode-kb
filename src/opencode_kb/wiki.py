"""LLM-Wiki Markdown hierarchy generator (INDEX.md, TAGS.md, topic pages) and reader."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from opencode_kb.config import atomic_write_text, safe_slug
from opencode_kb.storage import KBStorage, utc_now_iso


class WikiManager:
    """Maintains kb/wiki/INDEX.md, TAGS.md, and per-topic summary navigation pages."""

    def __init__(self, wiki_dir: Path, storage: KBStorage) -> None:
        self.wiki_dir = wiki_dir
        self.storage = storage

    @staticmethod
    def _escape_table_cell(value: Any) -> str:
        return str(value or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()

    def _allocate_topic_slugs(self, topics: list[str]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        used_slugs: set[str] = {"INDEX", "TAGS"}
        for topic in topics:
            base = safe_slug(topic, max_len=60)
            candidate = base
            counter = 2
            while candidate.upper() in used_slugs:
                candidate = f"{base}-{counter}"
                counter += 1
            used_slugs.add(candidate.upper())
            mapping[topic] = candidate
        return mapping

    def refresh_all(self) -> None:
        """Rebuild INDEX.md, TAGS.md, and topic Wiki Markdown files atomically."""
        self.wiki_dir.mkdir(parents=True, exist_ok=True)
        docs = self.storage.list_docs()
        stats = self.storage.get_stats()

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        tag_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for doc in docs:
            grouped[str(doc["topic"] or "未分类")].append(doc)
            for tag in doc.get("tags") or []:
                t = str(tag).strip()
                if t:
                    tag_grouped[t].append(doc)

        sorted_topics = sorted(grouped.keys(), key=lambda t: (-len(grouped[t]), t))
        topic_slugs = self._allocate_topic_slugs(sorted_topics)
        generated_files: set[Path] = set()

        # 1) Write topic pages
        for topic in sorted_topics:
            slug = topic_slugs[topic]
            topic_path = self.wiki_dir / f"{slug}.md"
            generated_files.add(topic_path.resolve())

            topic_docs = grouped[topic]
            lines: list[str] = [
                f"# 主题：{topic}",
                "",
                f"> 共收录 **{len(topic_docs)}** 条知识（[返回知识地图](./INDEX.md) | [标签索引](./TAGS.md)）",
                "",
            ]

            if len(topic_docs) > 15:
                lines.extend(
                    [
                        "## 快速索引表",
                        "",
                        "| doc_id | 标题 | 类型 | 更新时间 |",
                        "| :--- | :--- | :---: | :--- |",
                    ]
                )
                for d in topic_docs:
                    kind = "笔记" if d["is_note"] else str(d["source_type"]).upper()
                    lines.append(
                        f"| `{self._escape_table_cell(d['doc_id'])}` | "
                        f"{self._escape_table_cell(d['title'])} | "
                        f"{self._escape_table_cell(kind)} | "
                        f"{self._escape_table_cell(d['updated_at'])} |"
                    )
                lines.append("")

            for d in topic_docs:
                kind = "笔记" if d["is_note"] else str(d["source_type"]).upper()
                tags = ", ".join(d.get("tags") or []) or "无"
                lines.append(f"### {d['title']} (`{d['doc_id']}`)")
                lines.append(
                    f"- **类型**: {kind} | **标签**: {tags} | **更新**: {d['updated_at']} | **原文**: [{d['md_path']}](../{d['md_path']})"
                )
                if d.get("summary"):
                    lines.append(f"- **摘要**: {d['summary']}")
                if d.get("synonyms"):
                    lines.append(f"- **检索别名**: {d['synonyms']}")
                if d.get("hypothetical_questions"):
                    lines.append(f"- **可回答问题**: {d['hypothetical_questions']}")
                lines.append("")

            atomic_write_text(topic_path, "\n".join(lines).rstrip() + "\n")

        # 2) Write TAGS.md
        tags_path = self.wiki_dir / "TAGS.md"
        generated_files.add(tags_path.resolve())
        sorted_tags = sorted(tag_grouped.keys(), key=lambda t: (-len(tag_grouped[t]), t.lower()))
        tag_lines: list[str] = [
            "# 标签索引 (TAGS)",
            "",
            f"> 共 **{len(sorted_tags)}** 个标签（[返回知识地图](./INDEX.md)）",
            "",
        ]
        if sorted_tags:
            tag_lines.extend(["| 标签 | 条目数 |", "| :--- | :---: |"])
            for t in sorted_tags:
                tag_lines.append(f"| `{self._escape_table_cell(t)}` | {len(tag_grouped[t])} |")
            tag_lines.append("")
            for t in sorted_tags:
                tag_lines.append(f"## #{t}")
                for d in tag_grouped[t]:
                    kind = "笔记" if d["is_note"] else str(d["source_type"]).upper()
                    tag_lines.append(
                        f"- **{d['title']}** (`{d['doc_id']}` · {kind} · 主题 `{d['topic']}`) — [{d['md_path']}](../{d['md_path']})"
                    )
                tag_lines.append("")
        else:
            tag_lines.append("*(暂无标签)*")
        atomic_write_text(tags_path, "\n".join(tag_lines).rstrip() + "\n")

        # 3) Write global INDEX.md
        index_path = self.wiki_dir / "INDEX.md"
        generated_files.add(index_path.resolve())

        index_lines: list[str] = [
            "# 个人知识库总览 (LLM-Wiki)",
            "",
            f"- **更新时间**: {utc_now_iso()}",
            f"- **知识总数**: {stats['total_entries']}（文档 {stats['total_docs']} / 经验笔记 {stats['total_notes']}）",
            f"- **索引分块**: {stats['total_chunks']} | **主题数**: {len(sorted_topics)} | **标签索引**: [TAGS.md](./TAGS.md)",
            "",
            "## 主题导航",
            "",
        ]
        if sorted_topics:
            index_lines.extend(
                [
                    "| 主题 | 条目数 | Wiki 页面 |",
                    "| :--- | :---: | :--- |",
                ]
            )
            for topic in sorted_topics:
                slug = topic_slugs[topic]
                index_lines.append(
                    f"| {self._escape_table_cell(topic)} | {len(grouped[topic])} | [{slug}.md](./{slug}.md) |"
                )
        else:
            index_lines.append("*(当前知识库为空，请放入文档至 `raw/` 后执行入库，或使用 `kb_save_note` 保存笔记)*")

        if docs:
            index_lines.extend(["", "## 最近更新 (Top 15)", ""])
            for d in docs[:15]:
                kind = "笔记" if d["is_note"] else str(d["source_type"]).upper()
                summary = (d.get("summary") or "").replace("\n", " ")[:120]
                index_lines.append(
                    f"- **{d['title']}** (`{d['doc_id']}` · {kind} · 主题 `{d['topic']}`) — {summary}"
                )

        atomic_write_text(index_path, "\n".join(index_lines).rstrip() + "\n")

        # 4) Remove stale topic pages
        for existing_md in self.wiki_dir.glob("*.md"):
            if existing_md.resolve() not in generated_files:
                try:
                    existing_md.unlink()
                except OSError:
                    pass

    def _truncate(self, text: str, max_chars: int) -> str:
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        return (
            text[:max_chars].rstrip()
            + "\n\n...*(Wiki 页面已截断，请改用 `kb_search(topic=...)` 或 `kb_list_docs(topic=...)` 精准查询)*"
        )

    def read_wiki(self, topic: str | None = None, max_chars: int = 25000) -> str:
        """Read INDEX.md, TAGS.md, or the requested topic Wiki Markdown page."""
        if not (self.wiki_dir / "INDEX.md").is_file():
            self.refresh_all()

        if not topic or not topic.strip():
            return self._truncate(
                (self.wiki_dir / "INDEX.md").read_text(encoding="utf-8"),
                max_chars=max_chars,
            )

        target = topic.strip()
        if target.upper() in {"TAGS", "TAGS.MD"}:
            tags_file = self.wiki_dir / "TAGS.md"
            if not tags_file.is_file():
                self.refresh_all()
            return self._truncate(tags_file.read_text(encoding="utf-8"), max_chars=max_chars)

        topics_info = self.storage.list_topics()
        topic_names = [str(item["topic"]) for item in topics_info]
        slug_map = self._allocate_topic_slugs(topic_names)

        for t_name, slug in slug_map.items():
            if t_name.lower() == target.lower() or slug.lower() == safe_slug(target).lower():
                page = self.wiki_dir / f"{slug}.md"
                if page.is_file():
                    return self._truncate(page.read_text(encoding="utf-8"), max_chars=max_chars)

        for t_name, slug in slug_map.items():
            if target.lower() in t_name.lower():
                page = self.wiki_dir / f"{slug}.md"
                if page.is_file():
                    return self._truncate(page.read_text(encoding="utf-8"), max_chars=max_chars)

        available = ", ".join(topic_names) if topic_names else "（暂无主题）"
        return f"未找到主题 `{target}` 的 Wiki 页面。当前可用主题：{available}（也可传 `TAGS` 查看标签索引）"
