"""Heading-, table-, and page-aware Markdown chunker preserving fenced code blocks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from opencode_kb.parsers import split_frontmatter

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
_PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-]+\|[\s:\-|]*$")


@dataclass
class Chunk:
    """Single searchable slice of a document with structural provenance."""

    chunk_index: int
    section_path: str
    page_num: int | None
    content: str


def _is_markdown_table(para: str) -> bool:
    lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    return ("|" in lines[0]) and bool(_TABLE_SEP_RE.match(lines[1]))


def _split_markdown_table(para: str, max_chars: int, prefix: str = "") -> list[str]:
    """Split oversized Markdown tables along row boundaries, repeating the header."""
    lines = [ln for ln in para.splitlines() if ln.strip()]
    header = f"{lines[0]}\n{lines[1]}"
    if len(header) >= max_chars:
        full = f"{prefix}\n\n{para}" if prefix else para
        return [full[i : i + max_chars] for i in range(0, len(full), max_chars)]

    chunks: list[str] = []
    first_row = lines[2]
    can_merge_prefix = bool(prefix) and (
        len(prefix) + 2 + len(header) + 1 + len(first_row) <= max_chars
    )
    if prefix and not can_merge_prefix:
        chunks.append(prefix)

    cur = f"{prefix}\n\n{header}" if can_merge_prefix else header
    base_header_len = len(cur)

    for row_line in lines[2:]:
        candidate = f"{cur}\n{row_line}"
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if len(cur) > base_header_len:
                chunks.append(cur)
                cur = f"{header}\n{row_line}"
                base_header_len = len(header)
                if len(cur) > max_chars:
                    chunks.append(cur[:max_chars])
                    cur = header
            else:
                chunks.append(candidate[:max_chars])
                cur = header
                base_header_len = len(header)
    if len(cur) > base_header_len:
        chunks.append(cur)
    return chunks or [para]


def _safe_overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    tail = text[-overlap_chars:].strip()
    # Never carry overlap fragments containing code fences or table syntax
    if "```" in tail or "~~~" in tail or _TABLE_SEP_RE.search(tail):
        return ""
    return tail


def _safe_line_overlap(text: str, overlap_chars: int) -> str:
    """Return trailing whole lines up to overlap_chars, stopping at code fences or table dividers."""
    if overlap_chars <= 0 or not text:
        return ""
    kept: list[str] = []
    total = 0
    for ln in reversed(text.splitlines()):
        if not ln.strip():
            continue
        if "```" in ln or "~~~" in ln or _TABLE_SEP_RE.match(ln):
            break
        added_len = len(ln) + (1 if kept else 0)
        if total + added_len > overlap_chars:
            break
        kept.append(ln)
        total += added_len
    if not kept:
        return ""
    kept.reverse()
    return "\n".join(kept)


def _split_paragraphs_keeping_fences(text: str) -> list[str]:
    """Split text on blank lines while keeping fenced code blocks intact."""
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        if not in_fence:
            fm = _FENCE_OPEN_RE.match(line)
            if fm:
                in_fence = True
                fence_char = fm.group(1)[0]
                fence_len = len(fm.group(1))
                buf.append(line)
                continue
            if not line.strip():
                joined = "\n".join(buf).strip()
                if joined:
                    blocks.append(joined)
                buf = []
                continue
            buf.append(line)
        else:
            buf.append(line)
            cm = _FENCE_CLOSE_RE.match(line)
            if cm and cm.group(1)[0] == fence_char and len(cm.group(1)) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0

    joined = "\n".join(buf).strip()
    if joined:
        blocks.append(joined)
    return blocks


def _split_long_block(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    paragraphs = _split_paragraphs_keeping_fences(text)
    pieces: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current and _is_markdown_table(para):
            table_chunks = _split_markdown_table(para, max_chars=max_chars, prefix=current)
            pieces.extend(table_chunks[:-1])
            current = table_chunks[-1]
            continue

        if current:
            pieces.append(current)
            tail = _safe_overlap_tail(current, overlap_chars)
            if tail and len(tail) + len(para) + 2 <= max_chars and "```" not in para and "~~~" not in para:
                current = f"{tail}\n\n{para}".strip()
                continue
            current = ""

        if len(para) <= max_chars:
            current = para
        elif _is_markdown_table(para):
            table_chunks = _split_markdown_table(para, max_chars=max_chars)
            pieces.extend(table_chunks[:-1])
            current = table_chunks[-1]
        else:
            lines = para.splitlines()
            fence_match = _FENCE_OPEN_RE.match(lines[0]) if lines else None
            if fence_match and len(lines) >= 2:
                fence_open_line = lines[0]
                fence_marker = fence_match.group(1)
                last_cm = _FENCE_CLOSE_RE.match(lines[-1])
                has_closing = bool(
                    last_cm
                    and last_cm.group(1)[0] == fence_marker[0]
                    and len(last_cm.group(1)) >= len(fence_marker)
                )
                fence_close_line = lines[-1] if has_closing else fence_marker
                body_lines = lines[1:-1] if has_closing else lines[1:]
                overhead = len(fence_open_line) + len(fence_close_line) + 2
                if max_chars > overhead + 40:
                    cur_code: list[str] = [fence_open_line]
                    cur_len = len(fence_open_line)
                    for b_line in body_lines:
                        add_len = 1 + len(b_line)
                        if cur_len + add_len + 1 + len(fence_close_line) <= max_chars:
                            cur_code.append(b_line)
                            cur_len += add_len
                        else:
                            if len(cur_code) > 1:
                                cur_code.append(fence_close_line)
                                pieces.append("\n".join(cur_code))
                                cur_code = [fence_open_line]
                                cur_len = len(fence_open_line)
                            if len(fence_open_line) + 1 + len(b_line) + 1 + len(fence_close_line) <= max_chars:
                                cur_code.append(b_line)
                                cur_len += 1 + len(b_line)
                            else:
                                inner_budget = max(80, max_chars - overhead)
                                for start in range(0, len(b_line), inner_budget):
                                    pieces.append(
                                        f"{fence_open_line}\n{b_line[start : start + inner_budget]}\n{fence_close_line}"
                                    )
                    if len(cur_code) > 1:
                        cur_code.append(fence_close_line)
                        pieces.append("\n".join(cur_code))
                    current = ""
                    continue

            line_buf = ""
            for line in lines:
                cand_line = f"{line_buf}\n{line}" if line_buf else line
                if len(cand_line) <= max_chars:
                    line_buf = cand_line
                else:
                    overlap_prefix = ""
                    if line_buf:
                        pieces.append(line_buf)
                        if (
                            "```" not in line
                            and "~~~" not in line
                            and not _TABLE_SEP_RE.match(line)
                        ):
                            overlap_prefix = _safe_line_overlap(line_buf, overlap_chars)
                    if len(line) <= max_chars:
                        if overlap_prefix and len(overlap_prefix) + 1 + len(line) <= max_chars:
                            line_buf = f"{overlap_prefix}\n{line}"
                        else:
                            line_buf = line
                    else:
                        step = max(max_chars - overlap_chars, max_chars // 2, 100)
                        for start in range(0, len(line), step):
                            pieces.append(line[start : start + max_chars])
                        line_buf = ""
            current = line_buf

    if current:
        pieces.append(current)
    return pieces


def chunk_markdown(
    markdown: str,
    max_chars: int = 1400,
    overlap_chars: int = 180,
) -> list[Chunk]:
    """Split Markdown into chunks keeping heading hierarchy, tables, and page numbers intact."""
    _, body = split_frontmatter(markdown)
    body = body.strip()
    if not body:
        return []

    heading_stack: list[tuple[int, str]] = []
    current_page: int | None = None
    in_fence = False
    fence_char = ""
    fence_len = 0

    sections: list[tuple[str, int | None, str]] = []
    buf_lines: list[str] = []
    buf_section = "正文"
    buf_page: int | None = None

    def flush_section() -> None:
        nonlocal buf_lines
        text = "\n".join(buf_lines).strip()
        if text:
            sections.append((buf_section, buf_page, text))
        buf_lines = []

    for line in body.splitlines():
        if not in_fence:
            fm = _FENCE_OPEN_RE.match(line)
            if fm:
                in_fence = True
                fence_char = fm.group(1)[0]
                fence_len = len(fm.group(1))
                if not buf_lines and buf_page is None:
                    buf_page = current_page
                buf_lines.append(line)
                continue
        else:
            buf_lines.append(line)
            cm = _FENCE_CLOSE_RE.match(line)
            if cm and cm.group(1)[0] == fence_char and len(cm.group(1)) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        page_match = _PAGE_MARKER_RE.search(line)
        if page_match:
            new_page = int(page_match.group(1))
            if buf_lines and buf_page != new_page:
                flush_section()
            current_page = new_page
            buf_page = current_page
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_section()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            buf_section = " > ".join(item[1] for item in heading_stack)
            buf_page = current_page
            buf_lines.append(line)
            continue

        if not buf_lines and buf_page is None:
            buf_page = current_page
        buf_lines.append(line)

    flush_section()

    chunks: list[Chunk] = []
    idx = 0
    for section_path, page_num, section_text in sections:
        for piece in _split_long_block(section_text, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                Chunk(
                    chunk_index=idx,
                    section_path=section_path,
                    page_num=page_num,
                    content=piece,
                )
            )
            idx += 1

    if not chunks:
        chunks.append(
            Chunk(
                chunk_index=0,
                section_path="正文",
                page_num=current_page,
                content=body[:max_chars],
            )
        )
    return chunks
