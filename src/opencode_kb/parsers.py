"""Pure-PyPI document parsers with smart PDF routing, concurrent vision, and deduplication."""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from opencode_kb.config import KBConfig, to_posix_rel
from opencode_kb.llm_client import LLMClient

logger = logging.getLogger(__name__)

_CODE_LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".go": "go",
    ".rs": "rust",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".sql": "sql",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".sh": "bash",
    ".ps1": "powershell",
    ".ini": "ini",
    ".cfg": "ini",
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".md",
        ".markdown",
        ".txt",
        ".log",
        ".csv",
        ".tsv",
        ".html",
        ".htm",
        *_CODE_LANG_MAP.keys(),
    }
)

_FRONTMATTER_RE = re.compile(r"\A---\r?\n([\s\S]*?)\r?\n---\r?\n?", re.MULTILINE)
_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_HEADING_SHIFT_RE = re.compile(r"^(#{1,6})(\s+.+)$")
_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass
class ParsedDocument:
    """Normalized parsing output ready for enrichment, disk storage, and chunking."""

    title: str
    markdown: str
    source_type: str
    page_count: int = 1
    assets: list[str] = field(default_factory=list)
    existing_frontmatter: dict[str, Any] = field(default_factory=dict)


def _table_to_markdown(rows: list[list[Any]]) -> str:
    cleaned_rows: list[list[str]] = []
    max_cols = 0
    for row in rows:
        if not row:
            continue
        cells = [
            re.sub(r"\s+", " ", str(cell if cell is not None else "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)
            max_cols = max(max_cols, len(cells))

    if not cleaned_rows or max_cols == 0:
        return ""

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def read_text_smart(file_path: Path) -> str:
    """Read text handling UTF-8 BOM, UTF-8, GB18030/GBK, and lossy UTF-8 fallback."""
    raw_bytes = file_path.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    if has_bom:
        try:
            return raw_bytes.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8", "gb18030"):
        try:
            return raw_bytes.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue
    if has_bom:
        return raw_bytes.decode("utf-8-sig", errors="replace")
    return raw_bytes.decode("utf-8", errors="replace")


def split_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from Markdown body."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    try:
        loaded = yaml.safe_load(match.group(1))
        fm = loaded if isinstance(loaded, dict) else {}
    except Exception:
        fm = {}
    body = raw_text[match.end() :]
    return fm, body


def _shift_markdown_headings(markdown: str, shift: int = 3) -> str:
    """Demote Markdown headings outside fenced code blocks so embedded vision notes keep section order."""
    if not markdown or shift <= 0:
        return markdown
    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in markdown.splitlines():
        fm = _FENCE_LINE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False
            out_lines.append(line)
            continue
        if in_fence:
            out_lines.append(line)
            continue
        hm = _HEADING_SHIFT_RE.match(line)
        if hm:
            new_level = min(6, len(hm.group(1)) + shift)
            out_lines.append(f"{'#' * new_level}{hm.group(2)}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _load_vision_payload(payload: bytes | Path, max_dim: int = 1800) -> bytes:
    raw_bytes = payload.read_bytes() if isinstance(payload, Path) else payload
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if max(w, h) <= max_dim and im.format == "PNG":
                return raw_bytes
            work = im
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                work = im.resize(new_size, Image.Resampling.LANCZOS)
            if work.mode not in ("RGB", "RGBA"):
                work = work.convert("RGB")
            buf = io.BytesIO()
            work.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return raw_bytes


def _save_png_bytes(image_bytes: bytes, dest: Path) -> bytes:
    """Normalize image bytes to PNG and save to disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        png_bytes = buf.getvalue()
    dest.write_bytes(png_bytes)
    return png_bytes


def _run_vision_batch(
    tasks: list[tuple[str, bytes | Path, str]],
    llm: LLMClient | None,
    config: KBConfig,
) -> dict[str, str]:
    """Execute vision transcription concurrently across rendered pages/images."""
    if not tasks or llm is None or not llm.is_available() or not config.llm.enable_visual_pdf:
        return {}

    def _run_one(payload: bytes | Path, hint: str) -> str:
        img_bytes = _load_vision_payload(payload)
        return llm.vision_page_to_markdown(img_bytes, context_hint=hint)

    workers = min(len(tasks), max(1, int(config.llm.max_concurrent_pages)))
    if workers <= 1:
        return {
            key: _run_one(payload, hint)
            for key, payload, hint in tasks
        }

    results: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_run_one, payload, hint): key
            for key, payload, hint in tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            key = future_map[future]
            try:
                results[key] = future.result() or ""
            except Exception as exc:
                logger.warning("Parallel vision task failed for %s: %s", key, exc)
                results[key] = ""
    return results


def _point_in_any_bbox(x: float, y: float, bboxes: list[tuple[float, float, float, float]]) -> bool:
    for x0, top, x1, bottom in bboxes:
        if (x0 - 2.0) <= x <= (x1 + 2.0) and (top - 2.0) <= y <= (bottom + 2.0):
            return True
    return False


def _pdf_page_needs_vision(
    page: Any,
    raw_text: str,
    config: KBConfig,
    table_bboxes: list[tuple[float, float, float, float]] | None = None,
) -> tuple[bool, str]:
    """Determine if a PDF page warrants visual multimodal transcription."""
    if len(raw_text) < config.pdf.min_text_chars_per_page:
        return True, "low_text_scan"

    page_w = float(getattr(page, "width", 0.0) or 0.0)
    page_h = float(getattr(page, "height", 0.0) or 0.0)
    page_area = max(page_w * page_h, 1.0)

    if config.pdf.visual_if_images:
        for img in getattr(page, "images", []) or []:
            w = float(img.get("width") or abs(float(img.get("x1", 0.0)) - float(img.get("x0", 0.0))))
            h = float(
                img.get("height") or abs(float(img.get("bottom", 0.0)) - float(img.get("top", 0.0)))
            )
            area_ratio = (w * h) / page_area
            if (
                w >= config.pdf.min_image_width and h >= config.pdf.min_image_height
            ) or area_ratio >= config.pdf.min_image_area_ratio:
                return True, "significant_image"

    if config.pdf.enable_vector_diagram_detection and len(raw_text) < 350:
        bboxes = table_bboxes or []
        curves = len(getattr(page, "curves", []) or [])
        non_table_primitives = curves
        for obj_name in ("lines", "rects"):
            for obj in getattr(page, obj_name, []) or []:
                cx = (float(obj.get("x0", 0.0)) + float(obj.get("x1", 0.0))) / 2.0
                cy = (float(obj.get("top", 0.0)) + float(obj.get("bottom", 0.0))) / 2.0
                if not bboxes or not _point_in_any_bbox(cx, cy, bboxes):
                    non_table_primitives += 1
        if non_table_primitives >= config.pdf.min_vector_primitives:
            return True, "vector_diagram"

    return False, ""


def _parse_pdf(
    file_path: Path,
    doc_id: str,
    assets_root: Path,
    config: KBConfig,
    llm: LLMClient | None,
) -> ParsedDocument:
    import pdfplumber
    import pypdfium2 as pdfium

    title = file_path.stem
    doc_assets_dir = assets_root / doc_id
    assets: list[str] = []
    page_records: list[dict[str, Any]] = []
    vision_tasks: list[tuple[str, bytes | Path, str]] = []

    pdfium_doc = pdfium.PdfDocument(str(file_path))
    try:
        with pdfplumber.open(str(file_path)) as plumber_pdf:
            page_count = len(plumber_pdf.pages)
            for idx, page in enumerate(plumber_pdf.pages, start=1):
                raw_text = (page.extract_text() or "").strip()
                tables = page.extract_tables() or []
                table_mds = [tmd for tbl in tables if (tmd := _table_to_markdown(tbl))]
                table_bboxes: list[tuple[float, float, float, float]] = []
                if len(raw_text) < 350 and config.pdf.enable_vector_diagram_detection:
                    try:
                        found_tables = page.find_tables() or []
                        table_bboxes = [
                            tuple(float(v) for v in tbl.bbox)
                            for tbl in found_tables
                            if getattr(tbl, "bbox", None) and len(tbl.bbox) == 4
                        ]
                    except Exception:
                        table_bboxes = []

                needs_vision, reason = _pdf_page_needs_vision(
                    page, raw_text, config, table_bboxes=table_bboxes
                )
                rel_asset = ""
                if needs_vision and config.llm.enable_visual_pdf:
                    png_path = doc_assets_dir / f"page_{idx:03d}.png"
                    png_path.parent.mkdir(parents=True, exist_ok=True)
                    pdfium_page = pdfium_doc[idx - 1]
                    try:
                        bitmap = pdfium_page.render(scale=config.pdf.render_scale)
                        pil_img = bitmap.to_pil()
                        buf = io.BytesIO()
                        pil_img.save(buf, format="PNG")
                        png_path.write_bytes(buf.getvalue())
                    finally:
                        pdfium_page.close()

                    rel_asset = to_posix_rel(png_path, config.kb_root)
                    assets.append(rel_asset)
                    vision_tasks.append(
                        (
                            f"page_{idx}",
                            png_path,
                            f"PDF《{title}》第 {idx}/{page_count} 页（触发原因: {reason}）",
                        )
                    )

                page_records.append(
                    {
                        "idx": idx,
                        "raw_text": raw_text,
                        "table_mds": table_mds,
                        "rel_asset": rel_asset,
                    }
                )
    finally:
        pdfium_doc.close()

    vision_outputs = _run_vision_batch(vision_tasks, llm, config)

    page_sections: list[str] = []
    for rec in page_records:
        idx = int(rec["idx"])
        raw_text = str(rec["raw_text"])
        table_mds = list(rec["table_mds"])
        rel_asset = str(rec["rel_asset"])

        parts: list[str] = [f"<!-- page: {idx} -->", f"## 第 {idx} 页"]
        if raw_text:
            parts.append(raw_text)
        if table_mds:
            parts.append("### 提取表格\n\n" + "\n\n".join(table_mds))
        if rel_asset:
            vision_md = _shift_markdown_headings(vision_outputs.get(f"page_{idx}", ""), shift=3)
            if vision_md:
                parts.append("### 多模态视觉解析\n\n" + vision_md)
            elif not raw_text:
                parts.append("*(扫描页/纯图页，当前离线模式未启用多模态视觉转写)*")
            parts.append(f"![第 {idx} 页原图]({rel_asset})")

        page_sections.append("\n\n".join(parts))

    return ParsedDocument(
        title=title,
        markdown="\n\n".join(page_sections).strip(),
        source_type="pdf",
        page_count=max(page_count, 1),
        assets=assets,
    )


def _parse_docx(
    file_path: Path,
    doc_id: str,
    assets_root: Path,
    config: KBConfig,
    llm: LLMClient | None,
) -> ParsedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = docx.Document(str(file_path))
    title = file_path.stem
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = ((para.style.name if para.style else "") or "").strip()
            lower_style = style_name.lower()
            if lower_style == "title" or style_name == "标题":
                title = text
                blocks.append(f"# {text}")
            elif lower_style.startswith("heading") or style_name.startswith("标题"):
                digits = "".join(ch for ch in style_name if ch.isdigit())
                level = min(max(int(digits) if digits else 2, 1), 6)
                if level == 1 and title == file_path.stem:
                    title = text
                blocks.append(f"{'#' * level} {text}")
            else:
                blocks.append(text)
        elif tag == "tbl":
            tbl = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in tbl.rows]
            tmd = _table_to_markdown(rows)
            if tmd:
                blocks.append(tmd)

    assets: list[str] = []
    seen_hashes: set[str] = set()
    extracted_images: list[tuple[str, int, str]] = []
    vision_tasks: list[tuple[str, bytes | Path, str]] = []
    img_idx = 0

    for part in doc.part.related_parts.values():
        content_type = getattr(part, "content_type", "")
        if content_type.startswith("image/"):
            blob = part.blob
            blob_hash = hashlib.sha256(blob).hexdigest()
            if blob_hash in seen_hashes:
                continue
            seen_hashes.add(blob_hash)

            img_idx += 1
            img_path = assets_root / doc_id / f"img_{img_idx:03d}.png"
            try:
                _save_png_bytes(blob, img_path)
            except Exception as exc:
                logger.warning("Failed to extract docx image %d from %s: %s", img_idx, file_path, exc)
                continue
            rel_asset = to_posix_rel(img_path, config.kb_root)
            assets.append(rel_asset)
            vkey = f"docx_img_{img_idx}"
            extracted_images.append((vkey, img_idx, rel_asset))
            if config.llm.enable_visual_pdf:
                vision_tasks.append((vkey, img_path, f"Word 文档《{title}》内嵌图片 {img_idx}"))

    vision_outputs = _run_vision_batch(vision_tasks, llm, config)
    img_blocks: list[str] = []
    for vkey, idx_num, rel_asset in extracted_images:
        caption = _shift_markdown_headings(vision_outputs.get(vkey, ""), shift=3)
        entry = f"![图片 {idx_num}]({rel_asset})"
        if caption:
            entry = f"{caption}\n\n{entry}"
        img_blocks.append(entry)

    if img_blocks:
        blocks.append("## 文档附图\n\n" + "\n\n".join(img_blocks))

    return ParsedDocument(
        title=title,
        markdown="\n\n".join(blocks).strip(),
        source_type="docx",
        page_count=1,
        assets=assets,
    )


def _parse_pptx(
    file_path: Path,
    doc_id: str,
    assets_root: Path,
    config: KBConfig,
    llm: LLMClient | None,
) -> ParsedDocument:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    prs = Presentation(str(file_path))
    title = file_path.stem
    assets: list[str] = []
    seen_hashes: set[str] = set()
    vision_tasks: list[tuple[str, bytes | Path, str]] = []
    slide_records: list[dict[str, Any]] = []
    img_idx = 0

    for slide_num, slide in enumerate(prs.slides, start=1):
        slide_title = ""
        if slide.shapes.title and slide.shapes.title.text:
            slide_title = slide.shapes.title.text.strip()
            if slide_num == 1 and slide_title:
                title = slide_title

        heading = f"## Slide {slide_num}: {slide_title}" if slide_title else f"## Slide {slide_num}"
        text_blocks: list[str] = [f"<!-- page: {slide_num} -->", heading]
        slide_images: list[tuple[str, str]] = []

        def _extract_shape_image_blob(shape: Any) -> bytes | None:
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                return shape.image.blob
            if shape.shape_type == MSO_SHAPE_TYPE.PLACEHOLDER:
                try:
                    return shape.image.blob
                except (AttributeError, ValueError):
                    return None
            return None

        def _process_shape(shape: Any) -> None:
            nonlocal img_idx
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                for child_shape in getattr(shape, "shapes", ()):
                    _process_shape(child_shape)
                return
            if getattr(shape, "has_text_frame", False):
                txt = shape.text_frame.text.strip()
                if txt and txt != slide_title:
                    text_blocks.append(txt)
            if getattr(shape, "has_table", False):
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                tmd = _table_to_markdown(rows)
                if tmd:
                    text_blocks.append(tmd)
            blob = _extract_shape_image_blob(shape)
            if blob is not None:
                blob_hash = hashlib.sha256(blob).hexdigest()
                if blob_hash in seen_hashes:
                    return
                seen_hashes.add(blob_hash)

                img_idx += 1
                img_path = assets_root / doc_id / f"slide_{slide_num:03d}_img_{img_idx:03d}.png"
                try:
                    _save_png_bytes(blob, img_path)
                    rel_asset = to_posix_rel(img_path, config.kb_root)
                    assets.append(rel_asset)
                    vkey = f"slide_{slide_num}_img_{img_idx}"
                    slide_images.append((vkey, rel_asset))
                    if config.llm.enable_visual_pdf:
                        vision_tasks.append((vkey, img_path, f"PPT《{title}》第 {slide_num} 页配图"))
                except Exception as exc:
                    logger.warning("Failed extracting pptx image on slide %d: %s", slide_num, exc)

        for shape in slide.shapes:
            _process_shape(shape)

        notes_text = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()

        slide_records.append(
            {
                "slide_num": slide_num,
                "text_blocks": text_blocks,
                "slide_images": slide_images,
                "notes_text": notes_text,
            }
        )

    vision_outputs = _run_vision_batch(vision_tasks, llm, config)
    slides_md: list[str] = []
    for rec in slide_records:
        parts = list(rec["text_blocks"])
        snum = rec["slide_num"]
        for vkey, rel_asset in rec["slide_images"]:
            vision_md = _shift_markdown_headings(vision_outputs.get(vkey, ""), shift=3)
            if vision_md:
                parts.append("### 配图解析\n\n" + vision_md)
            parts.append(f"![Slide {snum} 配图]({rel_asset})")
        if rec["notes_text"]:
            parts.append(f"### 演讲备注\n\n{rec['notes_text']}")
        slides_md.append("\n\n".join(parts))

    return ParsedDocument(
        title=title,
        markdown="\n\n".join(slides_md).strip(),
        source_type="pptx",
        page_count=max(len(prs.slides), 1),
        assets=assets,
    )


def _parse_xlsx(file_path: Path) -> ParsedDocument:
    import openpyxl

    max_rows = 500
    max_cols = 30
    wb = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
    sheet_blocks: list[str] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows: list[list[Any]] = []
            truncated = False
            for row in ws.iter_rows(values_only=True):
                if not any(cell is not None and str(cell).strip() for cell in row):
                    continue
                if len(rows) >= max_rows:
                    truncated = True
                    break
                rows.append(list(row[:max_cols]))
                if len(row) > max_cols:
                    truncated = True
            tmd = _table_to_markdown(rows)
            block = f"## 工作表: {sheet_name}\n\n{tmd or '*(空工作表)*'}"
            if truncated:
                block += f"\n\n*(已截断：仅保留前 {max_rows} 非空行 / {max_cols} 列)*"
            sheet_blocks.append(block)
    finally:
        wb.close()

    return ParsedDocument(
        title=file_path.stem,
        markdown="\n\n".join(sheet_blocks).strip(),
        source_type="xlsx",
        page_count=max(len(sheet_blocks), 1),
    )


def _parse_markdown(file_path: Path) -> ParsedDocument:
    raw = read_text_smart(file_path)
    fm, body = split_frontmatter(raw)
    title = str(fm.get("title") or "").strip()
    if not title:
        h1_match = _H1_RE.search(body)
        title = h1_match.group(1).strip() if h1_match else file_path.stem
    return ParsedDocument(
        title=title,
        markdown=body.strip(),
        source_type="markdown",
        page_count=1,
        assets=[str(a) for a in (fm.get("assets") or [])],
        existing_frontmatter=fm,
    )


class _MarkdownHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-Markdown extractor skipping scripts and styles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self._in_pre = False
        self._in_table = False
        self._table_rows: list[list[str]] = []
        self._cur_row: list[str] = []
        self._in_cell = False
        self._cell_buf: list[str] = []
        self._blocks: list[str] = []
        self._cur_buf: list[str] = []
        self._cur_prefix = ""

    def _flush_block(self) -> None:
        text = "".join(self._cur_buf).strip()
        if text:
            if not self._in_pre:
                text = re.sub(r"[ \t\r\n]+", " ", text)
            self._blocks.append(f"{self._cur_prefix}{text}")
        self._cur_buf = []
        self._cur_prefix = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush_block()
            self._cur_prefix = f"{'#' * int(t[1])} "
        elif t == "li":
            self._flush_block()
            self._cur_prefix = "- "
        elif t == "p":
            self._flush_block()
        elif t == "pre":
            self._flush_block()
            self._in_pre = True
        elif t == "table":
            self._flush_block()
            self._in_table = True
            self._table_rows = []
        elif t == "tr" and self._in_table:
            self._cur_row = []
        elif t in ("td", "th") and self._in_table:
            self._in_cell = True
            self._cell_buf = []
        elif t == "br" and not self._in_cell:
            self._cur_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li"):
            self._flush_block()
        elif t == "pre":
            code = "".join(self._cur_buf).strip("\r\n")
            if code:
                max_run = max([2] + [len(m.group(0)) for m in re.finditer(r"`{3,}", code)])
                fence = "`" * (max_run + 1)
                self._blocks.append(f"{fence}\n{code}\n{fence}")
            self._cur_buf = []
            self._in_pre = False
        elif t in ("td", "th") and self._in_cell:
            self._cur_row.append("".join(self._cell_buf).strip())
            self._cell_buf = []
            self._in_cell = False
        elif t == "tr" and self._in_table:
            if self._cur_row:
                self._table_rows.append(self._cur_row)
            self._cur_row = []
        elif t == "table" and self._in_table:
            tmd = _table_to_markdown(self._table_rows)
            if tmd:
                self._blocks.append(tmd)
            self._table_rows = []
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title and not self.title:
            cleaned = re.sub(r"\s+", " ", data).strip()
            if cleaned:
                self.title = cleaned
            return
        if self._in_cell:
            self._cell_buf.append(data)
        else:
            self._cur_buf.append(data)

    def to_markdown(self) -> str:
        self._flush_block()
        return "\n\n".join(self._blocks).strip()


def _parse_html(file_path: Path) -> ParsedDocument:
    raw = read_text_smart(file_path)
    parser = _MarkdownHTMLParser()
    parser.feed(raw)
    parser.close()
    md = parser.to_markdown()
    title = parser.title or file_path.stem
    return ParsedDocument(
        title=title,
        markdown=md or title,
        source_type="html",
        page_count=1,
    )


def _parse_delimited(file_path: Path, delimiter: str) -> ParsedDocument:
    max_rows = 500
    max_cols = 30
    raw = read_text_smart(file_path)
    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    rows: list[list[str]] = []
    truncated = False
    for row in reader:
        if not any(cell.strip() for cell in row):
            continue
        if len(rows) >= max_rows:
            truncated = True
            break
        rows.append(row[:max_cols])
        if len(row) > max_cols:
            truncated = True

    tmd = _table_to_markdown(rows)
    md = f"# {file_path.name}\n\n{tmd or '*(空数据表)*'}"
    if truncated:
        md += f"\n\n*(已截断：仅保留前 {max_rows} 非空行 / {max_cols} 列)*"
    return ParsedDocument(
        title=file_path.stem,
        markdown=md,
        source_type=file_path.suffix.lower().lstrip("."),
        page_count=1,
    )


def _parse_text_or_code(file_path: Path) -> ParsedDocument:
    raw = read_text_smart(file_path).strip()
    ext = file_path.suffix.lower()
    if ext in {".txt", ".log"}:
        return ParsedDocument(
            title=file_path.stem,
            markdown=raw,
            source_type=ext.lstrip("."),
            page_count=1,
        )
    lang = _CODE_LANG_MAP.get(ext, "")
    max_run = max([2] + [len(m.group(0)) for m in re.finditer(r"`{3,}", raw)])
    fence = "`" * (max_run + 1)
    md = f"# {file_path.name}\n\n{fence}{lang}\n{raw}\n{fence}"
    return ParsedDocument(
        title=file_path.name,
        markdown=md,
        source_type="code",
        page_count=1,
    )


def parse_file(
    file_path: Path,
    doc_id: str,
    assets_root: Path,
    config: KBConfig,
    llm: LLMClient | None = None,
) -> ParsedDocument:
    """Dispatch parsing based on file suffix into normalized Markdown."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(file_path, doc_id, assets_root, config, llm)
    if ext == ".docx":
        return _parse_docx(file_path, doc_id, assets_root, config, llm)
    if ext == ".pptx":
        return _parse_pptx(file_path, doc_id, assets_root, config, llm)
    if ext == ".xlsx":
        return _parse_xlsx(file_path)
    if ext in {".html", ".htm"}:
        return _parse_html(file_path)
    if ext == ".csv":
        return _parse_delimited(file_path, ",")
    if ext == ".tsv":
        return _parse_delimited(file_path, "\t")
    if ext in {".md", ".markdown"}:
        return _parse_markdown(file_path)
    if ext in SUPPORTED_EXTENSIONS:
        return _parse_text_or_code(file_path)
    raise ValueError(f"Unsupported file extension: {ext}")
