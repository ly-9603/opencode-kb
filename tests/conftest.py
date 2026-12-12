"""Shared offline fixtures and programmatic document generators for opencode-kb tests."""

from __future__ import annotations

import io
import time
import threading
from pathlib import Path
from typing import Any

import docx
import openpyxl
import pytest
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches

from opencode_kb.config import EmbeddingHookConfig, KBConfig, LLMConfig
from opencode_kb.llm_client import DocumentEnrichment, LLMClient


class FakeLLMClient(LLMClient):
    """Deterministic in-memory LLM double recording multimodal, enrich, expand, embed, and rerank calls."""

    def __init__(
        self,
        config: KBConfig,
        *,
        fail_rerank: bool = False,
        expand_terms: list[str] | None = None,
        vision_delay: float = 0.0,
    ) -> None:
        super().__init__(config)
        self.vision_calls: list[dict[str, Any]] = []
        self.enrich_calls: list[dict[str, Any]] = []
        self.rerank_calls: list[dict[str, Any]] = []
        self.expand_calls: list[str] = []
        self.embed_calls: list[list[str]] = []
        self.fail_rerank = fail_rerank
        self._expand_terms = list(expand_terms or [])
        self._vision_delay = vision_delay
        self._lock = threading.Lock()
        self.active_vision_workers = 0
        self.max_observed_vision_workers = 0

    def is_available(self) -> bool:
        return not self.llm_config.disabled

    def vision_page_to_markdown(self, image_bytes: bytes, context_hint: str = "") -> str:
        with self._lock:
            self.active_vision_workers += 1
            if self.active_vision_workers > self.max_observed_vision_workers:
                self.max_observed_vision_workers = self.active_vision_workers
            self.vision_calls.append({"size": len(image_bytes), "hint": context_hint})
        try:
            if self._vision_delay > 0:
                time.sleep(self._vision_delay)
            return (
                "#### 图表转录\n\n"
                "该页面展示了网关到向量检索节点的数据流向（Gateway -> Retriever）。\n\n"
                "```mermaid\nflowchart LR\n  Gateway --> Retriever\n```"
            )
        finally:
            with self._lock:
                self.active_vision_workers -= 1

    def enrich_document(
        self,
        title: str,
        content: str,
        existing_topics: list[str] | None = None,
        default_topic: str = "未分类",
        default_tags: list[str] | None = None,
    ) -> DocumentEnrichment:
        self.enrich_calls.append(
            {"title": title, "existing_topics": list(existing_topics or []), "len": len(content)}
        )
        synonyms = (
            ["容器内存打满", "OutOfMemory", "Pod被杀"]
            if "OOM" in content or "oom" in content.lower()
            else ["内网规范", "检索别名"]
        )
        questions = [f"如何解决{title}相关问题？", f"{title}的核心步骤是什么？"]
        return DocumentEnrichment(
            title=title,
            topic=default_topic if default_topic != "未分类" else "运维架构",
            tags=list(dict.fromkeys([*(default_tags or []), "AI增强"])),
            summary=f"关于《{title}》的核心技术总结与实操步骤。",
            synonyms=synonyms,
            hypothetical_questions=questions,
        )

    def expand_query(self, query: str) -> list[str]:
        self.expand_calls.append(query)
        return list(self._expand_terms)

    def rerank_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        self.rerank_calls.append({"query": query, "count": len(candidates)})
        if self.fail_rerank:
            return candidates[:top_k]
        reordered = [dict(item, reranked=True) for item in reversed(candidates)]
        return reordered[:top_k]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.is_embedding_available():
            return []
        self.embed_calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            v = [
                1.0 if ("语义" in low or "向量" in low or "vector" in low) else 0.1,
                1.0 if ("内存" in low or "oom" in low or "cgroup" in low) else 0.1,
                1.0 if ("网关" in low or "gateway" in low or "9042" in low) else 0.1,
                0.2,
            ]
            vectors.append(v)
        return vectors


def write_text_pdf(dest: Path, lines: list[str]) -> Path:
    """Create a minimal valid single-page PDF 1.4 containing extractable ASCII text."""
    return write_pdf_with_text_and_image(dest, lines=lines, draw_image=False)


def write_pdf_with_text_and_image(
    dest: Path,
    *,
    lines: list[str],
    draw_image: bool = True,
    draw_w_pt: float = 200.0,
    draw_h_pt: float = 120.0,
) -> Path:
    """Create a valid PDF 1.4 containing text and an optional sized RGB image XObject."""
    ops: list[str] = ["BT", "/F1 12 Tf", "72 740 Td", "16 TL"]
    for idx, line in enumerate(lines):
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            ops.append(f"({safe}) Tj")
        else:
            ops.append(f"T* ({safe}) Tj")
    ops.append("ET")
    if draw_image:
        ops.append(f"q {draw_w_pt:.1f} 0 0 {draw_h_pt:.1f} 72 500 cm /Im1 Do Q")
    stream_bytes = "\n".join(ops).encode("latin-1")

    xobj_res = " /XObject << /Im1 6 0 R >>" if draw_image else ""
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >>{xobj_res} >> >>\nendobj\n"
        ).encode("ascii"),
        (
            f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    if draw_image:
        img_w, img_h = 4, 4
        rgb_bytes = bytes([40, 120, 220] * (img_w * img_h))
        objects.append(
            (
                f"6 0 obj\n<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(rgb_bytes)} >>\nstream\n"
            ).encode("ascii")
            + rgb_bytes
            + b"\nendstream\nendobj\n"
        )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(buf.getvalue())
    return dest


def write_scanned_image_pdf(dest: Path, pages: int = 1) -> Path:
    """Create a 1+ page image-only PDF to trigger pypdfium2 + multimodal vision routing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    imgs: list[Image.Image] = []
    for i in range(pages):
        img = Image.new("RGB", (640, 360), color="white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((40, 40, 260, 140), outline="black", width=3)
        draw.rectangle((380, 40, 600, 140), outline="black", width=3)
        draw.line((260, 90, 380, 90), fill="black", width=3)
        draw.text((60, 180), f"Diagram Page {i + 1}", fill="black")
        imgs.append(img)
    imgs[0].save(
        str(dest),
        "PDF",
        resolution=100.0,
        save_all=len(imgs) > 1,
        append_images=imgs[1:],
    )
    return dest


def write_sample_png_bytes(color: tuple[int, int, int] = (240, 245, 255)) -> bytes:
    img = Image.new("RGB", (120, 80), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 110, 70), outline="blue", width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def write_sample_docx(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = docx.Document()
    doc.add_heading("服务部署手册", level=1)
    doc.add_paragraph("本手册介绍内网服务在 Linux 与 Windows 上的部署要点。")
    doc.add_heading("端口规划", level=2)
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "服务"
    tbl.cell(0, 1).text = "端口"
    tbl.cell(1, 0).text = "MCP-HTTP"
    tbl.cell(1, 1).text = "8181"
    img_bytes = write_sample_png_bytes()
    doc.add_picture(io.BytesIO(img_bytes), width=Inches(1.5))
    doc.save(str(dest))
    return dest


def write_sample_pptx(dest: Path, *, duplicate_logo: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    logo_bytes = write_sample_png_bytes()

    slide1 = prs.slides.add_slide(prs.slide_layouts[1])
    slide1.shapes.title.text = "内网架构演进"
    slide1.placeholders[1].text = "采用零权重 MCP 协议连接 opencode 与 DeepSeek。"
    slide1.notes_slide.notes_text_frame.text = "演讲备注：重点强调完全纯 PyPI 无外部权重。"
    slide1.shapes.add_picture(io.BytesIO(logo_bytes), Inches(1), Inches(3), width=Inches(2))

    if duplicate_logo:
        slide2 = prs.slides.add_slide(prs.slide_layouts[1])
        slide2.shapes.title.text = "第二页"
        slide2.placeholders[1].text = "相同页脚 Logo 应当被 SHA-256 去重。"
        slide2.shapes.add_picture(io.BytesIO(logo_bytes), Inches(1), Inches(3), width=Inches(2))

    prs.save(str(dest))
    return dest


def write_sample_xlsx(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "错误码字典"
    ws.append(["错误码", "含义", "处理建议"])
    ws.append(["ERR_NET_9042", "网关上游超时", "检查内网白名单和超时配置"])
    wb.save(str(dest))
    wb.close()
    return dest


@pytest.fixture
def temp_kb_config(tmp_path: Path) -> KBConfig:
    return KBConfig(
        kb_root=tmp_path / "my-kb",
        llm=LLMConfig(
            base_url="http://127.0.0.1:9999/v1",
            api_key="test-key",
            model="DeepSeek-V4.1-Flash-1017",
            retry_backoff_seconds=0.0,
            disabled=True,
        ),
    )


@pytest.fixture
def fake_llm_config(tmp_path: Path) -> KBConfig:
    return KBConfig(
        kb_root=tmp_path / "my-kb-llm",
        llm=LLMConfig(
            base_url="http://127.0.0.1:9999/v1",
            api_key="test-key",
            model="DeepSeek-V4.1-Flash-1017",
            retry_backoff_seconds=0.0,
            disabled=False,
        ),
    )


@pytest.fixture
def embedding_kb_config(tmp_path: Path) -> KBConfig:
    return KBConfig(
        kb_root=tmp_path / "my-kb-vec",
        llm=LLMConfig(
            base_url="http://127.0.0.1:9999/v1",
            api_key="test-key",
            model="DeepSeek-V4.1-Flash-1017",
            retry_backoff_seconds=0.0,
            disabled=False,
        ),
        embedding=EmbeddingHookConfig(
            enabled=True,
            api_url="http://127.0.0.1:9998/v1",
            model="bge-m3-internal",
        ),
    )
