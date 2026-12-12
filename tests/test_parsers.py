"""Tests for pure-PyPI parsers, smart PDF visual routing, parallel vision, and chunker."""

from __future__ import annotations

from pathlib import Path

from conftest import (
    FakeLLMClient,
    write_pdf_with_text_and_image,
    write_sample_docx,
    write_sample_pptx,
    write_sample_xlsx,
    write_scanned_image_pdf,
    write_text_pdf,
)

from opencode_kb.chunker import chunk_markdown
from opencode_kb.config import KBConfig
from opencode_kb.parsers import parse_file


def test_parse_markdown_and_code(temp_kb_config: KBConfig, tmp_path: Path) -> None:
    md_file = tmp_path / "note.md"
    md_file.write_text(
        "---\ntitle: 自定义标题\ntopic: 架构\n---\n\n# 忽略H1\n\n正文内容",
        encoding="utf-8",
    )
    parsed_md = parse_file(md_file, "doc-1", temp_kb_config.assets_dir, temp_kb_config)
    assert parsed_md.title == "自定义标题"
    assert parsed_md.existing_frontmatter["topic"] == "架构"
    assert "正文内容" in parsed_md.markdown

    py_file = tmp_path / "helper.py"
    py_file.write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    parsed_py = parse_file(py_file, "doc-2", temp_kb_config.assets_dir, temp_kb_config)
    assert parsed_py.source_type == "code"
    assert "```python" in parsed_py.markdown


def test_parse_office_formats_and_image_dedup(fake_llm_config: KBConfig, tmp_path: Path) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)

    docx_path = write_sample_docx(tmp_path / "deploy.docx")
    parsed_docx = parse_file(docx_path, "doc-docx", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert parsed_docx.source_type == "docx"
    assert "# 服务部署手册" in parsed_docx.markdown
    assert "| 服务 | 端口 |" in parsed_docx.markdown
    assert len(parsed_docx.assets) == 1
    assert (fake_llm_config.kb_root / parsed_docx.assets[0]).is_file()

    # PPTX with identical logo repeated across 2 slides should deduplicate to 1 extracted image & 1 vision call
    fake_llm.vision_calls.clear()
    pptx_path = write_sample_pptx(tmp_path / "arch.pptx", duplicate_logo=True)
    parsed_pptx = parse_file(pptx_path, "doc-pptx", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert parsed_pptx.source_type == "pptx"
    assert "内网架构演进" in parsed_pptx.markdown
    assert "演讲备注" in parsed_pptx.markdown
    assert len(parsed_pptx.assets) == 1
    assert len(fake_llm.vision_calls) == 1

    xlsx_path = write_sample_xlsx(tmp_path / "codes.xlsx")
    parsed_xlsx = parse_file(xlsx_path, "doc-xlsx", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert parsed_xlsx.source_type == "xlsx"
    assert "ERR_NET_9042" in parsed_xlsx.markdown
    assert "| 错误码 | 含义 | 处理建议 |" in parsed_xlsx.markdown


def test_pdf_smart_visual_filtering_and_parallel_pages(fake_llm_config: KBConfig, tmp_path: Path) -> None:
    fake_llm = FakeLLMClient(fake_llm_config, vision_delay=0.05)

    # 1) Text-only PDF does not trigger vision
    text_pdf = write_text_pdf(
        tmp_path / "manual.pdf",
        [
            "Opencode Intranet Deployment Manual for Pure CPU Environments",
            "This page has plenty of native selectable text exceeding eighty characters easily so vision stays off.",
        ],
    )
    parsed_text = parse_file(text_pdf, "doc-textpdf", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert "Deployment Manual" in parsed_text.markdown
    assert len(fake_llm.vision_calls) == 0

    # 2) Text PDF with tiny 24x24 header logo must NOT trigger vision
    tiny_logo_pdf = write_pdf_with_text_and_image(
        tmp_path / "tiny_logo.pdf",
        lines=[
            "Standard Technical Specification Document With Header Logo Only",
            "Sufficient body text exceeds eighty characters so tiny company header logos are ignored.",
        ],
        draw_image=True,
        draw_w_pt=24.0,
        draw_h_pt=24.0,
    )
    parsed_tiny = parse_file(tiny_logo_pdf, "doc-tinypdf", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert len(parsed_tiny.assets) == 0
    assert len(fake_llm.vision_calls) == 0

    # 3) Text PDF with large diagram (240x160) MUST trigger vision
    diagram_pdf = write_pdf_with_text_and_image(
        tmp_path / "big_diagram.pdf",
        lines=[
            "System Architecture Overview Document With Embedded High Resolution Diagram",
            "Sufficient text accompanies the architecture figure on this page.",
        ],
        draw_image=True,
        draw_w_pt=240.0,
        draw_h_pt=160.0,
    )
    parsed_diag = parse_file(diagram_pdf, "doc-diagpdf", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert len(parsed_diag.assets) == 1
    assert len(fake_llm.vision_calls) == 1

    # 4) Multi-page scanned PDF executes vision calls concurrently
    fake_llm.vision_calls.clear()
    fake_llm.max_observed_vision_workers = 0
    multi_scan = write_scanned_image_pdf(tmp_path / "multi_scan.pdf", pages=4)
    parsed_multi = parse_file(multi_scan, "doc-multiscan", fake_llm_config.assets_dir, fake_llm_config, fake_llm)
    assert parsed_multi.page_count == 4
    assert len(parsed_multi.assets) == 4
    assert len(fake_llm.vision_calls) == 4
    assert fake_llm.max_observed_vision_workers >= 2


def test_chunk_markdown_fences_and_table_header_preservation() -> None:
    # 4-backtick outer fence containing 3-backtick markdown block must NOT split heading detection
    md = (
        "<!-- page: 1 -->\n"
        "# 总览\n\n"
        "````markdown\n"
        "```python\n"
        "# inside code fence not heading\n"
        "x = 1\n"
        "```\n"
        "````\n\n"
        "<!-- page: 2 -->\n"
        "## 配置表\n\n"
        "| 参数 | 默认值 | 说明 |\n"
        "| :--- | :--- | :--- |\n"
        + "\n".join(f"| param_{i} | val_{i} | 这是第 {i} 行配置说明内容用于触发表格拆分 |" for i in range(18))
    )
    chunks = chunk_markdown(md, max_chars=380, overlap_chars=60)
    assert len(chunks) >= 3
    assert chunks[0].section_path == "总览"
    assert chunks[0].page_num == 1

    table_chunks = [c for c in chunks if c.section_path == "总览 > 配置表"]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert "| 参数 | 默认值 | 说明 |" in tc.content
        assert tc.page_num == 2
