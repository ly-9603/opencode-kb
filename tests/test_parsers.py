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

from opencode_kb.chunker import _safe_line_overlap, chunk_markdown
from opencode_kb.config import KBConfig
from opencode_kb.parsers import parse_file, read_text_smart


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


def test_read_text_smart_bom_gb18030_and_fallback(temp_kb_config: KBConfig, tmp_path: Path) -> None:
    # 1) UTF-8 BOM markdown should strip \ufeff so frontmatter parses cleanly
    bom_md = tmp_path / "bom_note.md"
    bom_md.write_bytes(
        "\ufeff---\ntitle: BOM 标题\ntopic: 编码\n---\n\n正文内容包含中文。".encode("utf-8")
    )
    assert not read_text_smart(bom_md).startswith("\ufeff")
    parsed_bom = parse_file(bom_md, "doc-bom", temp_kb_config.assets_dir, temp_kb_config)
    assert parsed_bom.title == "BOM 标题"
    assert parsed_bom.existing_frontmatter["topic"] == "编码"

    # 2) GB18030 / GBK encoded text & code files decode without U+FFFD replacement chars
    gb_txt = tmp_path / "legacy_gbk.txt"
    gb_txt.write_bytes("内网数据库配置说明：主从同步延迟排查。".encode("gb18030"))
    parsed_gb = parse_file(gb_txt, "doc-gb", temp_kb_config.assets_dir, temp_kb_config)
    assert "内网数据库配置说明" in parsed_gb.markdown
    assert "\ufffd" not in parsed_gb.markdown

    # 3) Undecodable binary-ish bytes fall back cleanly via UTF-8 replace
    bad_txt = tmp_path / "corrupt.txt"
    bad_txt.write_bytes(b"\xff\xfe\xfdhello")
    assert "hello" in read_text_smart(bad_txt)


def test_parse_docx_chinese_heading_styles_and_pptx_group_shapes(
    temp_kb_config: KBConfig,
    tmp_path: Path,
) -> None:
    import docx
    from docx.enum.style import WD_STYLE_TYPE
    from pptx import Presentation
    from pptx.util import Inches
    from conftest import write_sample_png_bytes

    # 1) DOCX with Chinese Word heading styles: 标题, 标题 1..4
    docx_path = tmp_path / "cn_headings.docx"
    doc = docx.Document()
    for style_name in ("标题", "标题 1", "标题 2", "标题 3", "标题 4"):
        if style_name not in [s.name for s in doc.styles]:
            doc.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
    doc.add_paragraph("中文文档总标题", style="标题")
    doc.add_paragraph("一级章节", style="标题 1")
    doc.add_paragraph("二级章节", style="标题 2")
    doc.add_paragraph("三级章节", style="标题 3")
    doc.add_paragraph("四级章节", style="标题 4")
    doc.save(str(docx_path))

    parsed_docx = parse_file(docx_path, "doc-cn-docx", temp_kb_config.assets_dir, temp_kb_config)
    assert parsed_docx.title == "中文文档总标题"
    assert "# 中文文档总标题" in parsed_docx.markdown
    assert "# 一级章节" in parsed_docx.markdown
    assert "## 二级章节" in parsed_docx.markdown
    assert "### 三级章节" in parsed_docx.markdown
    assert "#### 四级章节" in parsed_docx.markdown

    # 2) PPTX with nested MSO_SHAPE_TYPE.GROUP containing textbox, table, and picture
    pptx_path = tmp_path / "grouped.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "组合形状测试"

    outer_group = slide.shapes.add_group_shape()
    tb = outer_group.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(4), Inches(1))
    tb.text_frame.text = "组合内文本框内容"

    tbl_shape = slide.shapes.add_table(2, 2, Inches(0.5), Inches(2.5), Inches(4), Inches(1))
    tbl_shape.table.cell(0, 0).text = "节点"
    tbl_shape.table.cell(0, 1).text = "状态"
    tbl_shape.table.cell(1, 0).text = "Worker-A"
    tbl_shape.table.cell(1, 1).text = "Ready"
    # Move graphicFrame table into the group XML to simulate PowerPoint grouped table
    outer_group._element.append(tbl_shape._element)

    inner_group = outer_group.shapes.add_group_shape()
    import io

    inner_group.shapes.add_picture(
        io.BytesIO(write_sample_png_bytes((10, 20, 30))), Inches(5), Inches(1.5), width=Inches(1.5)
    )
    prs.save(str(pptx_path))

    parsed_pptx = parse_file(pptx_path, "doc-grp-pptx", temp_kb_config.assets_dir, temp_kb_config)
    assert "组合内文本框内容" in parsed_pptx.markdown
    assert "| Worker-A | Ready |" in parsed_pptx.markdown
    assert len(parsed_pptx.assets) == 1
    assert (temp_kb_config.kb_root / parsed_pptx.assets[0]).is_file()


def test_chunk_markdown_oversized_paragraph_line_overlap() -> None:
    lines = [f"第{i:02d}行配置项说明：保持跨块上下文连续性内容。" for i in range(12)]
    md = "\n".join(lines)
    chunks = chunk_markdown(md, max_chars=160, overlap_chars=60)
    assert len(chunks) >= 3
    # Consecutive chunks from the same oversized paragraph share overlapping trailing lines
    first_last_line = chunks[0].content.splitlines()[-1]
    assert first_last_line in chunks[1].content
    for ch in chunks:
        assert len(ch.content) <= 160

    # Oversized fenced code blocks preserve balanced opening/closing fences and language tag
    fence_lines = [
        "```python",
        *[f"val_{i} = 'payload_data_item_{i:02d}_value'" for i in range(12)],
        "```",
    ]
    fence_chunks = chunk_markdown("\n".join(fence_lines), max_chars=180, overlap_chars=60)
    assert len(fence_chunks) >= 2
    combined_fence_text = "\n".join(ch.content for ch in fence_chunks)
    for ch in fence_chunks:
        assert len(ch.content) <= 180
        assert ch.content.startswith("```python\n")
        assert ch.content.endswith("\n```")
    for i in range(12):
        assert f"val_{i} = 'payload_data_item_{i:02d}_value'" in combined_fence_text
    assert _safe_line_overlap("foo\n```python", 60) == ""

    # Table separator line inside an oversized block must not leak into overlap
    mixed_lines = [
        "line_alpha_001_content_padding_xxxxxxxxxxxx",
        "| col_a | col_b |",
        "| :--- | :--- |",
        "line_beta_002_content_padding_yyyyyyyyyyyyy",
        "line_gamma_003_content_padding_zzzzzzzzzzzz",
    ]
    mixed_chunks = chunk_markdown("\n".join(mixed_lines), max_chars=110, overlap_chars=50)
    assert len(mixed_chunks) >= 2
    for ch in mixed_chunks[1:]:
        assert not ch.content.startswith("| :---")


def test_v22_html_csv_tsv_xlsx_pptx_placeholder_and_pdf_heading_shift(
    temp_kb_config: KBConfig,
    tmp_path: Path,
) -> None:
    import io
    import openpyxl
    from conftest import write_sample_png_bytes
    from pptx import Presentation
    from pptx.util import Inches
    from opencode_kb.pipeline import KnowledgeBaseService

    # 1) HTML extraction strips script/style and preserves title, headings, tables, code
    html_path = tmp_path / "manual.html"
    html_path.write_text(
        "<html><head><title>网关配置指南</title><style>.x{color:red}</style>"
        "<script>alert(1)</script></head><body><h1>入口配置</h1>"
        "<p>设置超时时间。</p><pre>timeout = 30</pre>"
        "<table><tr><th>参数</th><th>默认值</th></tr><tr><td>port</td><td>8182</td></tr></table>"
        "</body></html>",
        encoding="utf-8",
    )
    parsed_html = parse_file(html_path, "doc-html", temp_kb_config.assets_dir, temp_kb_config)
    assert parsed_html.title == "网关配置指南"
    assert "alert(1)" not in parsed_html.markdown
    assert "# 入口配置" in parsed_html.markdown
    assert "| port | 8182 |" in parsed_html.markdown

    # 2) CSV & TSV extraction
    csv_path = tmp_path / "errors.csv"
    csv_path.write_text("code,desc\nERR_9042,网关超时\n", encoding="utf-8")
    tsv_path = tmp_path / "nodes.tsv"
    tsv_path.write_text("node\tstatus\nnode-1\tReady\n", encoding="utf-8")
    assert "| ERR_9042 | 网关超时 |" in parse_file(csv_path, "d-csv", temp_kb_config.assets_dir, temp_kb_config).markdown
    assert "| node-1 | Ready |" in parse_file(tsv_path, "d-tsv", temp_kb_config.assets_dir, temp_kb_config).markdown

    # 3) Dynamic 5-backtick code fence when raw code already contains ````
    code_path = tmp_path / "nested.md"
    code_path.write_text("placeholder", encoding="utf-8")
    fences_py = tmp_path / "fences.py"
    fences_py.write_text('doc = """\n````\ninner\n````\n"""', encoding="utf-8")
    parsed_py = parse_file(fences_py, "d-py", temp_kb_config.assets_dir, temp_kb_config)
    assert "`````python\n" in parsed_py.markdown
    assert parsed_py.markdown.endswith("\n`````")

    # 4) XLSX skips leading empty rows cleanly without wasting row budget
    xlsx_path = tmp_path / "sparse.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    for _ in range(10):
        ws.append([None, None])
    ws.append(["Key", "Val"])
    ws.append(["alpha", "100"])
    wb.save(str(xlsx_path))
    parsed_xlsx = parse_file(xlsx_path, "d-xlsx", temp_kb_config.assets_dir, temp_kb_config)
    assert "| alpha | 100 |" in parsed_xlsx.markdown

    # 5) PPTX Picture Placeholder extraction (Picture with Caption layout idx=8 when available)
    pptx_ph = tmp_path / "placeholder.pptx"
    prs = Presentation()
    pic_layout = next(
        (lay for lay in prs.slide_layouts if any(getattr(ph.placeholder_format, "type", None) == 18 for ph in lay.placeholders)),
        None,
    )
    if pic_layout is not None:
        slide = prs.slides.add_slide(pic_layout)
        for ph in slide.placeholders:
            if getattr(ph.placeholder_format, "type", None) == 18:
                ph.insert_picture(io.BytesIO(write_sample_png_bytes((20, 40, 60))))
                break
    else:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_picture(io.BytesIO(write_sample_png_bytes((20, 40, 60))), Inches(1), Inches(1))
    prs.save(str(pptx_ph))
    parsed_ph = parse_file(pptx_ph, "doc-ph-pptx", temp_kb_config.assets_dir, temp_kb_config)
    assert len(parsed_ph.assets) == 1

    # 6) PDF vision markdown headings demoted so section extraction for "第 1 页" stays intact
    class _HeadingVisionLLM(FakeLLMClient):
        def vision_page_to_markdown(self, image_bytes: bytes, context_hint: str = "") -> str:
            return "# 视觉识别顶级标题\n\n第1页真实架构细节内容"

    temp_kb_config.llm.disabled = False
    temp_kb_config.llm.base_url = "http://mock.local/v1"
    temp_kb_config.llm.api_key = "mock-key"
    pdf_path = write_scanned_image_pdf(temp_kb_config.raw_dir / "vision_hdr.pdf")
    svc = KnowledgeBaseService(temp_kb_config, llm=_HeadingVisionLLM(temp_kb_config))
    svc.init_workspace()
    res = svc.ingest_path(pdf_path, use_llm=True)
    doc_id = res["ingested_doc_ids"][0]
    page_read = svc.read_doc(doc_id, section="第 1 页")
    assert page_read["section_found"] is True
    assert "第1页真实架构细节内容" in page_read["content"]
    assert "#### 视觉识别顶级标题" in page_read["content"]
