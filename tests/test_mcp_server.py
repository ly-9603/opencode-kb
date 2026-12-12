"""Tests for 10-tool FastMCP registration, annotations, resources, prompts, and stdio stdout hygiene."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from conftest import FakeLLMClient

from opencode_kb.config import KBConfig
from opencode_kb.pipeline import KnowledgeBaseService
from opencode_kb.server import create_mcp_server


def _unwrap_text(result: Any) -> str:
    blocks = result[0] if isinstance(result, tuple) else result
    return blocks[0].text


def test_mcp_server_8_tools_and_stdout_hygiene(fake_llm_config: KBConfig, capsys) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()

    (fake_llm_config.raw_dir / "sample.txt").write_text(
        "内网纯 PyPI 安装验证文本。",
        encoding="utf-8",
    )

    mcp = create_mcp_server(config=fake_llm_config, service=service)
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}

    assert tool_names == {
        "kb_browse_wiki",
        "kb_search",
        "kb_read_doc",
        "kb_read_asset",
        "kb_save_note",
        "kb_update_doc",
        "kb_ingest",
        "kb_list_docs",
        "kb_delete",
        "kb_status",
    }

    ingest_res = asyncio.run(mcp.call_tool("kb_ingest", {}))
    ingest_data = json.loads(_unwrap_text(ingest_res))
    assert ingest_data["ingested"] == 1

    save_res = asyncio.run(
        mcp.call_tool(
            "kb_save_note",
            {
                "title": "FastMCP stdio 注意事项",
                "content": "## 核心规则\nMCP stdio 模式下严禁向 stdout 打印日志。",
                "topic": "MCP开发",
                "tags": ["mcp", "stdio"],
            },
        )
    )
    saved = json.loads(_unwrap_text(save_res))
    assert saved["topic"] == "MCP开发"

    # Append via MCP tool
    append_res = asyncio.run(
        mcp.call_tool(
            "kb_save_note",
            {
                "title": "FastMCP stdio 注意事项",
                "content": "Windows 下也同样适用。",
                "topic": "MCP开发",
                "tags": ["windows"],
                "mode": "append",
            },
        )
    )
    appended = json.loads(_unwrap_text(append_res))
    assert appended["mode"] == "append"

    list_res = asyncio.run(mcp.call_tool("kb_list_docs", {"tag": "windows", "only_notes": True}))
    list_data = json.loads(_unwrap_text(list_res))
    assert list_data["total"] == 1

    search_res = asyncio.run(
        mcp.call_tool(
            "kb_search",
            {"query": "stdout 打印日志", "tag": "stdio", "rerank": False},
        )
    )
    search_data = json.loads(_unwrap_text(search_res))
    assert search_data["total_hits"] >= 1
    doc_id = search_data["hits"][0]["doc_id"]

    read_res = asyncio.run(
        mcp.call_tool("kb_read_doc", {"doc_id": doc_id, "section": "核心规则"})
    )
    read_data = json.loads(_unwrap_text(read_res))
    assert read_data["found"] is True
    assert "严禁向 stdout" in read_data["content"]

    wiki_res = asyncio.run(mcp.call_tool("kb_browse_wiki", {"topic": "TAGS"}))
    assert "#stdio" in _unwrap_text(wiki_res)

    del_res = asyncio.run(mcp.call_tool("kb_delete", {"doc_id": doc_id, "delete_files": True}))
    del_data = json.loads(_unwrap_text(del_res))
    assert del_data["deleted"] is True

    status_res = asyncio.run(mcp.call_tool("kb_status", {}))
    status_data = json.loads(_unwrap_text(status_res))
    assert status_data["total_docs"] == 1
    assert status_data["total_notes"] == 0

    captured = capsys.readouterr()
    assert captured.out == ""


def test_mcp_tool_annotations_and_boundary_behaviors(fake_llm_config: KBConfig) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()

    mcp = create_mcp_server(config=fake_llm_config, service=service)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert len(tools) == 10

    readonly_tools = {
        "kb_browse_wiki",
        "kb_search",
        "kb_read_doc",
        "kb_read_asset",
        "kb_list_docs",
        "kb_status",
    }
    for name, tool in tools.items():
        assert tool.title, f"{name} missing title"
        assert tool.annotations is not None, f"{name} missing annotations"
        assert tool.annotations.openWorldHint is False
        if name in readonly_tools:
            assert tool.annotations.readOnlyHint is True
            assert tool.annotations.destructiveHint is False
            assert tool.annotations.idempotentHint is True
        elif name == "kb_save_note":
            assert tool.annotations.readOnlyHint is False
            assert tool.annotations.destructiveHint is False
            assert tool.annotations.idempotentHint is False
        elif name in {"kb_ingest", "kb_update_doc"}:
            assert tool.annotations.readOnlyHint is False
            assert tool.annotations.destructiveHint is False
            assert tool.annotations.idempotentHint is True
        elif name == "kb_delete":
            assert tool.annotations.readOnlyHint is False
            assert tool.annotations.destructiveHint is True
            assert tool.annotations.idempotentHint is True

    # kb_save_note: omitted topic in append mode preserves existing topic
    first = json.loads(
        _unwrap_text(
            asyncio.run(
                mcp.call_tool(
                    "kb_save_note",
                    {
                        "title": "内网代理配置",
                        "content": "## 配置步骤\n设置 HTTPS_PROXY。",
                        "topic": "网络基建",
                    },
                )
            )
        )
    )
    assert first["topic"] == "网络基建"

    appended = json.loads(
        _unwrap_text(
            asyncio.run(
                mcp.call_tool(
                    "kb_save_note",
                    {
                        "title": "内网代理配置",
                        "content": "补充 NO_PROXY 白名单。",
                        "mode": "append",
                    },
                )
            )
        )
    )
    assert appended["topic"] == "网络基建"

    # kb_ingest: missing path returns structured error JSON and supports use_llm=False
    bad_ingest = json.loads(
        _unwrap_text(
            asyncio.run(
                mcp.call_tool(
                    "kb_ingest",
                    {"path": str(fake_llm_config.kb_root / "missing.pdf"), "use_llm": False},
                )
            )
        )
    )
    assert bad_ingest["failed"] == 1
    assert bad_ingest["ingested"] == 0
    assert len(bad_ingest["errors"]) == 1

    # kb_search: empty query returns total_hits=0 and hint; out-of-range top_k is clamped safely
    empty_search = json.loads(
        _unwrap_text(asyncio.run(mcp.call_tool("kb_search", {"query": "   "})))
    )
    assert empty_search["total_hits"] == 0
    assert "hint" in empty_search

    clamped_search = json.loads(
        _unwrap_text(
            asyncio.run(
                mcp.call_tool("kb_search", {"query": "HTTPS_PROXY", "top_k": 999, "rerank": False})
            )
        )
    )
    assert clamped_search["total_hits"] >= 1

    # kb_read_doc: missing section returns hint; small max_chars clamps cleanly (>=200)
    missing_sec = json.loads(
        _unwrap_text(
            asyncio.run(
                mcp.call_tool(
                    "kb_read_doc",
                    {"doc_id": first["doc_id"], "section": "不存在", "max_chars": 10},
                )
            )
        )
    )
    assert missing_sec["found"] is True
    assert missing_sec["section_found"] is False
    assert "hint" in missing_sec


def test_mcp_v22_read_asset_update_doc_resources_and_prompts(
    fake_llm_config: KBConfig,
    tmp_path: Path,
) -> None:
    from conftest import write_scanned_image_pdf

    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()

    pdf_path = write_scanned_image_pdf(fake_llm_config.raw_dir / "diagram.pdf")
    ingest_res = service.ingest_path(pdf_path, use_llm=False)
    doc_id = ingest_res["ingested_doc_ids"][0]
    read_doc = service.read_doc(doc_id)
    asset_rel = read_doc["assets"][0]

    mcp = create_mcp_server(config=fake_llm_config, service=service)

    # 1) kb_read_asset returns multimodal image content and blocks traversal
    img_blocks = asyncio.run(mcp.call_tool("kb_read_asset", {"asset_path": asset_rel}))
    blocks = img_blocks[0] if isinstance(img_blocks, tuple) else img_blocks
    assert blocks[0].type == "image"
    assert len(blocks[0].data) > 20

    import pytest
    with pytest.raises(Exception):
        asyncio.run(mcp.call_tool("kb_read_asset", {"asset_path": "../../kb_config.yaml"}))

    # 2) kb_update_doc updates topic, tags, and summary and syncs Wiki
    upd = json.loads(
        _unwrap_text(
            asyncio.run(
                mcp.call_tool(
                    "kb_update_doc",
                    {
                        "doc_id": doc_id,
                        "topic": "系统架构",
                        "tags": ["diagram", "topology"],
                        "summary": "更新后的系统架构图摘要。",
                    },
                )
            )
        )
    )
    assert upd["updated"] is True
    assert upd["topic"] == "系统架构"
    assert "系统架构" in upd["md_path"]

    # 3) Read-only kb:// resources
    res_uris = {str(r.uri) for r in asyncio.run(mcp.list_resources())}
    assert {"kb://wiki/index", "kb://wiki/tags"}.issubset(res_uris)
    idx_content = asyncio.run(mcp.read_resource("kb://wiki/index"))
    assert "系统架构" in str(list(idx_content)[0].content)
    doc_res = asyncio.run(mcp.read_resource(f"kb://doc/{doc_id}"))
    assert "扫描页/纯图页" in str(list(doc_res)[0].content)

    # 4) Prompts
    prompt_names = {p.name for p in asyncio.run(mcp.list_prompts())}
    assert {"kb_research_topic", "kb_capture_troubleshooting_note"}.issubset(prompt_names)
    prompt_msg = asyncio.run(mcp.get_prompt("kb_research_topic", {"question": "架构图规范"}))
    assert "kb_read_asset" in str(prompt_msg.messages[0].content)
