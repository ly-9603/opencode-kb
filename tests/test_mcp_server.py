"""Tests for 8-tool FastMCP registration, invocation, and stdio stdout hygiene."""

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
        "kb_save_note",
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
