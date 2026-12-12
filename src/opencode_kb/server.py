"""MCP Server exposing 8 opencode-kb tools via FastMCP (stdio or streamable-http)."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from opencode_kb.config import KBConfig, load_config
from opencode_kb.pipeline import KnowledgeBaseService


def _configure_stderr_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger("opencode_kb")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(handler)
    root.setLevel(level)


def create_mcp_server(
    config: KBConfig | None = None,
    host: str = "127.0.0.1",
    port: int = 8181,
    service: KnowledgeBaseService | None = None,
) -> FastMCP:
    """Create and configure the FastMCP server with the 8 knowledge-base tools."""
    _configure_stderr_logging()
    cfg = config or load_config()
    kb_service = service or KnowledgeBaseService(cfg)

    mcp = FastMCP(
        name="opencode-kb",
        instructions=(
            "个人内网知识库 MCP 服务。宏观/对比问题先调用 kb_browse_wiki；"
            "具体查询调用 kb_search（若命中为空可补充 2~5 个同义词或缩写到 extra_terms），"
            "再结合 kb_read_doc 精读原文（若截断或章节未命中，可依据返回的 available_sections 分段读取）；"
            "需要沉淀或追加排障经验时调用 kb_save_note；入库新文档调用 kb_ingest；"
            "管理与诊断可使用 kb_list_docs、kb_delete 与 kb_status。"
        ),
        host=host,
        port=port,
        streamable_http_path="/mcp",
    )

    @mcp.tool(
        title="浏览知识地图与主题 Wiki",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_browse_wiki(topic: str | None = None, max_chars: int = 25000) -> str:
        """浏览知识库总览 INDEX.md（不传 topic）、标签索引（topic='TAGS'）或指定主题的 Wiki 摘要页。

        Args:
            topic: 可选，不传读取总览 INDEX.md；传 'TAGS' 读取标签索引；传主题名读取对应主题页
            max_chars: 返回最大字符数，默认 25000
        """
        return kb_service.browse_wiki(topic=topic, max_chars=max_chars)

    @mcp.tool(
        title="混合检索知识库",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_search(
        query: str,
        extra_terms: list[str] | None = None,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        top_k: int = 8,
        rerank: bool = True,
    ) -> dict[str, Any]:
        """在知识库中执行 4 路加权混合检索（文档级FTS + 分块BM25 + AND精准增强 + Trigram + 可选重排）。

        Args:
            query: 核心检索问句或关键词
            extra_terms: 可选的 2~5 个中英文同义词、缩写或报错关键字，用于扩充召回
            topic: 可选，限定仅在某个主题下检索
            tag: 可选，限定仅匹配包含该标签的文档或笔记
            only_notes: 可选，为 True 时仅检索个人经验笔记
            top_k: 返回条数上限，夹紧在 [1, 50] 范围，默认 8
            rerank: 是否使用 DeepSeek 进行 Listwise 精排
        """
        if not query or not query.strip():
            return {
                "query": query,
                "extra_terms": extra_terms or [],
                "auto_expanded_terms": [],
                "topic": topic,
                "tag": tag,
                "only_notes": only_notes,
                "total_hits": 0,
                "hits": [],
                "hint": "检索词不能为空，请输入核心关键词，或改用 kb_browse_wiki / kb_list_docs 浏览目录。",
            }
        clamped_top_k = max(1, min(int(top_k), 50))
        return kb_service.search(
            query=query,
            extra_terms=extra_terms,
            topic=topic,
            tag=tag,
            only_notes=only_notes,
            top_k=clamped_top_k,
            rerank=rerank,
        )

    @mcp.tool(
        title="精读文档或笔记原文",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_read_doc(
        doc_id: str,
        section: str | None = None,
        max_chars: int = 30000,
    ) -> dict[str, Any]:
        """按 doc_id（或标题/路径）读取完整 Markdown 原文或指定章节，同时返回 available_sections 与关联截图路径。

        Args:
            doc_id: 文档 ID、相对 md_path 或标题
            section: 可选，指定章节标题或路径（如未命中请从返回的 available_sections 中精确选择）
            max_chars: 单次返回最大字符数，夹紧在 [200, 30000]，默认 30000
        """
        clamped_max_chars = max(200, min(int(max_chars), 30000))
        return kb_service.read_doc(doc_id=doc_id, section=section, max_chars=clamped_max_chars)

    @mcp.tool(
        title="保存或追加经验笔记",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def kb_save_note(
        title: str,
        content: str,
        topic: str | None = None,
        tags: list[str] | None = None,
        mode: str = "overwrite",
    ) -> dict[str, Any]:
        """保存或追加个人经验笔记，并自动摘要建索引与更新 Wiki。

        Args:
            title: 笔记标题
            content: Markdown 正文
            topic: 可选主题；新建笔记默认 '经验沉淀'，mode='append' 且不传时保留原笔记主题
            tags: 可选标签列表
            mode: 写入模式，支持 'overwrite' 或 'append'
        """
        return kb_service.save_note(
            title=title,
            content=content,
            topic=topic,
            tags=tags,
            mode=mode,
        )

    @mcp.tool(
        title="增量解析并入库文档",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_ingest(
        path: str | None = None,
        force: bool = False,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """增量解析并入库指定文件或目录（默认扫描知识库 raw/ 目录）。

        Args:
            path: 可选文件或目录路径，不传则扫描知识库 raw/ 目录
            force: 为 True 时强制重新解析并更新未变更文件
            use_llm: 是否启用 LLM 多模态转写与摘要增强，默认 True
        """
        try:
            return kb_service.ingest_path(target_path=path, force=force, use_llm=use_llm)
        except (FileNotFoundError, ValueError) as exc:
            return {
                "target": str(path or kb_service.config.raw_dir),
                "scanned": 0,
                "ingested": 0,
                "skipped": 0,
                "failed": 1,
                "ingested_doc_ids": [],
                "errors": [{"source_path": str(path or ""), "error": str(exc)}],
            }

    @mcp.tool(
        title="列出文档与笔记元数据",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_list_docs(
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """列出知识库中的文档或笔记元数据，支持按主题、标签或仅笔记过滤。

        Args:
            topic: 可选，按主题精确过滤
            tag: 可选，按标签过滤
            only_notes: 为 True 时仅列出个人经验笔记
            limit: 返回条数上限，默认 50
        """
        return kb_service.list_docs(
            topic=topic,
            tag=tag,
            only_notes=only_notes,
            limit=limit,
        )

    @mcp.tool(
        title="删除文档或笔记条目",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_delete(
        doc_id: str,
        delete_files: bool = False,
    ) -> dict[str, Any]:
        """按精确 doc_id/路径/标题从索引中删除条目；delete_files=True 时同时删除规范 Markdown 与截图资产。

        Args:
            doc_id: 精确的 doc_id、相对 md_path、source_path 或完整标题
            delete_files: 为 True 时一并删除 docs/ 或 notes/ 下的规范文件与资产目录
        """
        return kb_service.delete_doc(doc_id=doc_id, delete_files=delete_files)

    @mcp.tool(
        title="查看知识库统计与诊断状态",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def kb_status() -> dict[str, Any]:
        """查看知识库条目统计、主题分布、分词器/模型状态以及入库失败记录。"""
        return kb_service.status()

    return mcp


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for launching the opencode-kb MCP server."""
    _configure_stderr_logging()

    parser = argparse.ArgumentParser(description="Run opencode-kb MCP server")
    parser.add_argument("--kb-root", help="Knowledge base root directory")
    parser.add_argument("--config", help="Path to kb_config.yaml")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    parser.add_argument("--port", type=int, default=8181, help="HTTP bind port")
    args = parser.parse_args(argv)

    cfg = load_config(kb_root=args.kb_root, config_path=args.config)
    mcp = create_mcp_server(config=cfg, host=args.host, port=args.port)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
