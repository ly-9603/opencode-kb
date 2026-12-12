"""500-document scale latency benchmark and 10-query retrieval quality evaluation."""

from __future__ import annotations

import statistics
import time

from opencode_kb.config import KBConfig
from opencode_kb.search import HybridSearcher
from opencode_kb.storage import KBStorage
from opencode_kb.tokenizer import HybridTokenizer


def test_500_doc_scale_latency_and_retrieval_quality(temp_kb_config: KBConfig) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()

    # 1) Seed 10 targeted benchmark ground-truth documents + 490 realistic distractors = 500 docs
    benchmark_docs = [
        (
            "bm-k8s-oom",
            "Kubernetes Pod OOM 内存打满排查",
            "运维",
            ["k8s", "oom"],
            "排查 ExitCode 137 与 cgroup memory limit 内存溢出。",
            "容器内存溢出, OutOfMemory, Pod被杀",
            "为什么容器运行中突然被内核 OOM Killer 杀掉？",
            "当容器内存使用超出 limits 设置时触发 cgroup OOM Killer，退出码为 137。",
        ),
        (
            "bm-gateway-err",
            "内网网关错误码 ERR_NET_9042",
            "网络",
            ["gateway", "timeout"],
            "解决 API 网关上游模型超时问题。",
            "网关超时, 上游断开",
            "ERR_NET_9042 错误码如何处理？",
            "错误码 ERR_NET_9042 表示内网网关转发请求到后端推理服务超时。",
        ),
        (
            "bm-sqlite-wal",
            "SQLite WAL 并发锁优化指南",
            "数据库",
            ["sqlite", "performance"],
            "通过 WAL 模式与 short connection 解决 Windows 文件锁定。",
            "database is locked, 写锁冲突",
            "Windows 下如何避免 SQLite 文件被占用报错？",
            "启用 PRAGMA journal_mode=WAL 并及时 close 连接可防止 Windows 锁冲突。",
        ),
        (
            "bm-camel-code",
            "DeepSeek 客户端 CamelCase 鉴权模块",
            "研发",
            ["python", "auth"],
            "解析 maxMapCount 与 DeepSeekAuthProvider 令牌刷新逻辑。",
            "认证刷新, 令牌轮换",
            "DeepSeekAuthProvider 类位于哪个模块？",
            "函数 refreshTokenWithBackoff 负责在 429 限流时自动指数退避重试。",
        ),
        (
            "bm-pdf-vision",
            "扫描版 PDF 与架构图多模态路由规范",
            "文档解析",
            ["pdf", "vision"],
            "过滤页眉小 Logo 并对大图与矢量流程图开启多模态渲染。",
            "OCR识别, 流程图转Mermaid",
            "为什么小 Logo 不需要送去多模态模型？",
            "通过 min_image_width 与 min_vector_primitives 自动忽略页眉页脚装饰小图。",
        ),
        (
            "bm-mcp-stdio",
            "FastMCP stdio 管道防污染规范",
            "MCP",
            ["mcp", "stdio"],
            "禁止向 stdout 输出任何日志以保证 JSON-RPC 协议帧完整。",
            "标准输出污染, JSONRPC解析失败",
            "为什么 MCP 服务端只能写日志到 stderr？",
            "任何 print 到 stdout 的调试信息都会破坏 MCP 客户端的 JSON-RPC 解析。",
        ),
        (
            "bm-thermal-island",
            "HBM Base Die 局部微隔热岛热解耦结构",
            "硬件散热",
            ["hbm", "thermal"],
            "利用局部微隔热岛配合面内热波导降低垂直热串扰。",
            "三维定向热解耦, 热串扰抑制",
            "微隔热岛和边缘爬升墙如何协同散热？",
            "局部微隔热岛阻断垂直向下热流，由面内高导热波导将热量引向边缘爬升墙。",
        ),
        (
            "bm-wsl-config",
            "Windows Docker Desktop WSL2 内存配置",
            "运维",
            ["windows", "wsl2"],
            "通过 .wslconfig 限制 WSL2 虚拟机内存防止宿主卡死。",
            "vmmem占用过高, 内存限制",
            "如何限制 Windows 上 vmmem 进程的内存占用？",
            "在用户目录创建 .wslconfig 并设置 memory=12GB 和 processors=4 即可限制资源。",
        ),
        (
            "bm-pg-age",
            "PostgreSQL Apache AGE 图扩展选型",
            "数据库",
            ["postgres", "graph"],
            "对比 KuzuDB 归档后的替代图数据库方案。",
            "GraphRAG图库, Cypher查询",
            "KuzuDB 停更后在 PostgreSQL 里用什么做图查询？",
            "Apache AGE 基于 Apache 2.0 协议在 PostgreSQL 中原生提供 openCypher 查询。",
        ),
        (
            "bm-note-append",
            "个人知识库增量追加与 Wiki 自动索引",
            "工作流",
            ["wiki", "notes"],
            "支持 overwrite 与 append 两种笔记落盘模式。",
            "经验沉淀, 追加笔记",
            "如何把新的排障步骤追加到已有经验笔记后面？",
            "调用 kb_save_note 时传入 mode='append' 即可保留原正文并追加时间戳分节。",
        ),
    ]

    for doc_id, title, topic, tags, summary, synonyms, questions, body in benchmark_docs:
        doc_rec = {
            "doc_id": doc_id,
            "source_path": f"raw/{doc_id}.md",
            "md_path": f"docs/{topic}/{doc_id}.md",
            "source_type": "markdown",
            "content_hash": f"hash-{doc_id}",
            "title": title,
            "topic": topic,
            "tags": tags,
            "summary": summary,
            "synonyms": synonyms,
            "hypothetical_questions": questions,
            "word_count": len(body),
            "page_count": 1,
            "assets": [],
            "is_note": False,
        }
        storage.upsert_document(
            doc_rec,
            [
                {
                    "chunk_index": 0,
                    "section_path": "核心内容",
                    "page_num": 1,
                    "content": body,
                    "section_tok": tok.tokenize_for_index("核心内容"),
                    "content_tok": tok.tokenize_for_index(body),
                }
            ],
            {
                "title_tok": tok.tokenize_for_index(title),
                "tags_tok": tok.tokenize_for_index(" ".join(tags)),
                "summary_tok": tok.tokenize_for_index(summary),
                "synonyms_tok": tok.tokenize_for_index(synonyms),
                "questions_tok": tok.tokenize_for_index(questions),
            },
        )

    # Seed 490 realistic synthetic distractor documents
    for i in range(490):
        did = f"dist-{i:03d}"
        topic = ("架构", "测试", "日常周报", "前端", "安全")[i % 5]
        title = f"常规业务模块说明文档 #{i}"
        body = (
            f"这是第 {i} 份内网常规业务迭代记录，涵盖接口联调、日志归档、权限校验与发布检查清单。"
            f"服务编号 svc_mod_{i} 运行在标准微服务集群上，无特殊异常。"
        )
        storage.upsert_document(
            {
                "doc_id": did,
                "source_path": f"raw/{did}.md",
                "md_path": f"docs/{topic}/{did}.md",
                "source_type": "markdown",
                "content_hash": f"hash-{did}",
                "title": title,
                "topic": topic,
                "tags": ["general"],
                "summary": f"常规模块 svc_mod_{i} 日常说明。",
                "synonyms": "常规发布, 日常联调",
                "hypothetical_questions": f"svc_mod_{i} 如何常规发布？",
                "word_count": len(body),
                "page_count": 1,
                "assets": [],
                "is_note": False,
            },
            [
                {
                    "chunk_index": 0,
                    "section_path": "常规说明",
                    "page_num": 1,
                    "content": body,
                    "section_tok": tok.tokenize_for_index("常规说明"),
                    "content_tok": tok.tokenize_for_index(body),
                }
            ],
            {
                "title_tok": tok.tokenize_for_index(title),
                "tags_tok": "general",
                "summary_tok": tok.tokenize_for_index(f"常规模块 svc_mod_{i} 日常说明。"),
                "synonyms_tok": tok.tokenize_for_index("常规发布, 日常联调"),
                "questions_tok": tok.tokenize_for_index(f"svc_mod_{i} 如何常规发布？"),
            },
        )

    storage.optimize()
    assert storage.get_stats()["total_entries"] == 500

    searcher = HybridSearcher(storage, tok, temp_kb_config, llm=None)

    # 2) Run 10-query quality + latency benchmark
    eval_suite: list[tuple[str, str | None, str]] = [
        ("K8s内存溢出怎么办", None, "bm-k8s-oom"),
        ("NET_9042", None, "bm-gateway-err"),
        ("Windows 下 database is locked 怎么解决", None, "bm-sqlite-wal"),
        ("refreshTokenWithBackoff", None, "bm-camel-code"),
        ("为什么小 Logo 不送多模态", None, "bm-pdf-vision"),
        ("JSONRPC解析失败 标准输出污染", None, "bm-mcp-stdio"),
        ("面内热波导和边缘爬升墙", None, "bm-thermal-island"),
        ("vmmem占用过高如何限制", None, "bm-wsl-config"),
        ("KuzuDB 归档后 PostgreSQL 图查询", None, "bm-pg-age"),
        ("追加经验笔记 mode append", "notes", "bm-note-append"),
    ]

    latencies_ms: list[float] = []
    reciprocal_ranks: list[float] = []
    recall_at_3 = 0

    for query, tag_filter, expected_doc_id in eval_suite:
        t0 = time.perf_counter()
        hits = searcher.search(query, tag=tag_filter, top_k=5, rerank=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        hit_ids = [h["doc_id"] for h in hits]
        if expected_doc_id in hit_ids[:3]:
            recall_at_3 += 1
        if expected_doc_id in hit_ids:
            rank = hit_ids.index(expected_doc_id) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    median_ms = statistics.median(latencies_ms)
    max_ms = max(latencies_ms)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    recall3_rate = recall_at_3 / len(eval_suite)

    assert recall3_rate == 1.0, f"Expected Recall@3 == 1.0, got {recall3_rate}"
    assert mrr >= 0.85, f"Expected MRR >= 0.85, got {mrr:.3f}"
    assert median_ms < 100.0, f"Expected median latency < 100ms on 500 docs, got {median_ms:.1f}ms"
    assert max_ms < 250.0, f"Expected max latency < 250ms on 500 docs, got {max_ms:.1f}ms"
