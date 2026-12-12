"""Tests for SQLite storage v2, migration, 4-channel search, vector hook, and LLM retries."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeLLMClient

from opencode_kb.config import KBConfig
from opencode_kb.llm_client import LLMClient
from opencode_kb.search import HybridSearcher
from opencode_kb.storage import KBStorage
from opencode_kb.tokenizer import HybridTokenizer


def _seed_sample_docs(storage: KBStorage, tok: HybridTokenizer) -> None:
    docs = [
        (
            {
                "doc_id": "k8s-oom-1",
                "source_path": "raw/k8s.md",
                "md_path": "docs/运维/k8s-oom-1.md",
                "source_type": "markdown",
                "content_hash": "h1",
                "title": "K8s Pod OOM 排障手册",
                "topic": "运维",
                "tags": ["k8s", "oom"],
                "summary": "排查 Kubernetes 容器 ExitCode 137 与 cgroup memory limit 限制问题。",
                "synonyms": "容器内存打满, OutOfMemory, 进程被杀, 内存溢出",
                "hypothetical_questions": "为什么容器运行中突然被内核杀掉？",
                "word_count": 120,
                "page_count": 1,
                "assets": [],
                "is_note": False,
            },
            [
                {
                    "chunk_index": 0,
                    "section_path": "根因定位",
                    "page_num": 1,
                    "content": "当 Pod 触发 ExitCode 137 时，说明 cgroup 内存达到 limits 上限。",
                    "section_tok": tok.tokenize_for_index("根因定位"),
                    "content_tok": tok.tokenize_for_index(
                        "当 Pod 触发 ExitCode 137 时，说明 cgroup 内存达到 limits 上限。"
                    ),
                }
            ],
        ),
        (
            {
                "doc_id": "gateway-err-2",
                "source_path": "notes/网络/gateway-err-2.md",
                "md_path": "notes/网络/gateway-err-2.md",
                "source_type": "note",
                "content_hash": "h2",
                "title": "内网网关错误码大全",
                "topic": "网络",
                "tags": ["gateway", "timeout"],
                "summary": "记录内网 API 网关常见异常码与排查建议。",
                "synonyms": "接口超时, 上游断开",
                "hypothetical_questions": "ERR_NET_9042 代表什么含义？",
                "word_count": 90,
                "page_count": 1,
                "assets": [],
                "is_note": True,
            },
            [
                {
                    "chunk_index": 0,
                    "section_path": "错误码表",
                    "page_num": 1,
                    "content": "错误码 ERR_NET_9042 表示上游模型服务响应超时，需检查代理超时。",
                    "section_tok": tok.tokenize_for_index("错误码表"),
                    "content_tok": tok.tokenize_for_index(
                        "错误码 ERR_NET_9042 表示上游模型服务响应超时，需检查代理超时。"
                    ),
                }
            ],
        ),
    ]
    for doc_rec, chunks in docs:
        doc_tokens = {
            "title_tok": tok.tokenize_for_index(doc_rec["title"]),
            "tags_tok": tok.tokenize_for_index(" ".join(doc_rec["tags"])),
            "summary_tok": tok.tokenize_for_index(doc_rec["summary"]),
            "synonyms_tok": tok.tokenize_for_index(doc_rec["synonyms"]),
            "questions_tok": tok.tokenize_for_index(doc_rec["hypothetical_questions"]),
        }
        storage.upsert_document(doc_rec, chunks, doc_tokens)


def test_four_channel_search_filters_and_and_boost(temp_kb_config: KBConfig) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()
    _seed_sample_docs(storage, tok)
    searcher = HybridSearcher(storage, tok, temp_kb_config, llm=None)

    # Doc-level semantic match via synonyms
    hits = searcher.search("容器内存打满怎么办", rerank=False)
    assert len(hits) >= 1
    assert hits[0]["doc_id"] == "k8s-oom-1"
    assert "doc_semantic" in hits[0]["matched_channels"]

    # AND boost fires on multi-concept query
    and_hits = searcher.search("K8s cgroup 内存", rerank=False)
    assert and_hits[0]["doc_id"] == "k8s-oom-1"
    assert "fts_and_boost" in and_hits[0]["matched_channels"]

    # Substring trigram match
    sub_hits = searcher.search("NET_9042", rerank=False)
    assert len(sub_hits) == 1
    assert sub_hits[0]["doc_id"] == "gateway-err-2"
    assert "trigram" in sub_hits[0]["matched_channels"]

    # Tag and only_notes filters
    assert len(searcher.search("超时", tag="gateway", rerank=False)) == 1
    assert searcher.search("超时", tag="oom", rerank=False) == []
    notes_only = searcher.search("超时", only_notes=True, rerank=False)
    assert len(notes_only) == 1
    assert notes_only[0]["doc_id"] == "gateway-err-2"


def test_zero_hit_auto_query_expansion_and_rerank(fake_llm_config: KBConfig) -> None:
    storage = KBStorage(fake_llm_config.db_path)
    tok = HybridTokenizer()
    _seed_sample_docs(storage, tok)

    fake_llm = FakeLLMClient(fake_llm_config, expand_terms=["OutOfMemory", "ExitCode"])
    searcher = HybridSearcher(storage, tok, fake_llm_config, llm=fake_llm)

    hits, expanded = searcher.search_detailed("程序崩溃毫无征兆", rerank=True)
    assert expanded == ["OutOfMemory", "ExitCode"]
    assert len(fake_llm.expand_calls) == 1
    assert len(hits) >= 1
    assert hits[0]["doc_id"] == "k8s-oom-1"

    # Graceful rerank fallback
    failing_llm = FakeLLMClient(fake_llm_config, fail_rerank=True)
    searcher_fb = HybridSearcher(storage, tok, fake_llm_config, llm=failing_llm)
    fb_hits = searcher_fb.search("Pod 排障", extra_terms=["ERR_NET_9042"], top_k=2, rerank=True)
    assert len(fb_hits) == 2


def test_optional_vector_channel_and_v1_migration(embedding_kb_config: KBConfig, tmp_path: Path) -> None:
    # 1) Test optional vector storage + search channel
    storage = KBStorage(embedding_kb_config.db_path)
    tok = HybridTokenizer()
    fake_llm = FakeLLMClient(embedding_kb_config)

    doc_rec = {
        "doc_id": "vec-doc-1",
        "source_path": "raw/vec.md",
        "md_path": "docs/架构/vec-doc-1.md",
        "source_type": "markdown",
        "content_hash": "hv1",
        "title": "向量检索通道验证",
        "topic": "架构",
        "tags": ["vector"],
        "summary": "测试纯 Python array float 向量存储。",
        "synonyms": "",
        "hypothetical_questions": "",
        "word_count": 50,
        "page_count": 1,
        "assets": [],
        "is_note": False,
    }
    chunk_text = "该章节演示内网可选 Embedding HTTP 接口向量存储。"
    chunk_ids = storage.upsert_document(
        doc_rec,
        [
            {
                "chunk_index": 0,
                "section_path": "向量验证",
                "page_num": 1,
                "content": chunk_text,
                "section_tok": tok.tokenize_for_index("向量验证"),
                "content_tok": tok.tokenize_for_index(chunk_text),
            }
        ],
        {
            "title_tok": tok.tokenize_for_index(doc_rec["title"]),
            "tags_tok": tok.tokenize_for_index("vector"),
            "summary_tok": tok.tokenize_for_index(doc_rec["summary"]),
            "synonyms_tok": "",
            "questions_tok": "",
        },
    )
    vecs = fake_llm.embed_texts([chunk_text])
    storage.upsert_chunk_vectors("vec-doc-1", embedding_kb_config.embedding.model, [(chunk_ids[0], vecs[0])])

    searcher = HybridSearcher(storage, tok, embedding_kb_config, llm=fake_llm)
    hits = searcher.search("语义", rerank=False)
    assert len(hits) == 1
    assert "vector" in hits[0]["matched_channels"]

    # 2) Test automatic v1 -> v2 schema migration
    legacy_db = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY, source_path TEXT, md_path TEXT NOT NULL, source_type TEXT NOT NULL,
            content_hash TEXT NOT NULL, title TEXT NOT NULL, topic TEXT NOT NULL, tags_json TEXT NOT NULL,
            summary TEXT NOT NULL, synonyms TEXT NOT NULL, hypothetical_questions TEXT NOT NULL,
            word_count INTEGER NOT NULL, page_count INTEGER NOT NULL, assets_json TEXT NOT NULL,
            is_note INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
            section_path TEXT NOT NULL, page_num INTEGER, content TEXT NOT NULL, char_count INTEGER NOT NULL
        );
        INSERT INTO documents VALUES (
            'old-1', 'raw/old.md', 'docs/旧主题/old-1.md', 'markdown', 'hash',
            '旧版迁移文档', '旧主题', '["legacy"]', '旧版摘要信息', '旧词', '旧问题',
            10, 1, '[]', 0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00'
        );
        INSERT INTO chunks (doc_id, chunk_index, section_path, page_num, content, char_count)
        VALUES ('old-1', 0, '正文', 1, '旧版正文内容', 6);
        PRAGMA user_version = 1;
        """
    )
    conn.commit()
    conn.close()

    migrated = KBStorage(legacy_db)
    doc_hits = migrated.search_docs_fts(tok.build_fts5_match_query("旧版迁移文档"))
    assert len(doc_hits) == 1
    assert doc_hits[0]["doc_id"] == "old-1"


def test_llm_transient_retry_and_non_retryable(fake_llm_config: KBConfig) -> None:
    class FlakyOpenAI:
        def __init__(self, fail_times: int, status_code: int = 503) -> None:
            self.calls = 0
            self.fail_times = fail_times
            self.status_code = status_code
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            self.calls += 1
            if self.calls <= self.fail_times:
                err = RuntimeError("transient error")
                err.status_code = self.status_code
                raise err
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"terms": ["alias1"]}'))]
            )

    flaky = FlakyOpenAI(fail_times=2, status_code=503)
    client = LLMClient(fake_llm_config, openai_client=flaky)
    terms = client.expand_query("测试重试")
    assert terms == ["alias1"]
    assert flaky.calls == 3

    # Non-retryable 401 should NOT retry 3 times
    auth_fail = FlakyOpenAI(fail_times=5, status_code=401)
    client_auth = LLMClient(fake_llm_config, openai_client=auth_fail)
    with pytest.raises(RuntimeError):
        client_auth._chat([{"role": "user", "content": "hi"}])
    assert auth_fail.calls == 1
