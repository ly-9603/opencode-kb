"""Tests for 2.0 lean SQLite storage, 4-channel search, vector hook, and LLM retries."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeLLMClient

from opencode_kb.config import KBConfig, load_config
from opencode_kb.llm_client import LLMClient
from opencode_kb.search import HybridSearcher
from opencode_kb.storage import KBStorage
from opencode_kb.tokenizer import HybridTokenizer
from opencode_kb.wiki import WikiManager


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


def test_optional_vector_channel_and_2_0_lean_schema(embedding_kb_config: KBConfig) -> None:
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
        "tags": ["vector", "sqlite"],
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
            "tags_tok": tok.tokenize_for_index("vector sqlite"),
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

    # 2) Verify clean 2.0 schema (user_version == 200, lean 5-col chunks_fts, list_tags, clear_failures)
    with sqlite3.connect(str(embedding_kb_config.db_path)) as conn:
        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        assert ver == 200
        cols = [r[1] for r in conn.execute("PRAGMA table_info(chunks_fts);").fetchall()]
        assert cols == ["chunk_id", "doc_id", "title_tok", "section_tok", "content_tok"]

    tags = storage.list_tags()
    assert {t["tag"] for t in tags} == {"vector", "sqlite"}

    storage.record_failure("raw/broken.pdf", "corrupt")
    assert len(storage.list_failures()) == 1
    assert storage.clear_failures() == 1
    assert storage.list_failures() == []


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


def test_load_config_validates_timeout_env_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0")
    cfg_zero = load_config(kb_root=tmp_path / "kb1")
    assert cfg_zero.llm.timeout_seconds == 90.0

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "-12.5")
    cfg_neg = load_config(kb_root=tmp_path / "kb2")
    assert cfg_neg.llm.timeout_seconds == 90.0

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "nan")
    cfg_nan = load_config(kb_root=tmp_path / "kb3")
    assert cfg_nan.llm.timeout_seconds == 90.0

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45.5")
    cfg_ok = load_config(kb_root=tmp_path / "kb4")
    assert cfg_ok.llm.timeout_seconds == 45.5


def test_storage_pragmas_and_find_doc_flexible_escaping(temp_kb_config: KBConfig) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()
    _seed_sample_docs(storage, tok)

    with storage._connect() as conn:
        assert conn.execute("PRAGMA user_version;").fetchone()[0] == 200
        assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
        assert conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 30000
        assert conn.execute("PRAGMA synchronous;").fetchone()[0] == 1  # NORMAL
        assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1

    # allow_fuzzy=False rejects partial substring match, allows exact matches
    assert storage.find_doc_flexible("k8s-oom-1", allow_fuzzy=False) is not None
    assert storage.find_doc_flexible("K8s Pod OOM 排障手册", allow_fuzzy=False) is not None
    assert storage.find_doc_flexible("OOM 排障", allow_fuzzy=False) is None

    # allow_fuzzy=True escapes LIKE wildcards (% and _) so they do not match arbitrary docs
    assert storage.find_doc_flexible("%", allow_fuzzy=True) is None
    assert storage.find_doc_flexible("_", allow_fuzzy=True) is None
    assert storage.find_doc_flexible("错误码大全", allow_fuzzy=True)["doc_id"] == "gateway-err-2"


def test_doc_semantic_attaches_to_matched_chunk_and_snippet_uses_tokenizer(
    temp_kb_config: KBConfig,
) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()

    long_filler = "本段用于验证长正文场景下的片段居中窗口对齐能力。" * 14
    doc_rec = {
        "doc_id": "long-k8s-doc",
        "source_path": "raw/long_k8s.md",
        "md_path": "docs/运维/long-k8s-doc.md",
        "source_type": "markdown",
        "content_hash": "hl1",
        "title": "容器稳定性手册",
        "topic": "运维",
        "tags": ["k8s", "内存溢出"],
        "summary": "详细说明容器内存溢出时的内核行为与定位步骤。",
        "synonyms": "内存打满, OOMKilled",
        "hypothetical_questions": "K8s 内存溢出怎么办？",
        "word_count": 300,
        "page_count": 3,
        "assets": [],
        "is_note": False,
    }
    chunks = [
        {
            "chunk_index": 0,
            "section_path": "目录与引言",
            "page_num": 1,
            "content": "本文档介绍平台常规巡检流程与值班规范，不包含底层故障细节。",
            "section_tok": tok.tokenize_for_index("目录与引言"),
            "content_tok": tok.tokenize_for_index(
                "本文档介绍平台常规巡检流程与值班规范，不包含底层故障细节。"
            ),
        },
        {
            "chunk_index": 1,
            "section_path": "常见内存溢出排查",
            "page_num": 2,
            "content": f"{long_filler} 当 cgroup 内存达到 limits 上限时触发内核 OOMKilled。 {long_filler}",
            "section_tok": tok.tokenize_for_index("常见内存溢出排查"),
            "content_tok": tok.tokenize_for_index(
                f"{long_filler} 当 cgroup 内存达到 limits 上限时触发内核 OOMKilled。 {long_filler}"
            ),
        },
    ]
    doc_tokens = {
        "title_tok": tok.tokenize_for_index(doc_rec["title"]),
        "tags_tok": tok.tokenize_for_index(" ".join(doc_rec["tags"])),
        "summary_tok": tok.tokenize_for_index(doc_rec["summary"]),
        "synonyms_tok": tok.tokenize_for_index(doc_rec["synonyms"]),
        "questions_tok": tok.tokenize_for_index(doc_rec["hypothetical_questions"]),
    }
    storage.upsert_document(doc_rec, chunks, doc_tokens)

    # Pure doc-level match doc (no chunk channel hit) falls back to Chunk 0
    pure_doc = {
        "doc_id": "pure-meta-doc",
        "source_path": "raw/pure_meta.md",
        "md_path": "docs/运维/pure-meta-doc.md",
        "source_type": "markdown",
        "content_hash": "hp1",
        "title": "纯元数据命中测试",
        "topic": "运维",
        "tags": ["巡检"],
        "summary": "纯靠摘要和同义词命中。",
        "synonyms": "神秘代号X99",
        "hypothetical_questions": "",
        "word_count": 20,
        "page_count": 1,
        "assets": [],
        "is_note": False,
    }
    storage.upsert_document(
        pure_doc,
        [
            {
                "chunk_index": 0,
                "section_path": "概览",
                "page_num": 1,
                "content": "这段正文完全不包含检索词。",
                "section_tok": tok.tokenize_for_index("概览"),
                "content_tok": tok.tokenize_for_index("这段正文完全不包含检索词。"),
            }
        ],
        {
            "title_tok": tok.tokenize_for_index(pure_doc["title"]),
            "tags_tok": tok.tokenize_for_index("巡检"),
            "summary_tok": tok.tokenize_for_index(pure_doc["summary"]),
            "synonyms_tok": tok.tokenize_for_index("神秘代号X99"),
            "questions_tok": "",
        },
    )

    searcher = HybridSearcher(storage, tok, temp_kb_config, llm=None)

    # 1) Chunk 1 matched body; doc_semantic must attach to Chunk 1 rather than polluting Chunk 0
    hits = searcher.search("K8s内存溢出怎么办", top_k=5, rerank=False)
    long_doc_hits = [h for h in hits if h["doc_id"] == "long-k8s-doc"]
    assert len(long_doc_hits) == 1
    assert long_doc_hits[0]["section_path"] == "常见内存溢出排查"
    assert "doc_semantic" in long_doc_hits[0]["matched_channels"]
    # _make_snippet should center around "内存" / "OOMKilled" instead of returning prefix only
    assert "OOMKilled" in long_doc_hits[0]["snippet"]

    # 2) Pure metadata/synonym recall still falls back to Chunk 0
    pure_hits = searcher.search("神秘代号X99", top_k=5, rerank=False)
    assert len(pure_hits) == 1
    assert pure_hits[0]["doc_id"] == "pure-meta-doc"
    assert "doc_semantic" in pure_hits[0]["matched_channels"]


def test_make_snippet_centers_on_fullwidth_document_terms(temp_kb_config: KBConfig) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()
    searcher = HybridSearcher(storage, tok, temp_kb_config, llm=None)

    long_prefix = "前导说明文字内容测试。" * 40
    long_suffix = "后续收尾文字内容测试。" * 40
    fullwidth_content = f"{long_prefix} 在 Ｋ８ｓ 集群中出现了 ＥＲＲ＿９０４２ 异常。{long_suffix}"

    snippet = searcher._make_snippet(fullwidth_content, "K8s ERR_9042", None, max_len=320)
    assert "Ｋ８ｓ" in snippet or "ＥＲＲ＿９０４２" in snippet
    assert snippet.startswith("...")


def test_llm_extract_json_think_variants_and_rerank_context(fake_llm_config: KBConfig) -> None:
    # 1) Paired <think>, orphan leading </think>, trailing unclosed <think>, and raw_decode
    assert LLMClient._extract_json('<think>{"wrong": 1}</think>\n{"ok": true}') == {"ok": True}
    assert LLMClient._extract_json('prefilled reasoning...\n</think>\n{"ranked_ids": [2, 1]}') == {
        "ranked_ids": [2, 1]
    }
    assert LLMClient._extract_json('{"terms": ["a", "b"]}\n<think>truncated thought') == {
        "terms": ["a", "b"]
    }
    assert LLMClient._extract_json(
        'Result is [bad json] -> {"ranked_ids": [1]} (note {trailing})'
    ) == {"ranked_ids": [1]}
    assert LLMClient._extract_json('{"text": "</think>"}') == {"text": "</think>"}

    # 2) Rerank prompt preserves 320-char snippet, 180-char summary, source type, and page_num
    captured_prompts: list[str] = []

    class CapturingOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][0]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ranked_ids": [2, 1]}'))]
            )

    client = LLMClient(fake_llm_config, openai_client=CapturingOpenAI())
    long_summary = "S" * 200
    long_snippet = "P" * 340
    reranked = client.rerank_candidates(
        "测试查询",
        [
            {
                "doc_id": "d1",
                "title": "文档A",
                "topic": "运维",
                "tags": ["t1"],
                "section_path": "S1",
                "is_note": False,
                "page_num": 7,
                "summary": long_summary,
                "snippet": long_snippet,
            },
            {
                "doc_id": "n2",
                "title": "笔记B",
                "topic": "运维",
                "tags": ["t2"],
                "section_path": "S2",
                "is_note": True,
                "page_num": None,
                "summary": "短摘要",
                "snippet": "短片段",
            },
        ],
        top_k=2,
    )
    assert [r["doc_id"] for r in reranked] == ["n2", "d1"]
    prompt = captured_prompts[0]
    assert "类型: 文档" in prompt
    assert "类型: 笔记" in prompt
    assert "页码: 7" in prompt
    assert "S" * 180 in prompt
    assert "S" * 181 not in prompt
    assert "P" * 320 in prompt
    assert "P" * 321 not in prompt


def test_wiki_escapes_pipes_in_markdown_tables(temp_kb_config: KBConfig) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()

    # Seed 16 docs in a topic containing '|' so quick index table (>15), TAGS.md, and INDEX.md all render tables
    for idx in range(16):
        doc_rec = {
            "doc_id": f"pipe-{idx}",
            "source_path": f"raw/p{idx}.md",
            "md_path": f"docs/t/pipe-{idx}.md",
            "source_type": "markdown",
            "content_hash": f"h{idx}",
            "title": f"标题|含管道符_{idx}",
            "topic": "主题|A",
            "tags": ["tag|x"],
            "summary": "摘要",
            "synonyms": "",
            "hypothetical_questions": "",
            "word_count": 10,
            "page_count": 1,
            "assets": [],
            "is_note": False,
        }
        storage.upsert_document(
            doc_rec,
            [
                {
                    "chunk_index": 0,
                    "section_path": "正文",
                    "page_num": 1,
                    "content": "内容",
                    "section_tok": "正文",
                    "content_tok": "内容",
                }
            ],
            {
                "title_tok": tok.tokenize_for_index(doc_rec["title"]),
                "tags_tok": "tag x",
                "summary_tok": "摘要",
                "synonyms_tok": "",
                "questions_tok": "",
            },
        )

    wiki = WikiManager(temp_kb_config.wiki_dir, storage)
    wiki.refresh_all()

    index_md = (temp_kb_config.wiki_dir / "INDEX.md").read_text(encoding="utf-8")
    tags_md = (temp_kb_config.wiki_dir / "TAGS.md").read_text(encoding="utf-8")
    topic_md = wiki.read_wiki("主题|A")

    assert r"主题\|A" in index_md
    assert r"`tag\|x`" in tags_md
    assert r"标题\|含管道符_0" in topic_md


def test_make_snippet_centers_on_fullwidth_document_terms(temp_kb_config: KBConfig) -> None:
    storage = KBStorage(temp_kb_config.db_path)
    tok = HybridTokenizer()

    long_prefix = "本段为前置背景说明内容用于确保片段长度显著超过三百二十字符窗口限制。" * 12
    long_suffix = "后续补充说明其他无关排查细节内容。" * 6
    fullwidth_content = f"{long_prefix} 关键报错发生在 Ｋ８ｓ 节点返回 ＥＲＲ＿９０４２ 异常。 {long_suffix}"

    doc_rec = {
        "doc_id": "fw-doc-1",
        "source_path": "raw/fw.md",
        "md_path": "docs/运维/fw-doc-1.md",
        "source_type": "markdown",
        "content_hash": "hfw1",
        "title": "全角报错排查",
        "topic": "运维",
        "tags": ["k8s"],
        "summary": "排查全角字符记录的报错码。",
        "synonyms": "",
        "hypothetical_questions": "",
        "word_count": 200,
        "page_count": 1,
        "assets": [],
        "is_note": False,
    }
    storage.upsert_document(
        doc_rec,
        [
            {
                "chunk_index": 0,
                "section_path": "全角日志",
                "page_num": 1,
                "content": fullwidth_content,
                "section_tok": tok.tokenize_for_index("全角日志"),
                "content_tok": tok.tokenize_for_index(fullwidth_content),
            }
        ],
        {
            "title_tok": tok.tokenize_for_index(doc_rec["title"]),
            "tags_tok": "k8s",
            "summary_tok": tok.tokenize_for_index(doc_rec["summary"]),
            "synonyms_tok": "",
            "questions_tok": "",
        },
    )

    searcher = HybridSearcher(storage, tok, temp_kb_config, llm=None)
    hits = searcher.search("K8s ERR_9042", rerank=False)
    assert len(hits) == 1
    assert "ＥＲＲ＿９０４２" in hits[0]["snippet"]
    assert "Ｋ８ｓ" in hits[0]["snippet"]

    # Also verify fullwidth exact query against halfwidth document text
    halfwidth_doc = f"{long_prefix} exact hit K8s ERR_9042 here. {long_suffix}"
    snippet = searcher._make_snippet(halfwidth_doc, "Ｋ８ｓ　ＥＲＲ＿９０４２", None)
    assert "K8s ERR_9042" in snippet


def test_v22_two_phase_vectors_rerank_filter_weak_expand_and_embedded_fence_json(
    embedding_kb_config: KBConfig,
) -> None:
    storage = KBStorage(embedding_kb_config.db_path)
    tok = HybridTokenizer()
    fake_llm = FakeLLMClient(embedding_kb_config, expand_terms=["OutOfMemory"])

    # 1) Batch transaction + multiple "正文" chunks + FTS5 rowid delete
    with storage.batch_transaction():
        docs = [
            ("v22-d1", "容器排障手册", "运维", ["oom"], "汇总容器内存告警。", "正文长块一：包含 OOM 排查。"),
            ("v22-d2", "向量主题 A", "架构", ["vec"], "语义向量测试。", "语义与向量通道测试一。"),
            ("v22-d3", "网关日志", "网络", ["net"], "网关连接超时。", "普通网关文本记录。"),
            ("v22-d4", "配置中心", "架构", ["cfg"], "配置热更新。", "配置热更新机制说明。"),
        ]
        for did, title, topic, tags, summary, body in docs:
            cids = storage.upsert_document(
                {
                    "doc_id": did,
                    "source_path": f"raw/{did}.md",
                    "md_path": f"docs/{topic}/{did}.md",
                    "source_type": "markdown",
                    "content_hash": f"h-{did}",
                    "title": title,
                    "topic": topic,
                    "tags": tags,
                    "summary": summary,
                    "synonyms": "",
                    "hypothetical_questions": "",
                    "word_count": len(body) * 2,
                    "page_count": 1,
                    "assets": [],
                    "is_note": did == "v22-d1",
                },
                [
                    {
                        "chunk_index": 0,
                        "section_path": "正文",
                        "page_num": 1,
                        "content": body,
                        "section_tok": "正文",
                        "content_tok": tok.tokenize_for_index(f"{title} {body}"),
                    },
                    {
                        "chunk_index": 1,
                        "section_path": "正文",
                        "page_num": 1,
                        "content": f"{body} 补充细节内容。 OOM 关键信息。",
                        "section_tok": "正文",
                        "content_tok": tok.tokenize_for_index(f"{title} {body} OOM 关键信息"),
                    },
                ],
                {
                    "title_tok": tok.tokenize_for_index(title),
                    "tags_tok": tok.tokenize_for_index(" ".join(tags)),
                    "summary_tok": tok.tokenize_for_index(summary),
                    "synonyms_tok": "",
                    "questions_tok": "",
                },
            )
            vecs = fake_llm.embed_texts([body, f"{body} 补充细节"])
            storage.upsert_chunk_vectors(did, embedding_kb_config.embedding.model, list(zip(cids, vecs)))

    # Delete one doc and confirm FTS5 virtual tables retain 0 orphan rows for it
    assert storage.delete_document("v22-d4") is True
    with sqlite3.connect(str(embedding_kb_config.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM docs_fts WHERE doc_id = 'v22-d4'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE doc_id = 'v22-d4'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks_trigram WHERE doc_id = 'v22-d4'").fetchone()[0] == 0

    # 2) Two-phase vector search with and without topic/tag filter
    q_vec = fake_llm.embed_texts(["语义 向量"])[0]
    all_vecs = storage.search_vectors(q_vec, model=embedding_kb_config.embedding.model, limit=10)
    assert all_vecs[0]["doc_id"] == "v22-d2"
    filtered_vecs = storage.search_vectors(
        q_vec,
        model=embedding_kb_config.embedding.model,
        topic="运维",
        only_notes=True,
        limit=10,
    )
    assert all(r["doc_id"] == "v22-d1" for r in filtered_vecs)

    # 3) top_k > rerank_candidates is NOT truncated, and "正文" allows up to max_chunks_per_doc=2
    embedding_kb_config.search.rerank_candidates = 1
    searcher = HybridSearcher(storage, tok, embedding_kb_config, llm=None)
    multi_hits = searcher.search("OOM", top_k=4, rerank=False)
    assert len(multi_hits) >= 2
    assert sum(1 for h in multi_hits if h["doc_id"] == "v22-d1") == 2

    # 4) _extract_json handles code fence inside string value, _coerce_str_list, ping timeout, rerank noise filtering
    parsed_emb = LLMClient._extract_json('{"summary": "示例 ```python\\nx=1\\n``` 完成", "tags": ["k8s"]}')
    assert parsed_emb["tags"] == ["k8s"]

    captured_calls: list[dict[str, Any]] = []

    class _CheckingOpenAI:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
            )

    ping_client = LLMClient(embedding_kb_config, openai_client=_CheckingOpenAI("<think>ok</think>OK"))
    ok, msg = ping_client.ping()
    assert ok is True
    assert msg == "OK"
    assert float(captured_calls[0]["timeout"]) <= 10.0

    # String tags from LLM should split by comma rather than character-by-character
    str_tags_client = LLMClient(
        embedding_kb_config,
        openai_client=_CheckingOpenAI(
            '{"title": "T", "topic": "运维", "tags": "k8s, oom", "summary": "S", "synonyms": "别名A,别名B", "hypothetical_questions": "问题1"}'
        ),
    )
    enriched = str_tags_client.enrich_document("T", "body")
    assert enriched.tags == ["k8s", "oom"]
    assert enriched.synonyms == ["别名A", "别名B"]

    # Rerank filters out irrelevant noise candidates instead of backfilling them
    filter_client = LLMClient(
        embedding_kb_config,
        openai_client=_CheckingOpenAI('{"ranked_ids": [2]}'),
    )
    filtered = filter_client.rerank_candidates(
        "查询",
        [
            {"doc_id": "noise", "title": "噪声", "topic": "A", "tags": [], "section_path": "S", "summary": "", "snippet": ""},
            {"doc_id": "target", "title": "目标", "topic": "B", "tags": [], "section_path": "S", "summary": "", "snippet": ""},
        ],
        top_k=5,
    )
    assert [r["doc_id"] for r in filtered] == ["target"]
    assert filtered[0]["reranked"] is True
