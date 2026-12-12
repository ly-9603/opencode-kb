"""End-to-end tests for security, append-mode notes, delete/prune lifecycle, TAGS wiki, and doctor."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from conftest import FakeLLMClient, write_sample_docx, write_scanned_image_pdf

from opencode_kb.config import KBConfig, load_config
from opencode_kb.pipeline import KnowledgeBaseService, UploadTooLargeError


def test_config_secret_isolation_and_env_precedence(
    fake_llm_config: KBConfig,
    monkeypatch,
) -> None:
    # Ensure init_workspace never writes api_key to kb_config.yaml
    service = KnowledgeBaseService(fake_llm_config, llm=FakeLLMClient(fake_llm_config))
    service.init_workspace()
    saved_yaml = yaml.safe_load(fake_llm_config.config_file_path.read_text(encoding="utf-8"))
    assert saved_yaml["llm"]["api_key"] == ""

    # Env var overrides even if YAML had a stale api_key
    saved_yaml["llm"]["api_key"] = "yaml-stale-key"
    fake_llm_config.config_file_path.write_text(
        yaml.safe_dump(saved_yaml, allow_unicode=True),
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_API_KEY", "env-override-key")
    loaded = load_config(kb_root=fake_llm_config.kb_root)
    assert loaded.llm.api_key == "env-override-key"


def test_end_to_end_lifecycle_append_delete_prune_and_doctor(fake_llm_config: KBConfig) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    init_res = service.init_workspace()
    assert Path(init_res["wiki_index"]).is_file()

    # Add custom term via service
    term_res = service.add_custom_terms(["热解耦", "DeepSeekV4"])
    assert term_res["added_count"] == 2

    raw_dir = fake_llm_config.raw_dir
    write_sample_docx(raw_dir / "deploy.docx")
    write_scanned_image_pdf(raw_dir / "scan_arch.pdf")
    (raw_dir / "bad.pdf").write_bytes(b"not a valid pdf")

    res1 = service.ingest_path()
    assert res1["scanned"] == 3
    assert res1["ingested"] == 2
    assert res1["failed"] == 1

    (raw_dir / "bad.pdf").unlink()
    res2 = service.ingest_path()
    assert res2["ingested"] == 0
    assert res2["skipped"] == 2

    # Note save + append mode
    note_res = service.save_note(
        title="OOM 排查记录",
        content="## 现象\n容器发生 OOM 并退出。",
        topic="运维排障",
        tags=["k8s", "oom"],
    )
    appended_res = service.save_note(
        title="OOM 排查记录",
        content="## 解法\n调高 memory limits 并开启 swap 监控。",
        topic="运维排障",
        tags=["cgroup"],
        mode="append",
    )
    assert appended_res["mode"] == "append"
    assert "k8s" in appended_res["tags"]
    assert "cgroup" in appended_res["tags"]

    full_note = service.read_doc(note_res["doc_id"])
    assert "容器发生 OOM" in full_note["content"]
    assert "追加记录" in full_note["content"]
    assert "swap 监控" in full_note["content"]
    assert "现象" in full_note["available_sections"]
    assert "解法" in " ".join(full_note["available_sections"])

    # Upload validation + asset path traversal guard
    up_res = service.upload_and_ingest("快速上传.md", "# 上传标题\n\n正文验证。".encode("utf-8"))
    assert up_res["ingested"] == 1
    assert up_res["saved_raw_path"] == "raw/快速上传.md"

    with pytest.raises(ValueError):
        service.upload_and_ingest("bad.exe", b"mz")

    fake_llm_config.web.max_upload_mb = 1
    with pytest.raises(UploadTooLargeError):
        service.upload_and_ingest("huge.txt", b"x" * (1024 * 1024 + 10))

    assert service.resolve_asset_path("../../kb_config.yaml") is None

    # List tags and clear failures
    assert service.list_tags()["total"] >= 1
    assert service.clear_failures()["cleared"] == 1

    # TAGS wiki & list_docs
    tags_wiki = service.browse_wiki("TAGS")
    assert "#oom" in tags_wiki
    listed = service.list_docs(tag="cgroup", only_notes=True)
    assert listed["total"] == 1
    assert listed["items"][0]["doc_id"] == note_res["doc_id"]

    # Delete with delete_files=True removes note + refreshes wiki
    del_res = service.delete_doc(note_res["doc_id"], delete_files=True)
    assert del_res["deleted"] is True
    assert not (fake_llm_config.kb_root / note_res["md_path"]).exists()

    # Delete a raw file and verify prune_missing cleans stale DB record & asset dir
    (raw_dir / "scan_arch.pdf").unlink()
    prune_res = service.prune_missing()
    assert len(prune_res["pruned_docs"]) == 1
    assert len(prune_res["pruned_asset_dirs"]) == 1

    # Rebuild from remaining docs/ and verify doctor
    fake_llm_config.db_path.unlink()
    rebuild_res = service.rebuild_index(use_llm=False)
    assert rebuild_res["rebuilt_entries"] == 2

    diag = service.doctor(check_llm=False)
    assert diag["db_integrity_ok"] is True
    assert diag["dependencies"]["pdfplumber"] is True
    assert diag["dependencies"]["starlette"] is True


def test_save_note_append_preserves_topic_and_read_doc_section_hint(
    fake_llm_config: KBConfig,
) -> None:
    service = KnowledgeBaseService(fake_llm_config, llm=FakeLLMClient(fake_llm_config))
    service.init_workspace()

    # Default topic on new note when topic=None
    default_note = service.save_note(
        title="默认主题笔记",
        content="默认主题内容。",
        topic=None,
        use_llm=False,
    )
    assert default_note["topic"] == "经验沉淀"

    # Explicit topic preserved on append when topic=None
    created = service.save_note(
        title="网络排障记录",
        content="## 初始现象\n内网 DNS 解析超时。",
        topic="网络运维",
        tags=["dns"],
        use_llm=False,
    )
    appended = service.save_note(
        title="网络排障记录",
        content="## 最终方案\n切换到内网主备 DNS。",
        topic=None,
        tags=["resolved"],
        use_llm=False,
        mode="append",
    )
    assert appended["topic"] == "网络运维"
    assert appended["md_path"] == created["md_path"]
    assert set(appended["tags"]) >= {"dns", "resolved"}

    missing_sec = service.read_doc(created["doc_id"], section="不存在章节")
    assert missing_sec["found"] is True
    assert missing_sec["section_found"] is False
    assert missing_sec["content"] == ""
    assert "初始现象" in missing_sec["available_sections"]
    assert "hint" in missing_sec
    assert "available_sections" in missing_sec["hint"]


def test_delete_doc_requires_exact_match_no_fuzzy_substring(
    fake_llm_config: KBConfig,
) -> None:
    service = KnowledgeBaseService(fake_llm_config, llm=FakeLLMClient(fake_llm_config))
    service.init_workspace()

    saved = service.save_note(
        title="Kubernetes 网关超时排查手册",
        content="正文内容：检查 upstream keepalive。",
        topic="运维",
        use_llm=False,
    )

    fuzzy_res = service.delete_doc("网关")
    assert fuzzy_res["deleted"] is False
    assert service.storage.get_doc(saved["doc_id"]) is not None

    exact_res = service.delete_doc("Kubernetes 网关超时排查手册", delete_files=True)
    assert exact_res["deleted"] is True
    assert service.storage.get_doc(saved["doc_id"]) is None


def test_ingest_cleans_stale_assets_and_preserves_canonical_frontmatter(
    fake_llm_config: KBConfig,
) -> None:
    service = KnowledgeBaseService(fake_llm_config, llm=FakeLLMClient(fake_llm_config))
    service.init_workspace()

    pdf_path = fake_llm_config.raw_dir / "shrink.pdf"
    write_scanned_image_pdf(pdf_path, pages=3)
    res1 = service.ingest_path(pdf_path, use_llm=True)
    assert res1["ingested"] == 1
    doc_id = res1["ingested_doc_ids"][0]

    assets_dir = fake_llm_config.assets_dir / doc_id
    assert (assets_dir / "page_001.png").is_file()
    assert (assets_dir / "page_002.png").is_file()
    assert (assets_dir / "page_003.png").is_file()

    # Overwrite with 1-page PDF and force re-ingest -> page_002/003 must be cleaned up
    write_scanned_image_pdf(pdf_path, pages=1)
    res2 = service.ingest_path(pdf_path, force=True, use_llm=True)
    assert res2["ingested"] == 1
    assert (assets_dir / "page_001.png").is_file()
    assert not (assets_dir / "page_002.png").exists()
    assert not (assets_dir / "page_003.png").exists()

    # Re-ingesting canonical Markdown under docs/ preserves original source_path and source_type
    doc_record = service.storage.get_doc(doc_id)
    assert doc_record is not None
    canonical_md = fake_llm_config.kb_root / doc_record["md_path"]
    res3 = service.ingest_path(canonical_md, force=True, use_llm=False)
    assert res3["ingested"] == 1
    reloaded = service.storage.get_doc(doc_id)
    assert reloaded is not None
    assert reloaded["source_path"] == "raw/shrink.pdf"
    assert reloaded["source_type"] == "pdf"


def test_ingest_batches_embeddings_by_32_chunks(embedding_kb_config: KBConfig) -> None:
    embedding_kb_config.chunking.max_chars = 220
    embedding_kb_config.chunking.overlap_chars = 0
    fake_llm = FakeLLMClient(embedding_kb_config)
    service = KnowledgeBaseService(embedding_kb_config, llm=fake_llm)
    service.init_workspace()

    sections = [
        f"## 章节 {i}\n\n这是第 {i} 段关于向量检索与内存排障的详细说明文本，确保达到独立分块大小。"
        for i in range(1, 75)
    ]
    md_file = embedding_kb_config.raw_dir / "many_chunks.md"
    md_file.write_text("# 超长分块测试\n\n" + "\n\n".join(sections), encoding="utf-8")

    res = service.ingest_path(md_file, use_llm=False)
    assert res["ingested"] == 1
    doc_id = res["ingested_doc_ids"][0]

    assert len(fake_llm.embed_calls) >= 3
    assert all(len(batch) <= 32 for batch in fake_llm.embed_calls)
    assert len(fake_llm.embed_calls[0]) == 32
    assert len(fake_llm.embed_calls[1]) == 32

    total_embedded = sum(len(batch) for batch in fake_llm.embed_calls)
    assert total_embedded > 64
    stats = service.storage.get_stats()
    assert stats["total_vectors"] == total_embedded
    assert stats["total_chunks"] == total_embedded
    assert service.storage.get_doc(doc_id) is not None


def test_rebuild_index_tolerates_corrupt_file_and_concurrent_writes(
    fake_llm_config: KBConfig,
    monkeypatch,
) -> None:
    import concurrent.futures
    import opencode_kb.pipeline as pipeline_mod

    service = KnowledgeBaseService(fake_llm_config, llm=FakeLLMClient(fake_llm_config))
    service.init_workspace()

    def _save_idx(idx: int) -> dict:
        return service.save_note(
            title=f"并发笔记-{idx}",
            content=f"并发写入测试内容 {idx}",
            topic="并发测试",
            use_llm=False,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_save_idx, range(4)))
    assert len(results) == 4
    assert service.storage.get_stats()["total_notes"] == 4

    corrupt_md = fake_llm_config.docs_dir / "坏文件" / "corrupt.md"
    corrupt_md.parent.mkdir(parents=True, exist_ok=True)
    corrupt_md.write_text("# broken", encoding="utf-8")

    orig_read = pipeline_mod.read_text_smart

    def _flaky_read(path: Path) -> str:
        if path.name == "corrupt.md":
            raise OSError("simulated disk read failure")
        return orig_read(path)

    monkeypatch.setattr(pipeline_mod, "read_text_smart", _flaky_read)
    rebuild_res = service.rebuild_index(use_llm=False)
    assert rebuild_res["rebuilt_entries"] == 4
    assert rebuild_res["failed"] == 1
    assert len(rebuild_res["errors"]) == 1
    assert "corrupt.md" in rebuild_res["errors"][0]["md_path"]


def test_v22_config_root_byte_slug_ingest_guard_rebuild_writeback_lint_and_enrich(
    tmp_path: Path,
) -> None:
    from opencode_kb.config import atomic_write_bytes, safe_slug

    # 1) load_config(config_path=...) resolves kb_root relative to config parent
    cfg_dir = tmp_path / "custom-workspace"
    cfg_dir.mkdir(parents=True)
    cfg_path = cfg_dir / "kb_config.yaml"
    cfg_path.write_text("llm:\n  model: DeepSeek-V4.1-Flash-1017\n", encoding="utf-8")
    loaded = load_config(config_path=cfg_path)
    assert loaded.kb_root == cfg_dir.resolve()

    # 2) UTF-8 byte-safe slug stays <= 160 bytes even for 80 CJK characters
    long_cjk = "测试超长中文文件名称" * 12
    slug = safe_slug(long_cjk, max_len=80, max_bytes=160)
    assert len(slug.encode("utf-8")) <= 160
    target_bin = cfg_dir / f"{slug}.bin"
    atomic_write_bytes(target_bin, b"ok")
    assert target_bin.read_bytes() == b"ok"

    # 3) ingest_path(kb_root) skips kb_config.yaml, docs/, and notes/
    loaded.llm.base_url = "http://mock.local/v1"
    loaded.llm.api_key = "mock-key"
    service = KnowledgeBaseService(loaded, llm=FakeLLMClient(loaded))
    service.init_workspace()
    (loaded.raw_dir / "service_guide.txt").write_text("内网 OOM 排查。", encoding="utf-8")

    root_ingest = service.ingest_path(loaded.kb_root, use_llm=False)
    assert root_ingest["scanned"] == 1
    assert root_ingest["ingested"] == 1
    assert service.storage.get_doc_by_source_path("kb_config.yaml") is None

    # 4) Distinct note titles sharing a sanitized slug never collide
    n1 = service.save_note(title="A/B 测试", content="内容 A/B", topic="实验", tags=["ab"], use_llm=False)
    n2 = service.save_note(title="A:B 测试", content="内容 A:B", topic="实验", tags=["colon"], use_llm=False)
    assert n1["doc_id"] != n2["doc_id"]
    assert service.storage.get_stats()["total_notes"] == 2

    # Appending to colliding title locates the exact note without touching the other
    n2_app = service.save_note(title="A:B 测试", content="追加 A:B", mode="append", use_llm=False)
    assert n2_app["doc_id"] == n2["doc_id"]
    assert n2_app["topic"] == "实验"

    # 5) upload_and_ingest preserves distinct content colliding under the same sanitized filename
    up1 = service.upload_and_ingest("A/B.txt", b"payload one", use_llm=False)
    up2 = service.upload_and_ingest("A:B.txt", b"payload two", use_llm=False)
    assert up1["saved_raw_path"] != up2["saved_raw_path"]

    # 6) enrich_docs fills offline entries, update_doc_metadata moves topic cleanly, rebuild(use_llm=True) persists frontmatter
    enrich_res = service.enrich_docs(only_fallback=True)
    assert enrich_res["llm_available"] is True
    assert enrich_res["enriched"] >= 1

    # Offline rebuild after enrich/rebuild(use_llm=True) retains persisted synonyms & merged manual tags
    reb_llm = service.rebuild_index(use_llm=True)
    assert reb_llm["failed"] == 0
    reb_offline = service.rebuild_index(use_llm=False)
    assert reb_offline["failed"] == 0
    reloaded_n1 = service.storage.get_doc(n1["doc_id"])
    assert reloaded_n1 is not None
    assert "ab" in reloaded_n1["tags"]
    assert bool(reloaded_n1["synonyms"].strip())

    upd_res = service.update_doc_metadata(n1["doc_id"], topic="实验归档", tags=["ab", "archived"])
    assert upd_res["updated"] is True
    assert "实验归档" in upd_res["md_path"]

    lint_res = service.lint_kb(with_llm=False)
    assert lint_res["ok"] is True
    assert lint_res["summary"]["errors"] == 0
