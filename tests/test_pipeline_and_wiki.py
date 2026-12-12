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
