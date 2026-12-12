"""Tests for the Starlette zero-CDN Web Console HTTP API, security headers, and asset guard."""

from __future__ import annotations

import urllib.parse
from pathlib import Path

from conftest import FakeLLMClient, write_scanned_image_pdf
from starlette.testclient import TestClient

from opencode_kb.config import KBConfig
from opencode_kb.pipeline import KnowledgeBaseService
from opencode_kb.web import create_web_app


def test_web_console_static_security_and_full_api(fake_llm_config: KBConfig, tmp_path: Path) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()
    client = TestClient(create_web_app(fake_llm_config, service=service))

    # 1) HTML & static JS/CSS + security headers
    for path, expected_mime in (
        ("/", "text/html"),
        ("/assets/theme-init.js", "application/javascript"),
        ("/assets/app.js", "application/javascript"),
        ("/assets/styles.css", "text/css"),
    ):
        resp = client.get(path)
        assert resp.status_code == 200
        assert expected_mime in resp.headers["content-type"]
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in resp.headers["content-security-policy"]

    assert client.get("/assets/missing.js").status_code == 404

    # 2) Upload scanned PDF + validation errors
    scan_pdf = write_scanned_image_pdf(tmp_path / "arch.pdf")
    up_ok = client.post(
        f"/api/upload?filename={urllib.parse.quote('架构扫描.pdf')}&use_llm=true",
        content=scan_pdf.read_bytes(),
    )
    assert up_ok.status_code == 200
    up_data = up_ok.json()
    assert up_data["ingested"] == 1
    pdf_doc_id = up_data["ingested_doc_ids"][0]

    assert client.post("/api/upload?filename=bad.exe", content=b"mz").status_code == 400
    assert client.post("/api/upload?filename=empty.txt", content=b"").status_code == 400
    fake_llm_config.web.max_upload_mb = 1
    assert client.post("/api/upload?filename=big.txt", content=b"x" * (1024 * 1024 + 5)).status_code == 413

    # 3) Read doc + asset image serving + path traversal guard
    doc_resp = client.get(f"/api/doc/{pdf_doc_id}")
    assert doc_resp.status_code == 200
    doc_json = doc_resp.json()
    assert len(doc_json["asset_urls"]) == 1
    assert len(doc_json["available_sections"]) >= 1

    img_resp = client.get(doc_json["asset_urls"][0])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"].startswith("image/")
    assert client.get("/api/assets/../../kb_config.yaml").status_code == 404

    # 4) Save & append note via HTTP API
    note_resp = client.post(
        "/api/notes",
        json={
            "title": "Web 控制台排查笔记",
            "topic": "运维",
            "tags": "web, oom",
            "content": "## 现象\n内存告警。",
            "mode": "overwrite",
        },
    )
    assert note_resp.status_code == 200
    note_id = note_resp.json()["doc_id"]

    append_resp = client.post(
        "/api/notes",
        json={
            "title": "Web 控制台排查笔记",
            "topic": "运维",
            "tags": ["cgroup"],
            "content": "补充步骤。",
            "mode": "append",
        },
    )
    assert append_resp.status_code == 200
    assert "cgroup" in append_resp.json()["tags"]

    # 5) Topics, docs, search, wiki, terms, doctor, delete
    topics_resp = client.get("/api/topics")
    assert topics_resp.status_code == 200
    assert len(topics_resp.json()["tags"]) >= 2

    docs_resp = client.get("/api/docs?only_notes=true")
    assert docs_resp.status_code == 200
    assert docs_resp.json()["total"] == 1

    assert client.get("/api/search").status_code == 400
    search_resp = client.get("/api/search?q=内存告警&rerank=false")
    assert search_resp.status_code == 200
    search_json = search_resp.json()
    assert search_json["total_hits"] >= 1
    assert "elapsed_ms" in search_json

    wiki_resp = client.get("/api/wiki?topic=TAGS")
    assert wiki_resp.status_code == 200
    assert "#cgroup" in wiki_resp.json()["content"]

    terms_resp = client.post("/api/terms", json={"terms": ["WebConsole2"]})
    assert terms_resp.status_code == 200
    assert terms_resp.json()["added"] == ["WebConsole2"]

    doc_sec_resp = client.get(f"/api/doc/{note_id}?section=现象")
    assert doc_sec_resp.status_code == 200
    assert "内存告警" in doc_sec_resp.json()["content"]

    assert client.get("/api/doctor").status_code == 200
    assert client.post("/api/ingest", json={"use_llm": False}).status_code == 200
    assert client.post("/api/prune").status_code == 200
    assert client.post("/api/rebuild", json={"use_llm": False}).status_code == 200
    assert client.post("/api/clear-failures").status_code == 200

    del_resp = client.delete(f"/api/doc/{note_id}?delete_files=true")
    assert del_resp.status_code == 200
    assert client.get(f"/api/doc/{note_id}").status_code == 404
