"""Tests for the Starlette zero-CDN Web Console HTTP API, security headers, and asset guard."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.parse
from pathlib import Path

import httpx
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


def test_web_console_streaming_upload_413_cutoff(fake_llm_config: KBConfig) -> None:
    fake_llm_config.web.max_upload_mb = 1
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()

    upload_calls: list[dict[str, object]] = []
    orig_upload = service.upload_and_ingest

    def spy_upload(**kwargs: object) -> dict[str, object]:
        upload_calls.append(kwargs)
        return orig_upload(**kwargs)  # type: ignore[arg-type]

    service.upload_and_ingest = spy_upload  # type: ignore[method-assign]
    app = create_web_app(fake_llm_config, service=service)

    # 1) Oversized Content-Length header must abort with 413 before reading body stream
    body_receive_calls = 0

    async def call_with_oversized_content_length() -> tuple[int, dict[str, object]]:
        sent: list[dict[str, object]] = []

        async def receive() -> dict[str, object]:
            nonlocal body_receive_calls
            body_receive_calls += 1
            return {"type": "http.request", "body": b"x" * 1024, "more_body": False}

        async def send(message: dict[str, object]) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/upload",
            "raw_path": b"/api/upload",
            "query_string": b"filename=header_too_big.txt",
            "headers": [
                (b"host", b"testserver"),
                (b"content-length", str(1024 * 1024 + 1).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")  # type: ignore[arg-type]
        return int(status), json.loads(body.decode("utf-8"))  # type: ignore[arg-type]

    status_hdr, payload_hdr = asyncio.run(call_with_oversized_content_length())
    assert status_hdr == 413
    assert "error" in payload_hdr
    assert body_receive_calls == 0
    assert upload_calls == []

    # 2) Chunked stream without Content-Length must abort as soon as cumulative bytes exceed 1 MiB
    stream_receive_calls = 0

    async def call_with_chunked_stream() -> tuple[int, dict[str, object]]:
        sent: list[dict[str, object]] = []
        chunk = b"z" * (256 * 1024)

        async def receive() -> dict[str, object]:
            nonlocal stream_receive_calls
            stream_receive_calls += 1
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": stream_receive_calls < 10,
            }

        async def send(message: dict[str, object]) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/upload",
            "raw_path": b"/api/upload",
            "query_string": b"filename=stream_too_big.txt",
            "headers": [(b"host", b"testserver")],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")  # type: ignore[arg-type]
        return int(status), json.loads(body.decode("utf-8"))  # type: ignore[arg-type]

    status_stream, payload_stream = asyncio.run(call_with_chunked_stream())
    assert status_stream == 413
    assert "error" in payload_stream
    assert stream_receive_calls == 5  # 4 * 256 KB <= 1 MiB, aborted immediately on 5th chunk
    assert upload_calls == []

    # 3) Also verify via TestClient (chunked generator -> 413) and valid stream -> 200
    client = TestClient(app)

    def oversized_stream():
        chunk = b"z" * (256 * 1024)
        for _ in range(10):
            yield chunk

    stream_resp = client.post(
        "/api/upload?filename=stream_too_big.txt",
        content=oversized_stream(),
    )
    assert stream_resp.status_code == 413
    assert "error" in stream_resp.json()
    assert upload_calls == []

    # 4) Chunked stream within limit succeeds
    def valid_stream():
        yield b"# Streamed Note\n\n"
        yield b"Streaming upload within 1 MiB succeeds."

    ok_resp = client.post(
        "/api/upload?filename=stream_ok.md&use_llm=false",
        content=valid_stream(),
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["ingested"] == 1
    assert len(upload_calls) == 1


def test_web_console_save_note_topic_passthrough(fake_llm_config: KBConfig) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()

    recorded_topics: list[str | None] = []
    orig_save_note = service.save_note

    def spy_save_note(**kwargs: object) -> dict[str, object]:
        recorded_topics.append(kwargs.get("topic"))  # type: ignore[arg-type]
        return orig_save_note(**kwargs)  # type: ignore[arg-type]

    service.save_note = spy_save_note  # type: ignore[method-assign]
    client = TestClient(create_web_app(fake_llm_config, service=service))

    assert (
        client.post(
            "/api/notes",
            json={
                "title": "透传测试笔记",
                "topic": "运维",
                "content": "初始内容。",
                "mode": "overwrite",
                "use_llm": False,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/notes",
            json={
                "title": "透传测试笔记",
                "content": "省略 topic 追加。",
                "mode": "append",
                "use_llm": False,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/notes",
            json={
                "title": "透传测试笔记",
                "topic": "",
                "content": "空字符串 topic 追加。",
                "mode": "append",
                "use_llm": False,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/notes",
            json={
                "title": "透传测试笔记",
                "topic": "   ",
                "content": "空白 topic 追加。",
                "mode": "append",
                "use_llm": False,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/notes",
            json={
                "title": "透传测试笔记",
                "topic": " 架构 ",
                "content": "显式新 topic。",
                "mode": "append",
                "use_llm": False,
            },
        ).status_code
        == 200
    )

    assert recorded_topics == ["运维", None, None, None, "架构"]


def test_web_console_non_blocking_threadpool_routes(fake_llm_config: KBConfig) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()

    main_thread_id = threading.get_ident()
    search_entered = threading.Event()
    release_search = threading.Event()
    ingest_entered = threading.Event()
    release_ingest = threading.Event()
    observed_threads: dict[str, int] = {}

    orig_search = service.search
    orig_ingest = service.ingest_path

    def blocking_search(**kwargs: object) -> dict[str, object]:
        observed_threads["search"] = threading.get_ident()
        search_entered.set()
        assert release_search.wait(timeout=5.0)
        return orig_search(**kwargs)  # type: ignore[arg-type]

    def blocking_ingest(**kwargs: object) -> dict[str, object]:
        observed_threads["ingest"] = threading.get_ident()
        ingest_entered.set()
        assert release_ingest.wait(timeout=5.0)
        return orig_ingest(**kwargs)  # type: ignore[arg-type]

    service.search = blocking_search  # type: ignore[method-assign]
    service.ingest_path = blocking_ingest  # type: ignore[method-assign]
    app = create_web_app(fake_llm_config, service=service)

    async def exercise_concurrency() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            # 1) Sync route (api_search) must run in worker threadpool without blocking /api/status
            search_task = asyncio.create_task(ac.get("/api/search?q=oom&rerank=false"))
            for _ in range(200):
                if search_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert search_entered.is_set()

            status_during_search = await ac.get("/api/status")
            assert status_during_search.status_code == 200
            release_search.set()
            search_resp = await search_task
            assert search_resp.status_code == 200

            # 2) Async POST route (api_ingest) must offload kb.ingest_path to worker threadpool
            ingest_task = asyncio.create_task(ac.post("/api/ingest", json={"use_llm": False}))
            for _ in range(200):
                if ingest_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert ingest_entered.is_set()

            status_during_ingest = await ac.get("/api/status")
            assert status_during_ingest.status_code == 200
            release_ingest.set()
            ingest_resp = await ingest_task
            assert ingest_resp.status_code == 200

    asyncio.run(exercise_concurrency())
    assert observed_threads["search"] != main_thread_id
    assert observed_threads["ingest"] != main_thread_id


def test_web_console_v22_security_guards_and_new_endpoints(
    fake_llm_config: KBConfig,
    tmp_path: Path,
) -> None:
    fake_llm = FakeLLMClient(fake_llm_config)
    service = KnowledgeBaseService(fake_llm_config, llm=fake_llm)
    service.init_workspace()
    client = TestClient(create_web_app(fake_llm_config, service=service))

    # 1) Host header DNS-rebinding protection & cross-site CSRF rejection
    bad_host = client.get("/api/status", headers={"Host": "evil.example:8182"})
    assert bad_host.status_code == 403

    bad_origin = client.post("/api/prune", headers={"Origin": "https://evil.example"})
    assert bad_origin.status_code == 403

    bad_fetch_site = client.post("/api/prune", headers={"Sec-Fetch-Site": "cross-site"})
    assert bad_fetch_site.status_code == 403

    # 2) POST /api/ingest outside kb_root is blocked unless in web.allowed_ingest_roots
    external_dir = tmp_path / "external_docs"
    external_dir.mkdir(parents=True)
    ext_file = external_dir / "ext_secret.txt"
    ext_file.write_text("外部目录测试内容。", encoding="utf-8")

    blocked_ingest = client.post("/api/ingest", json={"path": str(ext_file), "use_llm": False})
    assert blocked_ingest.status_code == 403

    fake_llm_config.web.allowed_ingest_roots.append(str(external_dir))
    allowed_client = TestClient(create_web_app(fake_llm_config, service=service))
    ok_ingest = allowed_client.post("/api/ingest", json={"path": str(ext_file), "use_llm": False})
    assert ok_ingest.status_code == 200
    doc_id = ok_ingest.json()["ingested_doc_ids"][0]

    # 3) PATCH /api/doc/{doc_id}, POST /api/lint, POST /api/enrich
    patch_resp = allowed_client.patch(
        f"/api/doc/{doc_id}",
        json={"topic": "外部导入", "tags": "ext, v22", "summary": "更新摘要"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["topic"] == "外部导入"
    assert patch_resp.json()["tags"] == ["ext", "v22"]

    assert allowed_client.patch("/api/doc/nonexistent-id", json={"topic": "x"}).status_code == 404

    lint_resp = allowed_client.post("/api/lint", json={"with_llm": False})
    assert lint_resp.status_code == 200
    assert lint_resp.json()["ok"] is True

    enrich_resp = allowed_client.post("/api/enrich", json={"only_fallback": True})
    assert enrich_resp.status_code == 200
    assert enrich_resp.json()["llm_available"] is True
