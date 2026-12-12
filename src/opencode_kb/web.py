"""Zero-CDN local Starlette Web Console & HTTP API for opencode-kb."""

from __future__ import annotations

import logging
import mimetypes
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from opencode_kb.config import KBConfig, load_config
from opencode_kb.pipeline import KnowledgeBaseService, UploadTooLargeError

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_ALLOWED_STATIC_ASSETS = {
    "theme-init.js": "application/javascript; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
}

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "img-src 'self' data:; "
        "style-src 'self'; "
        "script-src 'self'; "
        "connect-src 'self'; "
        "base-uri 'none'; "
        "form-action 'self'"
    ),
}


def _extract_hostname(raw_host: str) -> str:
    val = raw_host.strip()
    if not val:
        return ""
    if val.count(":") > 1 and not val.startswith("["):
        val = f"[{val}]"
    try:
        return (urllib.parse.urlsplit(f"http://{val}").hostname or "").lower()
    except ValueError:
        return ""


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any, allowed_hosts: set[str] | None = None) -> None:
        super().__init__(app)
        self.allowed_hosts = allowed_hosts or {"127.0.0.1", "localhost", "::1", "testserver"}

    @staticmethod
    def _attach_headers(response: Response) -> Response:
        for key, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        return response

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        host_header = request.headers.get("host", "")
        if host_header:
            hostname = _extract_hostname(host_header)
            if hostname not in self.allowed_hosts:
                return self._attach_headers(
                    _err("拒绝非本机回环 Host 访问，请在本地通过 127.0.0.1 或 localhost 访问。", status_code=403)
                )

        if request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
            sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                return self._attach_headers(
                    _err("出于本地安全限制，已拦截跨站写入请求。", status_code=403)
                )
            origin = (request.headers.get("origin") or "").strip()
            if origin:
                try:
                    origin_host = (urllib.parse.urlsplit(origin).hostname or "").lower()
                except ValueError:
                    origin_host = ""
                if origin_host not in self.allowed_hosts:
                    return self._attach_headers(
                        _err("出于本地安全限制，已拦截非同源写入请求。", status_code=403)
                    )

        response = await call_next(request)
        return self._attach_headers(response)


def _parse_bool_param(val: str | None, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_param(val: str | None, default: int, *, minimum: int = 1, maximum: int = 500) -> int:
    if val is None or val == "":
        return default
    try:
        parsed = int(val)
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))


def _err(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def create_web_app(
    config: KBConfig | None = None,
    service: KnowledgeBaseService | None = None,
) -> Starlette:
    """Build the Starlette Web Console ASGI application."""
    cfg = config or load_config()
    kb = service or KnowledgeBaseService(cfg)

    def index_page(_: Request) -> Response:
        html_path = _STATIC_DIR / "index.html"
        if not html_path.is_file():
            return _err("前端页面资源缺失。", status_code=500)
        return Response(
            content=html_path.read_text(encoding="utf-8"),
            media_type="text/html; charset=utf-8",
        )

    def static_asset(request: Request) -> Response:
        filename = request.path_params.get("filename", "")
        media_type = _ALLOWED_STATIC_ASSETS.get(filename)
        if media_type is None:
            return _err("请求的静态资源不存在。", status_code=404)
        file_path = _STATIC_DIR / filename
        if not file_path.is_file():
            return _err("请求的静态资源未找到。", status_code=404)
        return Response(
            content=file_path.read_text(encoding="utf-8"),
            media_type=media_type,
        )

    def kb_asset(request: Request) -> Response:
        raw_rel = request.path_params.get("asset_path", "")
        resolved = kb.resolve_asset_path(raw_rel)
        if resolved is None:
            return _err("找不到请求的附图文件。", status_code=404)
        mime, _ = mimetypes.guess_type(str(resolved))
        return FileResponse(str(resolved), media_type=mime or "application/octet-stream")

    def api_status(_: Request) -> JSONResponse:
        return JSONResponse(kb.status())

    def api_topics(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "topics": kb.storage.list_topics(),
                "tags": kb.storage.list_tags(),
            }
        )

    def api_docs(request: Request) -> JSONResponse:
        qp = request.query_params
        topic = qp.get("topic") or None
        tag = qp.get("tag") or None
        only_notes = _parse_bool_param(qp.get("only_notes"), default=False)
        limit = _parse_int_param(qp.get("limit"), default=50, minimum=1, maximum=500)
        return JSONResponse(kb.list_docs(topic=topic, tag=tag, only_notes=only_notes, limit=limit))

    def api_search(request: Request) -> JSONResponse:
        qp = request.query_params
        q = (qp.get("q") or "").strip()
        if not q:
            return _err("请输入检索关键词或报错码。", status_code=400)

        extra_terms: list[str] = []
        for raw_extra in qp.getlist("extra"):
            for part in raw_extra.replace("，", ",").split(","):
                cleaned = part.strip()
                if cleaned:
                    extra_terms.append(cleaned)

        topic = qp.get("topic") or None
        tag = qp.get("tag") or None
        only_notes = _parse_bool_param(qp.get("only_notes"), default=False)
        top_k = _parse_int_param(qp.get("top_k"), default=cfg.search.default_top_k, minimum=1, maximum=50)
        rerank = _parse_bool_param(qp.get("rerank"), default=True)

        t0 = time.perf_counter()
        result = kb.search(
            query=q,
            extra_terms=extra_terms or None,
            topic=topic,
            tag=tag,
            only_notes=only_notes,
            top_k=top_k,
            rerank=rerank,
        )
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return JSONResponse(result)

    def api_read_doc(request: Request) -> JSONResponse:
        doc_id = urllib.parse.unquote(request.path_params.get("doc_id", "")).strip()
        if not doc_id:
            return _err("缺少文档编号（doc_id）。", status_code=400)
        qp = request.query_params
        section = qp.get("section") or None
        max_chars = _parse_int_param(qp.get("max_chars"), default=30000, minimum=500, maximum=200000)
        res = kb.read_doc(doc_id=doc_id, section=section, max_chars=max_chars)
        if not res.get("found"):
            return JSONResponse(res, status_code=404)
        res["asset_urls"] = [f"/api/assets/{a}" for a in (res.get("assets") or [])]
        return JSONResponse(res)

    async def api_save_note(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return _err("请求体必须是合法 JSON。", status_code=400)
        if not isinstance(payload, dict):
            return _err("请求体格式不正确。", status_code=400)

        title = str(payload.get("title") or "")
        content = str(payload.get("content") or "")
        raw_topic = payload.get("topic")
        topic: str | None = (str(raw_topic).strip() or None) if raw_topic is not None else None
        raw_tags = payload.get("tags") or []
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.replace("，", ",").split(",") if t.strip()]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        else:
            tags = []
        mode = str(payload.get("mode") or "overwrite")
        use_llm = bool(payload.get("use_llm", True))

        try:
            res = await run_in_threadpool(
                kb.save_note,
                title=title,
                content=content,
                topic=topic,
                tags=tags,
                use_llm=use_llm,
                mode=mode,
            )
            return JSONResponse(res)
        except ValueError as exc:
            return _err(str(exc), status_code=400)

    def api_delete_doc(request: Request) -> JSONResponse:
        doc_id = urllib.parse.unquote(request.path_params.get("doc_id", "")).strip()
        if not doc_id:
            return _err("缺少要删除的文档编号。", status_code=400)
        delete_files = _parse_bool_param(request.query_params.get("delete_files"), default=False)
        res = kb.delete_doc(doc_id=doc_id, delete_files=delete_files)
        if not res.get("deleted"):
            return JSONResponse(res, status_code=404)
        return JSONResponse(res)

    async def api_update_doc(request: Request) -> JSONResponse:
        doc_id = urllib.parse.unquote(request.path_params.get("doc_id", "")).strip()
        if not doc_id:
            return _err("缺少要更新的文档编号。", status_code=400)
        try:
            payload = await request.json()
        except Exception:
            return _err("请求体必须是合法 JSON。", status_code=400)
        if not isinstance(payload, dict):
            return _err("请求体格式不正确。", status_code=400)

        topic_val = payload.get("topic")
        topic: str | None = (str(topic_val).strip() or None) if topic_val is not None else None
        raw_tags = payload.get("tags")
        tags: list[str] | None
        if raw_tags is None:
            tags = None
        elif isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.replace("，", ",").split(",") if t.strip()]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        else:
            return _err("tags 必须是字符串或数组。", status_code=400)
        summary_val = payload.get("summary")
        summary: str | None = str(summary_val).strip() if summary_val is not None else None
        title_val = payload.get("title")
        title: str | None = (str(title_val).strip() or None) if title_val is not None else None

        res = await run_in_threadpool(
            kb.update_doc_metadata,
            doc_id,
            topic=topic,
            tags=tags,
            summary=summary,
            title=title,
        )
        if not res.get("updated"):
            return JSONResponse(res, status_code=404)
        return JSONResponse(res)

    async def api_ingest(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            return _err("请求体格式不正确。", status_code=400)
        target = payload.get("path") or None
        allowed_ingest, resolved_target = kb.is_ingest_path_allowed_for_web(target)
        if not allowed_ingest:
            return _err(
                f"出于本地安全限制，网页端仅允许入库知识库根目录或配置白名单内的目录：{resolved_target}",
                status_code=403,
            )
        force = bool(payload.get("force", False))
        use_llm = bool(payload.get("use_llm", True))
        try:
            res = await run_in_threadpool(
                kb.ingest_path,
                target_path=target,
                force=force,
                use_llm=use_llm,
            )
            return JSONResponse(res)
        except FileNotFoundError as exc:
            return _err(str(exc), status_code=404)
        except Exception as exc:
            return _err(f"入库失败：{exc}", status_code=500)

    async def api_upload(request: Request) -> JSONResponse:
        raw_name = request.query_params.get("filename") or request.headers.get("X-Filename") or ""
        filename = urllib.parse.unquote(raw_name).strip()
        force = _parse_bool_param(request.query_params.get("force"), default=False)
        use_llm = _parse_bool_param(request.query_params.get("use_llm"), default=True)

        max_upload_mb = kb.config.web.max_upload_mb
        max_upload_bytes = max_upload_mb * 1024 * 1024

        raw_content_length = request.headers.get("content-length")
        if raw_content_length is not None:
            try:
                content_length = int(raw_content_length.strip())
            except ValueError:
                content_length = None
            if content_length is not None and content_length > max_upload_bytes:
                return _err(
                    f"文件体积超出上限（最大允许 {max_upload_mb} MB）。",
                    status_code=413,
                )

        body_buf = bytearray()
        async for chunk in request.stream():
            if not chunk:
                continue
            if len(body_buf) + len(chunk) > max_upload_bytes:
                return _err(
                    f"文件体积超出上限（最大允许 {max_upload_mb} MB）。",
                    status_code=413,
                )
            body_buf.extend(chunk)

        try:
            res = await run_in_threadpool(
                kb.upload_and_ingest,
                filename=filename,
                data=bytes(body_buf),
                force=force,
                use_llm=use_llm,
            )
            return JSONResponse(res)
        except UploadTooLargeError as exc:
            return _err(str(exc), status_code=413)
        except ValueError as exc:
            return _err(str(exc), status_code=400)
        except Exception as exc:
            return _err(f"上传入库失败：{exc}", status_code=500)

    def api_wiki(request: Request) -> JSONResponse:
        qp = request.query_params
        topic = qp.get("topic") or None
        max_chars = _parse_int_param(
            qp.get("max_chars"), default=cfg.search.wiki_max_chars, minimum=500, maximum=200000
        )
        content = kb.browse_wiki(topic=topic, max_chars=max_chars)
        return JSONResponse({"topic": topic or "INDEX", "content": content})

    async def api_terms(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return _err("请求体必须是合法 JSON。", status_code=400)
        if not isinstance(payload, dict) or not isinstance(payload.get("terms"), list):
            return _err("请提供 terms 字符串数组。", status_code=400)
        terms = [str(t).strip() for t in payload["terms"] if str(t).strip()]
        if not terms:
            return _err("请至少输入一个有效专有名词。", status_code=400)
        res = await run_in_threadpool(kb.add_custom_terms, terms)
        return JSONResponse(res)

    def api_prune(_: Request) -> JSONResponse:
        return JSONResponse(kb.prune_missing())

    async def api_rebuild(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        use_llm = bool(payload.get("use_llm", False)) if isinstance(payload, dict) else False
        res = await run_in_threadpool(kb.rebuild_index, use_llm=use_llm)
        return JSONResponse(res)

    def api_clear_failures(_: Request) -> JSONResponse:
        return JSONResponse(kb.clear_failures())

    def api_doctor(request: Request) -> JSONResponse:
        check_llm = _parse_bool_param(request.query_params.get("check_llm"), default=False)
        return JSONResponse(kb.doctor(check_llm=check_llm))

    async def api_lint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        with_llm = bool(payload.get("with_llm", False)) if isinstance(payload, dict) else False
        res = await run_in_threadpool(kb.lint_kb, with_llm=with_llm)
        return JSONResponse(res)

    async def api_enrich(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        only_fallback = bool(payload.get("only_fallback", True))
        raw_limit = payload.get("limit")
        limit = int(raw_limit) if isinstance(raw_limit, int) and raw_limit > 0 else None
        res = await run_in_threadpool(kb.enrich_docs, only_fallback=only_fallback, limit=limit)
        return JSONResponse(res)

    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/assets/{filename:str}", static_asset, methods=["GET"]),
        Route("/api/assets/{asset_path:path}", kb_asset, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/topics", api_topics, methods=["GET"]),
        Route("/api/docs", api_docs, methods=["GET"]),
        Route("/api/search", api_search, methods=["GET"]),
        Route("/api/doc/{doc_id:path}", api_read_doc, methods=["GET"]),
        Route("/api/doc/{doc_id:path}", api_update_doc, methods=["PATCH"]),
        Route("/api/doc/{doc_id:path}", api_delete_doc, methods=["DELETE"]),
        Route("/api/notes", api_save_note, methods=["POST"]),
        Route("/api/ingest", api_ingest, methods=["POST"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/wiki", api_wiki, methods=["GET"]),
        Route("/api/terms", api_terms, methods=["POST"]),
        Route("/api/prune", api_prune, methods=["POST"]),
        Route("/api/rebuild", api_rebuild, methods=["POST"]),
        Route("/api/clear-failures", api_clear_failures, methods=["POST"]),
        Route("/api/doctor", api_doctor, methods=["GET"]),
        Route("/api/lint", api_lint, methods=["POST"]),
        Route("/api/enrich", api_enrich, methods=["POST"]),
    ]

    allowed_hosts = {"127.0.0.1", "localhost", "::1", "testserver"}
    cfg_host = _extract_hostname(cfg.web.host)
    if cfg_host and cfg_host not in {"0.0.0.0", "::"}:
        allowed_hosts.add(cfg_host)

    app = Starlette(routes=routes)
    app.add_middleware(_SecurityHeadersMiddleware, allowed_hosts=allowed_hosts)
    return app


def run_web_console(
    config: KBConfig,
    host: str | None = None,
    port: int | None = None,
    open_browser: bool = False,
) -> None:
    """Initialize workspace if needed and launch Uvicorn for the local Web Console."""
    import uvicorn

    kb = KnowledgeBaseService(config)
    kb.init_workspace()
    app = create_web_app(config=config, service=kb)

    bind_host = host or config.web.host
    bind_port = port or config.web.port
    open_host = "127.0.0.1" if bind_host.strip() in {"0.0.0.0", "::", ""} else bind_host
    url = f"http://{open_host}:{bind_port}/"

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=bind_host, port=bind_port, log_level="info")
