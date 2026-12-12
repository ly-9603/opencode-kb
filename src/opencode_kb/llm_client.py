"""OpenAI-compatible client tailored for intranet DeepSeek-V4.1-Flash-1017 + optional Embedding hook."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from opencode_kb.config import EmbeddingHookConfig, KBConfig, LLMConfig

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_ORPHAN_CLOSE_RE = re.compile(r"\A.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TOC_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_TOC_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_NON_RETRYABLE_STATUS = frozenset({400, 401, 403, 404, 422})


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,，;；]+", value)
        raw = [p.strip() for p in parts]
    elif isinstance(value, (list, tuple, set)):
        raw = [str(item).strip() for item in value]
    else:
        raw = [str(value).strip()]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


class DocumentEnrichment(BaseModel):
    """Structured metadata produced at write-time for semantic recall and wiki navigation."""

    title: str
    topic: str = "未分类"
    tags: list[str] = Field(default_factory=list)
    summary: str = ""
    synonyms: list[str] = Field(default_factory=list)
    hypothetical_questions: list[str] = Field(default_factory=list)


class LLMClient:
    """Client wrapping intranet DeepSeek-V4.1-Flash-1017 with retries and offline fallbacks."""

    def __init__(
        self,
        config: KBConfig | LLMConfig,
        openai_client: Any = None,
    ) -> None:
        if isinstance(config, KBConfig):
            self._kb_config: KBConfig | None = config
            self.llm_config = config.llm
            self.embedding_config = config.embedding
        else:
            self._kb_config = None
            self.llm_config = config
            self.embedding_config = EmbeddingHookConfig()
        self._client = openai_client
        self._client_lock = threading.Lock()
        self._embed_client: httpx.Client | None = None

    def _effective_api_key(self) -> str:
        if self._kb_config is not None:
            return self._kb_config.resolve_api_key()
        if self.llm_config.api_key:
            return self.llm_config.api_key
        for env_name in ("LLM_API_KEY", self.llm_config.api_key_env, "DEEPSEEK_API_KEY"):
            if env_name:
                val = os.environ.get(env_name, "").strip()
                if val:
                    return val
        return ""

    def _effective_embedding_api_key(self) -> str:
        if self._kb_config is not None:
            return self._kb_config.resolve_embedding_api_key()
        if self.embedding_config.api_key:
            return self.embedding_config.api_key
        for env_name in ("EMBEDDING_API_KEY", self.embedding_config.api_key_env):
            if env_name:
                val = os.environ.get(env_name, "").strip()
                if val:
                    return val
        return ""

    def is_available(self) -> bool:
        """Return True when an intranet endpoint and key (or injected client) are configured."""
        if self.llm_config.disabled:
            return False
        if self._client is not None:
            return True
        return bool(self.llm_config.base_url.strip() and self._effective_api_key())

    def is_embedding_available(self) -> bool:
        """Return True when optional internal Embedding HTTP API is enabled and configured."""
        return bool(
            self.embedding_config.enabled
            and self.embedding_config.api_url.strip()
            and self.embedding_config.model.strip()
        )

    def _get_client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI

                    self._client = OpenAI(
                        base_url=self.llm_config.base_url.strip(),
                        api_key=self._effective_api_key(),
                        timeout=self.llm_config.timeout_seconds,
                    )
        return self._client

    @staticmethod
    def _extract_message_text(response: Any) -> str:
        if isinstance(response, str):
            return response
        choices = getattr(response, "choices", None)
        if not choices:
            return ""
        msg = getattr(choices[0], "message", None)
        if msg is None:
            return ""
        content = getattr(msg, "content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts).strip()
        return str(content or "").strip()

    @staticmethod
    def _strip_think_tags(raw_text: str) -> str:
        cleaned = _THINK_BLOCK_RE.sub("", raw_text)
        if "</think>" in cleaned.lower():
            try:
                json.loads(cleaned.strip())
                return cleaned.strip()
            except json.JSONDecodeError:
                cleaned = _THINK_ORPHAN_CLOSE_RE.sub("", cleaned, count=1)
        if "<think>" in cleaned.lower():
            try:
                json.loads(cleaned.strip())
                return cleaned.strip()
            except json.JSONDecodeError:
                cleaned = _THINK_UNCLOSED_OPEN_RE.sub("", cleaned)
        return cleaned.strip()

    @staticmethod
    def _extract_json(raw_text: str) -> dict[str, Any] | list[Any]:
        cleaned = LLMClient._strip_think_tags(raw_text)
        decoder = json.JSONDecoder()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass

        for fence_match in _JSON_FENCE_RE.finditer(cleaned):
            fenced = fence_match.group(1).strip()
            if not fenced:
                continue
            try:
                parsed = json.loads(fenced)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except json.JSONDecodeError:
                pass
            for m in re.finditer(r"[\{\[]", fenced):
                try:
                    obj, _ = decoder.raw_decode(fenced, m.start())
                    if isinstance(obj, (dict, list)):
                        return obj
                except json.JSONDecodeError:
                    continue

        found_candidate = False
        for m in re.finditer(r"[\{\[]", cleaned):
            found_candidate = True
            try:
                obj, _ = decoder.raw_decode(cleaned, m.start())
                if isinstance(obj, (dict, list)):
                    return obj
            except json.JSONDecodeError:
                continue

        if not found_candidate:
            raise ValueError("No JSON object or array found in LLM response")
        raise ValueError("Malformed JSON boundaries in LLM response")

    @staticmethod
    def _extract_toc(content: str, max_items: int = 80) -> str:
        headings: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0
        for line in content.splitlines():
            fm = _TOC_FENCE_RE.match(line)
            if fm:
                marker = fm.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                    in_fence = False
                continue
            if in_fence:
                continue
            hm = _TOC_HEADING_RE.match(line)
            if hm:
                indent = "  " * (len(hm.group(1)) - 1)
                headings.append(f"{indent}- {hm.group(2).strip()}")
                if len(headings) >= max_items:
                    break
        return "\n".join(headings)

    @staticmethod
    def _status_code_from_error(exc: Exception) -> int | None:
        code = getattr(exc, "status_code", None)
        if isinstance(code, int):
            return code
        resp = getattr(exc, "response", None)
        resp_code = getattr(resp, "status_code", None)
        return resp_code if isinstance(resp_code, int) else None

    def _chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        max_retries_override: int | None = None,
        timeout_override: float | None = None,
    ) -> str:
        client = self._get_client()
        attempts = max(1, int(max_retries_override if max_retries_override is not None else self.llm_config.max_retries))
        base_delay = max(0.0, float(self.llm_config.retry_backoff_seconds))

        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                req_kwargs: dict[str, Any] = {
                    "model": self.llm_config.model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_tokens": max_tokens,
                }
                if timeout_override is not None:
                    req_kwargs["timeout"] = timeout_override
                response = client.chat.completions.create(**req_kwargs)
                return self._extract_message_text(response)
            except Exception as exc:
                last_exc = exc
                status_code = self._status_code_from_error(exc)
                if status_code in _NON_RETRYABLE_STATUS or attempt + 1 >= attempts:
                    raise
                sleep_s = min(15.0, base_delay * (2**attempt))
                logger.warning(
                    "LLM transient error (attempt %d/%d, retry in %.1fs): %s",
                    attempt + 1,
                    attempts,
                    sleep_s,
                    exc,
                )
                if sleep_s > 0:
                    time.sleep(sleep_s)
        assert last_exc is not None
        raise last_exc

    def ping(self) -> tuple[bool, str]:
        """Verify live connectivity to the configured intranet DeepSeek endpoint."""
        if not self.is_available():
            return False, "LLM disabled or base_url/api_key missing"
        try:
            short_timeout = min(float(self.llm_config.timeout_seconds), 10.0)
            reply = self._chat(
                [{"role": "user", "content": "Reply with OK"}],
                max_tokens=64,
                max_retries_override=1,
                timeout_override=short_timeout,
            )
            cleaned = self._strip_think_tags(reply) or reply
            return True, cleaned[:80]
        except Exception as exc:
            return False, str(exc)

    def vision_page_to_markdown(
        self,
        image_bytes: bytes,
        context_hint: str = "",
    ) -> str:
        """Transcribe a scanned PDF page or diagram image into structured Markdown."""
        if not self.is_available():
            return ""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = (
            "你是一个高精度技术文档解析助手。请把这张文档页面图像准确转换为结构化 Markdown：\n"
            "1. 忠实转录所有可见中文与英文正文、标题层级、公式、参数与报错码，禁止臆测。\n"
            "2. 所有表格必须还原为标准 Markdown 表格。\n"
            "3. 若包含架构图、流程图、时序图或拓扑图，请用简明文字说明组件关系，并补充一个清晰的 Mermaid 代码块。\n"
            "4. 直接输出 Markdown 正文，不要加多余寒暄。"
        )
        if context_hint:
            prompt = f"{prompt}\n补充上下文：{context_hint}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        try:
            raw = self._chat(messages, max_tokens=4096)
            return self._strip_think_tags(raw)
        except Exception as exc:
            logger.warning("Vision parsing failed, keeping text fallback: %s", exc)
            return ""

    @staticmethod
    def fallback_enrichment(
        title: str,
        content: str,
        default_topic: str = "未分类",
        default_tags: list[str] | None = None,
    ) -> DocumentEnrichment:
        """Deterministic offline fallback when LLM is disabled or unreachable."""
        plain_lines = [
            ln.strip("#> -*`\t ")
            for ln in content.splitlines()
            if ln.strip() and not ln.strip().startswith("<!--")
        ]
        summary_raw = " ".join(plain_lines)
        summary = summary_raw[:180].strip()
        if len(summary_raw) > 180:
            summary += "..."
        return DocumentEnrichment(
            title=title,
            topic=default_topic or "未分类",
            tags=list(default_tags or []),
            summary=summary,
            synonyms=[],
            hypothetical_questions=[],
        )

    def enrich_document(
        self,
        title: str,
        content: str,
        existing_topics: list[str] | None = None,
        default_topic: str = "未分类",
        default_tags: list[str] | None = None,
    ) -> DocumentEnrichment:
        """Generate summary, topic, tags, synonyms, and hypothetical questions at write-time."""
        if not self.is_available() or not self.llm_config.enable_enrichment:
            return self.fallback_enrichment(
                title=title,
                content=content,
                default_topic=default_topic,
                default_tags=default_tags,
            )

        excerpt = content
        if len(content) > 28000:
            toc = self._extract_toc(content)
            toc_section = f"文档全局目录大纲：\n{toc}\n\n" if toc else ""
            excerpt = (
                toc_section
                + content[:24000]
                + "\n\n...[中间内容已省略]...\n\n"
                + content[-4000:]
            )

        topics_hint = (
            ", ".join(existing_topics or [])
            or "暂无（请凝练一个简短中文主题词，如 运维/架构/研发规范/数据库）"
        )
        prompt = (
            "请分析以下技术文档并输出严格 JSON（不要输出其他解释文字），用于个人知识库语义索引与 Wiki 归类。\n"
            f"已有主题列表：[{topics_hint}]\n"
            f"当前标题：{title}\n\n"
            "输出 JSON 字段要求：\n"
            '- "title": 简洁明确的文档标题（字符串）\n'
            '- "topic": 优先复用已有主题列表中最贴近的主题；若都不合适再新建简短主题名（字符串）\n'
            '- "tags": 3~6 个核心标签（字符串数组）\n'
            '- "summary": 100~200 字高信息密度摘要，概括核心结论与适用场景（字符串）\n'
            '- "synonyms": 8~16 个中英文同义词、缩写、口语别名或相关术语，用于弥补检索词汇鸿沟（字符串数组）\n'
            '- "hypothetical_questions": 3~5 个用户未来检索该文档时最可能提出的自然语言问题（字符串数组）\n\n'
            f"文档内容：\n{excerpt}"
        )
        try:
            raw = self._chat([{"role": "user", "content": prompt}], max_tokens=1500)
            parsed = self._extract_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Enrichment response JSON is not an object")
            tags_val = _coerce_str_list(parsed.get("tags")) or list(default_tags or [])
            return DocumentEnrichment(
                title=str(parsed.get("title") or title).strip() or title,
                topic=str(parsed.get("topic") or default_topic or "未分类").strip() or "未分类",
                tags=tags_val,
                summary=str(parsed.get("summary") or "").strip(),
                synonyms=_coerce_str_list(parsed.get("synonyms")),
                hypothetical_questions=_coerce_str_list(parsed.get("hypothetical_questions")),
            )
        except Exception as exc:
            logger.warning("Document enrichment failed for '%s', using fallback: %s", title, exc)
            return self.fallback_enrichment(
                title=title,
                content=content,
                default_topic=default_topic,
                default_tags=default_tags,
            )

    def expand_query(self, query: str) -> list[str]:
        """Generate 4~6 concise synonym/alias expansion terms on zero-hit retrieval."""
        if not query.strip() or not self.is_available():
            return []
        prompt = (
            "你是一个知识库检索词扩展助手。当前查询在词法检索中未命中结果，请给出 4~6 个最相关的中英文同义词、技术缩写或相近表达。\n"
            f"原始查询：{query}\n"
            '请只输出 JSON：{"terms": ["词1", "词2", ...]}'
        )
        try:
            raw = self._chat([{"role": "user", "content": prompt}], max_tokens=256)
            parsed = self._extract_json(raw)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("terms"), list):
                return []
            seen: set[str] = set()
            terms: list[str] = []
            for item in parsed["terms"]:
                val = str(item).strip()
                if val and val.lower() not in seen and val.lower() != query.strip().lower():
                    seen.add(val.lower())
                    terms.append(val)
                if len(terms) >= 6:
                    break
            return terms
        except Exception as exc:
            logger.warning("Zero-hit query expansion failed: %s", exc)
            return []

    def rerank_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Listwise rerank retrieval candidates using DeepSeek-V4.1-Flash."""
        if (
            not candidates
            or len(candidates) <= 1
            or not self.is_available()
            or not self.llm_config.enable_rerank
        ):
            return candidates[:top_k]

        lines: list[str] = []
        id_map: dict[int, dict[str, Any]] = {}
        for idx, cand in enumerate(candidates, start=1):
            id_map[idx] = cand
            snippet = str(cand.get("snippet", "")).replace("\n", " ")[:320]
            summary = str(cand.get("summary", "")).replace("\n", " ")[:180]
            tags = ",".join(str(t) for t in (cand.get("tags") or []))
            kind = "笔记" if cand.get("is_note") else "文档"
            page_num = cand.get("page_num")
            page_info = f" | 页码: {page_num}" if page_num is not None else ""
            lines.append(
                f"[{idx}] 类型: {kind} | 标题: {cand.get('title', '')} | 主题: {cand.get('topic', '')} | "
                f"标签: [{tags}] | 章节: {cand.get('section_path', '')}{page_info} | "
                f"摘要: {summary} | 片段: {snippet}"
            )

        prompt = (
            "你是个人知识库检索精排器。请根据用户查询，对下面候选片段按真实相关性从高到低排序，并剔除明显无关的噪声候选。\n"
            f"用户查询：{query}\n\n"
            "候选列表：\n"
            + "\n".join(lines)
            + f'\n\n请只输出 JSON：{{"ranked_ids": [相关编号列表，按相关性降序，最多 {top_k} 个；若全无关可返回空数组 []]}}'
        )
        try:
            raw = self._chat([{"role": "user", "content": prompt}], max_tokens=512)
            parsed = self._extract_json(raw)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("ranked_ids"), list):
                raise ValueError("Rerank JSON missing ranked_ids list")

            ordered: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for item in parsed["ranked_ids"]:
                try:
                    cid = int(item)
                except (TypeError, ValueError):
                    continue
                if cid in id_map and cid not in seen_ids:
                    seen_ids.add(cid)
                    cand_copy = dict(id_map[cid])
                    cand_copy["reranked"] = True
                    ordered.append(cand_copy)
                    if len(ordered) >= top_k:
                        break

            if ordered:
                return ordered[:top_k]
            if len(parsed["ranked_ids"]) == 0:
                strong_fallback = [
                    dict(c)
                    for c in candidates
                    if "fts_and_boost" in (c.get("matched_channels") or [])
                    or "trigram" in (c.get("matched_channels") or [])
                ]
                return strong_fallback[:1]
            return candidates[:top_k]
        except Exception as exc:
            logger.warning("Rerank failed, returning RRF order: %s", exc)
            return candidates[:top_k]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Call optional internal OpenAI-compatible Embedding HTTP API when enabled."""
        if not texts or not self.is_embedding_available():
            return []
        url = self.embedding_config.api_url.strip().rstrip("/")
        if not url.endswith("/embeddings"):
            url = f"{url}/embeddings"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self._effective_embedding_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        with self._client_lock:
            if self._embed_client is None:
                self._embed_client = httpx.Client(timeout=self.embedding_config.timeout_seconds)
            client = self._embed_client

        attempts = max(1, int(self.llm_config.max_retries))
        base_delay = max(0.0, float(self.llm_config.retry_backoff_seconds))
        for attempt in range(attempts):
            try:
                resp = client.post(
                    url,
                    json={"model": self.embedding_config.model.strip(), "input": texts},
                    headers=headers,
                )
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data") or []
                data_sorted = sorted(data, key=lambda d: int(d.get("index", 0)))
                return [
                    list(map(float, item["embedding"]))
                    for item in data_sorted
                    if "embedding" in item
                ]
            except Exception as exc:
                status_code = self._status_code_from_error(exc)
                if status_code in _NON_RETRYABLE_STATUS or attempt + 1 >= attempts:
                    logger.warning("Optional embedding API call failed, skipping vectors: %s", exc)
                    return []
                sleep_s = min(10.0, base_delay * (2**attempt))
                if sleep_s > 0:
                    time.sleep(sleep_s)
        return []
