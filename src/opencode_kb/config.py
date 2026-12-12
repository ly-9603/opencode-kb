"""Configuration models, environment overrides, atomic writes, and cross-platform path helpers."""

from __future__ import annotations

import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

_WIN_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MULTI_DASH_RE = re.compile(r"-{2,}")
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class LLMConfig(BaseModel):
    """Configuration for the intranet OpenAI-compatible DeepSeek endpoint."""

    base_url: str = ""
    api_key: str = ""
    api_key_env: str = "DEEPSEEK_API_KEY"
    model: str = "DeepSeek-V4.1-Flash-1017"
    timeout_seconds: float = Field(default=90.0, gt=0.0)
    max_retries: int = Field(default=3, ge=1)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0)
    max_concurrent_pages: int = Field(default=4, ge=1)
    enable_visual_pdf: bool = True
    enable_enrichment: bool = True
    enable_rerank: bool = True
    enable_query_expansion_on_zero_hits: bool = True
    disabled: bool = False


class PDFConfig(BaseModel):
    """Configuration for PDF text extraction vs. visual page routing."""

    min_text_chars_per_page: int = Field(default=80, ge=0)
    visual_if_images: bool = True
    min_image_width: float = Field(default=120.0, ge=0.0)
    min_image_height: float = Field(default=80.0, ge=0.0)
    min_image_area_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    enable_vector_diagram_detection: bool = True
    min_vector_primitives: int = Field(default=35, ge=1)
    render_scale: float = Field(default=1.8, gt=0.2)


class ChunkingConfig(BaseModel):
    """Configuration for markdown-aware chunking."""

    max_chars: int = Field(default=1400, ge=200)
    overlap_chars: int = Field(default=180, ge=0)


class SearchConfig(BaseModel):
    """Configuration for hybrid RRF fusion and reranking."""

    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=25, ge=1)
    default_top_k: int = Field(default=8, ge=1)
    max_chunks_per_doc: int = Field(default=2, ge=1)
    and_boost_weight: float = Field(default=1.2, ge=0.0)
    doc_channel_weight: float = Field(default=1.1, ge=0.0)
    vector_channel_weight: float = Field(default=1.2, ge=0.0)
    wiki_max_chars: int = Field(default=25000, ge=1000)


class EmbeddingHookConfig(BaseModel):
    """Optional future hook if an internal Embedding HTTP API becomes available."""

    enabled: bool = False
    api_url: str = ""
    api_key: str = ""
    api_key_env: str = "EMBEDDING_API_KEY"
    model: str = ""
    timeout_seconds: float = Field(default=30.0, gt=0.0)


class WebConfig(BaseModel):
    """Configuration for the local zero-CDN Web Console."""

    host: str = "127.0.0.1"
    port: int = Field(default=8182, ge=1, le=65535)
    max_upload_mb: int = Field(default=50, ge=1)
    allowed_ingest_roots: list[str] = Field(default_factory=list)


class KBConfig(BaseModel):
    """Root configuration for an opencode-kb workspace."""

    kb_root: Path = Field(default_factory=lambda: Path("./kb-data").resolve())
    llm: LLMConfig = Field(default_factory=LLMConfig)
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    embedding: EmbeddingHookConfig = Field(default_factory=EmbeddingHookConfig)
    web: WebConfig = Field(default_factory=WebConfig)

    @property
    def raw_dir(self) -> Path:
        return self.kb_root / "raw"

    @property
    def docs_dir(self) -> Path:
        return self.kb_root / "docs"

    @property
    def assets_dir(self) -> Path:
        return self.docs_dir / "assets"

    @property
    def notes_dir(self) -> Path:
        return self.kb_root / "notes"

    @property
    def wiki_dir(self) -> Path:
        return self.kb_root / "wiki"

    @property
    def meta_dir(self) -> Path:
        return self.kb_root / ".kb"

    @property
    def db_path(self) -> Path:
        return self.meta_dir / "kb_index.sqlite"

    @property
    def custom_dict_path(self) -> Path:
        return self.meta_dir / "custom_dict.txt"

    @property
    def config_file_path(self) -> Path:
        return self.kb_root / "kb_config.yaml"

    def resolve_api_key(self) -> str:
        """Return effective API key from explicit config or environment variables."""
        if self.llm.api_key:
            return self.llm.api_key
        for env_name in ("LLM_API_KEY", self.llm.api_key_env, "DEEPSEEK_API_KEY"):
            if env_name:
                val = os.environ.get(env_name, "").strip()
                if val:
                    return val
        return ""

    def resolve_embedding_api_key(self) -> str:
        """Return effective API key for optional internal Embedding HTTP API."""
        if self.embedding.api_key:
            return self.embedding.api_key
        for env_name in ("EMBEDDING_API_KEY", self.embedding.api_key_env):
            if env_name:
                val = os.environ.get(env_name, "").strip()
                if val:
                    return val
        return ""


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write binary payload atomically via a short sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".kb.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp_path = path.parent / tmp_name
    try:
        tmp_path.write_bytes(data)
        for attempt in range(3):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.02)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via a sibling temp file and os.replace."""
    atomic_write_bytes(path, content.encode("utf-8"))


def load_config(
    kb_root: str | Path | None = None,
    config_path: str | Path | None = None,
) -> KBConfig:
    """Load KBConfig from YAML and apply environment variable overrides."""
    env_kb_root = os.environ.get("KB_ROOT", "").strip()
    effective_root_raw = kb_root or env_kb_root or None

    yaml_data: dict[str, Any] = {}
    candidate_cfg: Path | None = None
    if config_path is not None:
        candidate_cfg = Path(config_path).expanduser().resolve()
    elif effective_root_raw is not None:
        candidate_cfg = Path(effective_root_raw).expanduser().resolve() / "kb_config.yaml"
    else:
        local_cfg = Path("./kb_config.yaml").resolve()
        default_cfg = Path("./kb-data/kb_config.yaml").resolve()
        candidate_cfg = local_cfg if local_cfg.is_file() else default_cfg

    if candidate_cfg is not None and candidate_cfg.is_file():
        raw_loaded = yaml.safe_load(candidate_cfg.read_text(encoding="utf-8"))
        if isinstance(raw_loaded, dict):
            yaml_data = raw_loaded

    if effective_root_raw is not None:
        resolved_root = Path(effective_root_raw).expanduser().resolve()
    elif yaml_data.get("kb_root"):
        yaml_root_p = Path(str(yaml_data["kb_root"])).expanduser()
        if not yaml_root_p.is_absolute() and candidate_cfg is not None:
            resolved_root = (candidate_cfg.parent / yaml_root_p).resolve()
        else:
            resolved_root = yaml_root_p.resolve()
    elif config_path is not None and candidate_cfg is not None:
        resolved_root = candidate_cfg.parent
    else:
        resolved_root = Path("./kb-data").resolve()

    yaml_data["kb_root"] = resolved_root
    cfg = KBConfig.model_validate(yaml_data)

    # Environment variable overrides take highest priority over YAML values
    env_base_url = os.environ.get("LLM_BASE_URL", "").strip()
    if env_base_url:
        cfg.llm.base_url = env_base_url

    for env_name in ("LLM_API_KEY", cfg.llm.api_key_env, "DEEPSEEK_API_KEY"):
        if env_name:
            env_api_key = os.environ.get(env_name, "").strip()
            if env_api_key:
                cfg.llm.api_key = env_api_key
                break

    env_model = os.environ.get("LLM_MODEL", "").strip()
    if env_model:
        cfg.llm.model = env_model

    env_timeout = os.environ.get("LLM_TIMEOUT_SECONDS", "").strip()
    if env_timeout:
        try:
            parsed_timeout = float(env_timeout)
            if math.isfinite(parsed_timeout) and parsed_timeout > 0:
                cfg.llm.timeout_seconds = parsed_timeout
        except ValueError:
            pass

    env_disable = os.environ.get("KB_DISABLE_LLM", "").strip()
    if env_disable:
        cfg.llm.disabled = _parse_bool(env_disable)

    env_emb_url = os.environ.get("EMBEDDING_API_URL", "").strip()
    if env_emb_url:
        cfg.embedding.api_url = env_emb_url

    for env_name in ("EMBEDDING_API_KEY", cfg.embedding.api_key_env):
        if env_name:
            env_emb_key = os.environ.get(env_name, "").strip()
            if env_emb_key:
                cfg.embedding.api_key = env_emb_key
                break

    env_emb_model = os.environ.get("EMBEDDING_MODEL", "").strip()
    if env_emb_model:
        cfg.embedding.model = env_emb_model

    if env_emb_url and env_emb_model:
        cfg.embedding.enabled = True

    return cfg


def safe_slug(text: str, max_len: int = 80, max_bytes: int = 160) -> str:
    """Create a Windows/Linux-safe filename slug preserving CJK and ASCII alphanumerics."""
    cleaned = text.strip()
    cleaned = _WIN_FORBIDDEN_RE.sub("-", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned)
    cleaned = _MULTI_DASH_RE.sub("-", cleaned)
    cleaned = cleaned.strip("._- ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._- ")
    if max_bytes > 0:
        while cleaned and len(cleaned.encode("utf-8")) > max_bytes:
            cleaned = cleaned[:-1]
        cleaned = cleaned.rstrip("._- ")
    if not cleaned:
        return "untitled"
    stem = cleaned.split(".", 1)[0].upper()
    if stem in _WIN_RESERVED_NAMES:
        cleaned = f"kb-{cleaned}"
    return cleaned


def to_posix_rel(path: Path, root: Path) -> str:
    """Return a normalized POSIX relative path when inside root, else POSIX full path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
