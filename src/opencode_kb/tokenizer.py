"""Cross-platform hybrid tokenizer for Chinese + English code/technical terms."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from opencode_kb.config import atomic_write_text

_TOKEN_SPAN_RE = re.compile(
    r"\.NET(?![A-Za-z0-9])|[A-Za-z]\+\+|[A-Za-z]#(?![A-Za-z0-9])|[A-Za-z0-9_.\-/]+|[\u4e00-\u9fff]+",
    re.IGNORECASE,
)
_ASCII_SPAN_RE = re.compile(
    r"\.NET(?![A-Za-z0-9])|[A-Za-z]\+\+|[A-Za-z]#(?![A-Za-z0-9])|[A-Za-z0-9_.\-]+",
    re.IGNORECASE,
)
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_DELIM_SPLIT_RE = re.compile(r"[._\-/]+")
_CJK_FILLER_SPLIT_RE = re.compile(
    r"(?:怎么办|为什么|请问|一下|怎么|如何|什么|哪些|可以|介绍|说明|关于|进行|使用|问题|方法|的|了|是|在|和|与|或|有|吗|呢|吧|啊)+"
)
_FULLWIDTH_TRANS = str.maketrans(
    {
        "\u3000": " ",
        **{chr(code): chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)},
        "。": ".",
        "、": ",",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "【": "[",
        "】": "]",
        "《": "<",
        "》": ">",
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
    }
)


def translate_fullwidth(text: str) -> str:
    """Normalize fullwidth ASCII and common CJK punctuation 1-to-1 to halfwidth equivalents."""
    return text.translate(_FULLWIDTH_TRANS)

_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        # Chinese filler/question words
        "怎么",
        "怎么办",
        "如何",
        "什么",
        "为什么",
        "可以",
        "哪些",
        "一下",
        "请问",
        "介绍",
        "说明",
        "关于",
        "一个",
        "这个",
        "那个",
        "进行",
        "使用",
        "问题",
        "方法",
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "或",
        "有",
        "吗",
        "呢",
        "吧",
        "啊",
        # English filler/question words
        "how",
        "what",
        "why",
        "when",
        "where",
        "who",
        "the",
        "is",
        "are",
        "was",
        "were",
        "to",
        "for",
        "in",
        "of",
        "on",
        "at",
        "by",
        "a",
        "an",
        "and",
        "or",
        "with",
        "from",
    }
)


class HybridTokenizer:
    """Tokenizer combining optional jieba with pure-Python CJK + code identifier splitting."""

    def __init__(self, custom_dict_path: Path | None = None) -> None:
        self._jieba = None
        self._custom_dict_path: Path | None = custom_dict_path
        self._custom_dict_mtime: float | None = None
        self._custom_terms: set[str] = set()
        self._max_custom_len: int = 0
        self._load_jieba()
        if custom_dict_path is not None:
            self.load_custom_dict(custom_dict_path)

    def _load_jieba(self) -> None:
        try:
            import jieba  # type: ignore

            jieba.setLogLevel(logging.ERROR)
            self._jieba = jieba
        except Exception:
            self._jieba = None

    @property
    def uses_jieba(self) -> bool:
        return self._jieba is not None

    def load_custom_dict(self, dict_path: Path) -> None:
        """Load domain terms (one per line) into both jieba and fallback matcher."""
        self._custom_dict_path = dict_path
        if not dict_path.is_file():
            self._custom_dict_mtime = None
            return
        try:
            stat = dict_path.stat()
            lines = dict_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return

        self._custom_terms.clear()
        self._max_custom_len = 0
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            term = line.split()[0].strip()
            if not term:
                continue
            lowered = term.lower()
            self._custom_terms.add(lowered)
            if len(lowered) > self._max_custom_len:
                self._max_custom_len = len(lowered)
            if self._jieba is not None:
                try:
                    self._jieba.add_word(term)
                except Exception:
                    pass
        self._custom_dict_mtime = stat.st_mtime

    def reload_if_changed(self) -> bool:
        """Hot-reload custom_dict.txt if its modification time changed on disk."""
        if self._custom_dict_path is None or not self._custom_dict_path.is_file():
            return False
        try:
            mtime = self._custom_dict_path.stat().st_mtime
        except OSError:
            return False
        if self._custom_dict_mtime is not None and mtime == self._custom_dict_mtime:
            return False
        self.load_custom_dict(self._custom_dict_path)
        return True

    def add_terms(self, terms: list[str]) -> list[str]:
        """Persist new custom terms to custom_dict.txt and reload immediately."""
        if self._custom_dict_path is None:
            raise ValueError("custom_dict_path is not configured")

        existing_lines: list[str] = []
        existing_lower: set[str] = set()
        if self._custom_dict_path.is_file():
            existing_lines = self._custom_dict_path.read_text(encoding="utf-8").splitlines()
            for raw in existing_lines:
                line = raw.strip()
                if line and not line.startswith("#"):
                    existing_lower.add(line.split()[0].strip().lower())

        added: list[str] = []
        for term in terms:
            cleaned = term.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in existing_lower:
                continue
            existing_lower.add(key)
            existing_lines.append(cleaned)
            added.append(cleaned)

        if added:
            content = "\n".join(existing_lines).rstrip() + "\n"
            atomic_write_text(self._custom_dict_path, content)
            self.load_custom_dict(self._custom_dict_path)
        return added

    def _tokenize_ascii(self, span: str) -> list[str]:
        tokens: list[str] = []
        low = span.lower()
        if low in {".net", "c++", "c#", "f#"}:
            tokens.append(low)
            if low == ".net":
                tokens.append("net")
            return tokens

        raw_lower = span.strip("._-/").lower()
        if not raw_lower:
            return tokens
        tokens.append(raw_lower)

        parts = [p for p in _DELIM_SPLIT_RE.split(span) if p]
        for part in parts:
            part_lower = part.lower()
            if part_lower != raw_lower:
                tokens.append(part_lower)
            camel_parts = _CAMEL_SPLIT_RE.split(part)
            if len(camel_parts) > 1:
                for cp in camel_parts:
                    cp_lower = cp.lower()
                    if cp_lower and cp_lower != part_lower:
                        tokens.append(cp_lower)
        return tokens

    def _tokenize_cjk(self, run: str, *, query_mode: bool = False) -> list[str]:
        if self._jieba is not None:
            tokens: list[str] = []
            for word in self._jieba.cut_for_search(run):
                w = word.strip()
                if w:
                    tokens.append(w)
            return tokens

        if query_mode:
            # Split filler words first so stopword characters never bleed into boundary bigrams.
            segments = [seg.strip() for seg in _CJK_FILLER_SPLIT_RE.split(run) if seg.strip()]
            if not segments:
                segments = [run]
        else:
            segments = [run]

        tokens: list[str] = []
        for seg in segments:
            # 1) Match custom intranet terms (longest match at each position)
            if self._custom_terms:
                idx = 0
                n = len(seg)
                while idx < n:
                    matched = None
                    end_limit = min(n, idx + self._max_custom_len)
                    for end in range(end_limit, idx + 1, -1):
                        cand = seg[idx:end]
                        if cand in self._custom_terms:
                            matched = cand
                            break
                    if matched:
                        tokens.append(matched)
                        idx += len(matched)
                    else:
                        idx += 1

            # 2) Overlapping 2-grams (+ whole short seg <= 4 chars) for robust recall without jieba
            seg_len = len(seg)
            if seg_len == 1:
                tokens.append(seg)
                continue

            if seg_len <= 4 and seg not in tokens:
                tokens.append(seg)

            for i in range(seg_len - 1):
                bg = seg[i : i + 2]
                if bg not in tokens or i > 0:
                    tokens.append(bg)
        return tokens

    def tokenize(self, text: str, *, query_mode: bool = False) -> list[str]:
        """Split mixed Chinese/English/code text into search tokens."""
        if not text:
            return []
        normalized = text.translate(_FULLWIDTH_TRANS)
        result: list[str] = []
        for match in _TOKEN_SPAN_RE.finditer(normalized):
            span = match.group(0)
            if "\u4e00" <= span[0] <= "\u9fff":
                result.extend(self._tokenize_cjk(span, query_mode=query_mode))
            else:
                result.extend(self._tokenize_ascii(span))
        return result

    def tokenize_for_index(self, text: str) -> str:
        """Return space-delimited tokens suitable for SQLite FTS5 indexing."""
        return " ".join(self.tokenize(text))

    @staticmethod
    def _quote_fts_term(term: str) -> str:
        cleaned = term.replace('"', "").strip()
        if not cleaned:
            return ""
        return f'"{cleaned}"'

    @staticmethod
    def _filter_query_tokens(tokens: list[str]) -> list[str]:
        filtered = [t for t in tokens if t not in _QUERY_STOPWORDS]
        return filtered if filtered else tokens

    def build_fts5_match_query(
        self,
        query: str,
        extra_terms: list[str] | None = None,
    ) -> str:
        """Build an escaped FTS5 OR query with stopword filtering."""
        parts = [query, *(extra_terms or [])]
        raw_tokens: list[str] = []
        seen: set[str] = set()
        for part in parts:
            for tok in self.tokenize(part, query_mode=True):
                if tok not in seen:
                    seen.add(tok)
                    raw_tokens.append(tok)

        effective_tokens = self._filter_query_tokens(raw_tokens)
        quoted = [q for tok in effective_tokens if (q := self._quote_fts_term(tok))]
        return " OR ".join(quoted)

    def build_fts5_and_query(
        self,
        query: str,
        extra_terms: list[str] | None = None,
        max_terms: int = 5,
    ) -> str:
        """Build a high-precision FTS5 AND query from core non-stopword concepts."""
        normalized = " ".join([query, *(extra_terms or [])]).translate(_FULLWIDTH_TRANS)
        core_tokens: list[str] = []
        seen: set[str] = set()

        def add_core(tok: str) -> None:
            t = tok.strip().lower()
            if not t or t in _QUERY_STOPWORDS or t in seen:
                return
            seen.add(t)
            core_tokens.append(t)

        # 1) ASCII / technical tokens (prefer full span e.g. k8s, err_net_9042, or subparts)
        for match in _ASCII_SPAN_RE.finditer(normalized):
            raw_span = match.group(0)
            raw = ".net" if raw_span.lower() == ".net" else raw_span.strip("._-/").lower()
            if raw and raw not in _QUERY_STOPWORDS:
                add_core(raw)

        # 2) CJK tokens: prioritize custom dict / jieba words; else non-overlapping 2-grams
        for match in _CJK_SPAN_RE.finditer(normalized):
            cjk_run = match.group(0)
            if self._jieba is not None:
                for word in self._jieba.cut(cjk_run):
                    w = word.strip()
                    if len(w) >= 2 and w not in _QUERY_STOPWORDS:
                        add_core(w)
                continue

            for seg in _CJK_FILLER_SPLIT_RE.split(cjk_run):
                seg = seg.strip()
                if not seg:
                    continue
                if self._custom_terms:
                    idx = 0
                    n = len(seg)
                    while idx < n:
                        matched = None
                        for end in range(min(n, idx + self._max_custom_len), idx + 1, -1):
                            cand = seg[idx:end]
                            if cand in self._custom_terms:
                                matched = cand
                                break
                        if matched:
                            add_core(matched)
                            idx += len(matched)
                        else:
                            # Emit 2-grams on uncovered slice up to next char
                            if idx + 1 < n:
                                add_core(seg[idx : idx + 2])
                                idx += 2
                            else:
                                idx += 1
                    continue

                if len(seg) == 2:
                    add_core(seg)
                elif len(seg) >= 3:
                    for i in range(0, len(seg) - 1, 2):
                        add_core(seg[i : i + 2])
                    if len(seg) % 2 == 1:
                        add_core(seg[-2:])

        if len(core_tokens) < 2:
            return ""

        quoted = [q for tok in core_tokens[:max_terms] if (q := self._quote_fts_term(tok))]
        if len(quoted) < 2:
            return ""
        return " AND ".join(quoted)

    def build_trigram_query(
        self,
        query: str,
        extra_terms: list[str] | None = None,
    ) -> str:
        """Build an escaped FTS5 trigram query splitting ASCII and CJK boundaries cleanly."""
        parts = [query, *(extra_terms or [])]
        seen: set[str] = set()
        quoted: list[str] = []

        def add_span(span: str) -> None:
            cleaned = span.strip("._-")
            if len(cleaned) < 3:
                return
            lowered = cleaned.lower()
            if lowered in seen or lowered in _QUERY_STOPWORDS:
                return
            seen.add(lowered)
            q = self._quote_fts_term(cleaned)
            if q:
                quoted.append(q)

        for part in parts:
            normalized = part.translate(_FULLWIDTH_TRANS)
            # Separate ASCII and CJK spans so "K8s内存溢出" emits both "K8s" and "内存溢出"
            for m in _ASCII_SPAN_RE.finditer(normalized):
                add_span(m.group(0))
            for m in _CJK_SPAN_RE.finditer(normalized):
                run = m.group(0)
                if len(run) <= 10:
                    add_span(run)
                for seg in _CJK_FILLER_SPLIT_RE.split(run):
                    seg = seg.strip()
                    if 3 <= len(seg) <= 12:
                        add_span(seg)
                    elif len(seg) > 12:
                        for i in range(0, len(seg) - 2, 4):
                            add_span(seg[i : i + 4])
            # Also retain compact mixed spans (e.g. literally "K8s内存溢出") if short
            for m in re.finditer(r"[A-Za-z0-9_.\-\u4e00-\u9fff]+", normalized):
                span = m.group(0).strip("._-")
                if 3 <= len(span) <= 20:
                    add_span(span)

        return " OR ".join(quoted)
