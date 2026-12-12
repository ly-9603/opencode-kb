"""Hybrid 4-channel weighted RRF searcher with zero-hit query expansion and Listwise rerank."""

from __future__ import annotations

import re
from typing import Any

from opencode_kb.config import KBConfig
from opencode_kb.llm_client import LLMClient
from opencode_kb.storage import KBStorage
from opencode_kb.tokenizer import HybridTokenizer, translate_fullwidth


class HybridSearcher:
    """Combines doc-level FTS, chunk BM25 + AND boost, trigram, optional vector, and rerank."""

    def __init__(
        self,
        storage: KBStorage,
        tokenizer: HybridTokenizer,
        config: KBConfig,
        llm: LLMClient | None = None,
    ) -> None:
        self.storage = storage
        self.tokenizer = tokenizer
        self.config = config
        self.llm = llm

    def _make_snippet(
        self,
        content: str,
        query: str,
        extra_terms: list[str] | None,
        max_len: int = 320,
    ) -> str:
        clean = re.sub(r"\s+", " ", content).strip()
        if len(clean) <= max_len:
            return clean

        lower_clean = translate_fullwidth(clean).lower()
        needles: list[str] = []
        seen: set[str] = set()

        def add_needle(term: str) -> None:
            t = translate_fullwidth(term).strip().lower()
            if len(t) >= 2 and t not in seen:
                seen.add(t)
                needles.append(t)

        add_needle(query)
        for et in extra_terms or []:
            add_needle(et)

        raw_tokens = self.tokenizer.tokenize(query)
        for et in extra_terms or []:
            raw_tokens.extend(self.tokenizer.tokenize(et))
        for tok in self.tokenizer._filter_query_tokens(raw_tokens):
            add_needle(tok)

        needles.sort(key=len, reverse=True)

        hit_pos = -1
        for needle in needles:
            pos = lower_clean.find(needle)
            if pos != -1:
                hit_pos = pos
                break

        if hit_pos == -1:
            return clean[:max_len].rstrip() + "..."

        half = max_len // 2
        start = max(0, hit_pos - half)
        end = min(len(clean), start + max_len)
        if end - start < max_len and start > 0:
            start = max(0, end - max_len)

        snippet = clean[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(clean):
            snippet = snippet + "..."
        return snippet

    def search_detailed(
        self,
        query: str,
        extra_terms: list[str] | None = None,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        top_k: int | None = None,
        rerank: bool = True,
        _allow_zero_hit_expand: bool = True,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Execute weighted 4-channel search + RRF + zero-hit expansion + optional reranking."""
        self.tokenizer.reload_if_changed()
        effective_top_k = max(1, top_k or self.config.search.default_top_k)
        pool_limit = max(self.config.search.rerank_candidates * 2, effective_top_k * 3, 40)

        fts_or_query = self.tokenizer.build_fts5_match_query(query, extra_terms)
        fts_and_query = self.tokenizer.build_fts5_and_query(query, extra_terms)
        tri_query = self.tokenizer.build_trigram_query(query, extra_terms)

        with self.storage.connection_scope():
            doc_hits = self.storage.search_docs_fts(
                fts_or_query, topic=topic, tag=tag, only_notes=only_notes, limit=pool_limit
            )
            fts_hits = self.storage.search_fts(
                fts_or_query, topic=topic, tag=tag, only_notes=only_notes, limit=pool_limit
            )
            and_hits = (
                self.storage.search_fts(
                    fts_and_query, topic=topic, tag=tag, only_notes=only_notes, limit=pool_limit
                )
                if fts_and_query
                else []
            )
            tri_hits = (
                self.storage.search_trigram(
                    tri_query, topic=topic, tag=tag, only_notes=only_notes, limit=pool_limit
                )
                if tri_query
                else []
            )

            vec_hits: list[dict[str, Any]] = []
            if self.llm is not None and self.llm.is_embedding_available():
                q_vecs = self.llm.embed_texts([query])
                if q_vecs:
                    vec_hits = self.storage.search_vectors(
                        q_vecs[0],
                        model=self.config.embedding.model.strip(),
                        topic=topic,
                        tag=tag,
                        only_notes=only_notes,
                        limit=pool_limit,
                    )

        if not (doc_hits or fts_hits or and_hits or tri_hits or vec_hits):
            if (
                _allow_zero_hit_expand
                and not extra_terms
                and self.config.llm.enable_query_expansion_on_zero_hits
                and self.llm is not None
                and self.llm.is_available()
            ):
                expanded = self.llm.expand_query(query)
                if expanded:
                    retry_hits, _ = self.search_detailed(
                        query=query,
                        extra_terms=expanded,
                        topic=topic,
                        tag=tag,
                        only_notes=only_notes,
                        top_k=top_k,
                        rerank=rerank,
                        _allow_zero_hit_expand=False,
                    )
                    return retry_hits, expanded
            return [], []

        rrf_k = max(1, self.config.search.rrf_k)
        fused: dict[int, dict[str, Any]] = {}

        def _ensure_fused_entry(row: dict[str, Any]) -> dict[str, Any]:
            cid = int(row["chunk_id"])
            entry = fused.get(cid)
            if entry is None:
                entry = {
                    "chunk_id": cid,
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "topic": row["topic"],
                    "tags": row["tags"],
                    "md_path": row["md_path"],
                    "source_path": row["source_path"],
                    "section_path": row["section_path"],
                    "page_num": row["page_num"],
                    "is_note": row["is_note"],
                    "summary": row["summary"],
                    "snippet": self._make_snippet(row["content"], query, extra_terms),
                    "score": 0.0,
                    "matched_channels": [],
                    "reranked": False,
                }
                fused[cid] = entry
            return entry

        chunk_channels: list[tuple[str, float, list[dict[str, Any]]]] = [
            ("fts_bm25", 1.0, fts_hits),
            ("fts_and_boost", float(self.config.search.and_boost_weight), and_hits),
            ("trigram", 1.0, tri_hits),
            ("vector", float(self.config.search.vector_channel_weight), vec_hits),
        ]

        for channel_name, weight, rows in chunk_channels:
            for rank, row in enumerate(rows, start=1):
                entry = _ensure_fused_entry(row)
                entry["score"] += weight / (rrf_k + rank)
                if channel_name not in entry["matched_channels"]:
                    entry["matched_channels"].append(channel_name)

        best_chunk_by_doc: dict[str, dict[str, Any]] = {}
        for entry in fused.values():
            did = str(entry["doc_id"])
            prev = best_chunk_by_doc.get(did)
            if prev is None or (entry["score"], -entry["chunk_id"]) > (
                prev["score"],
                -prev["chunk_id"],
            ):
                best_chunk_by_doc[did] = entry

        doc_weight = float(self.config.search.doc_channel_weight)
        for rank, row in enumerate(doc_hits, start=1):
            did = str(row["doc_id"])
            target = best_chunk_by_doc.get(did)
            if target is None:
                target = _ensure_fused_entry(row)
                best_chunk_by_doc[did] = target
            target["score"] += doc_weight / (rrf_k + rank)
            if "doc_semantic" not in target["matched_channels"]:
                target["matched_channels"].append("doc_semantic")

        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        expanded_terms_used: list[str] = []

        if (
            _allow_zero_hit_expand
            and not extra_terms
            and len(ranked) == 1
            and not and_hits
            and not tri_hits
            and self.config.llm.enable_query_expansion_on_zero_hits
            and self.llm is not None
            and self.llm.is_available()
        ):
            expanded = self.llm.expand_query(query)
            if expanded:
                expanded_terms_used = expanded
                retry_hits, _ = self.search_detailed(
                    query=query,
                    extra_terms=expanded,
                    topic=topic,
                    tag=tag,
                    only_notes=only_notes,
                    top_k=max(effective_top_k, self.config.search.rerank_candidates),
                    rerank=rerank,
                    _allow_zero_hit_expand=False,
                )
                return retry_hits[:effective_top_k], expanded_terms_used

        max_per_doc = max(1, int(self.config.search.max_chunks_per_doc))
        candidate_cap = max(int(self.config.search.rerank_candidates), effective_top_k)
        diverse_candidates: list[dict[str, Any]] = []
        seen_sections: set[tuple[str, str]] = set()
        doc_counts: dict[str, int] = {}

        for item in ranked:
            section_label = str(item["section_path"])
            if section_label != "正文":
                sec_key = (str(item["doc_id"]), section_label)
                if sec_key in seen_sections:
                    continue
                seen_sections.add(sec_key)
            d_cnt = doc_counts.get(str(item["doc_id"]), 0)
            if d_cnt >= max_per_doc:
                continue
            doc_counts[str(item["doc_id"])] = d_cnt + 1
            item["score"] = round(float(item["score"]), 6)
            diverse_candidates.append(item)
            if len(diverse_candidates) >= candidate_cap:
                break

        if (
            rerank
            and self.config.llm.enable_rerank
            and self.llm is not None
            and self.llm.is_available()
            and len(diverse_candidates) > 1
        ):
            final_hits = self.llm.rerank_candidates(query, diverse_candidates, top_k=effective_top_k)
        else:
            final_hits = diverse_candidates[:effective_top_k]

        for item in final_hits:
            item.pop("chunk_id", None)
        return final_hits, expanded_terms_used

    def search(
        self,
        query: str,
        extra_terms: list[str] | None = None,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        top_k: int | None = None,
        rerank: bool = True,
    ) -> list[dict[str, Any]]:
        """Execute hybrid search and return ranked candidate hits."""
        hits, _ = self.search_detailed(
            query=query,
            extra_terms=extra_terms,
            topic=topic,
            tag=tag,
            only_notes=only_notes,
            top_k=top_k,
            rerank=rerank,
        )
        return hits
