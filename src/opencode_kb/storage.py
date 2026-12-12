"""Single-file SQLite storage (2.0 lean schema) with doc/chunk FTS5, trigram, and optional vectors."""

from __future__ import annotations

import array
import contextlib
import heapq
import json
import logging
import math
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 200
_HAS_SUMPROD = hasattr(math, "sumprod")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _dot_product(a: array.array, b: array.array) -> float:
    if _HAS_SUMPROD:
        return float(math.sumprod(a, b))
    return float(sum(av * bv for av, bv in zip(a, b)))


def _pack_vector(vec: list[float], *, normalize: bool = True) -> bytes:
    arr = array.array("f", (float(x) for x in vec))
    if normalize and arr:
        norm = math.sqrt(_dot_product(arr, arr))
        if norm > 0.0:
            arr = array.array("f", (x / norm for x in arr))
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _cosine_similarity(a: array.array, a_norm: float, b: array.array) -> float:
    if a_norm <= 0.0 or len(a) != len(b):
        return 0.0
    b_norm = math.sqrt(_dot_product(b, b))
    if b_norm <= 0.0:
        return 0.0
    return _dot_product(a, b) / (a_norm * b_norm)


class KBStorage:
    """Manages SQLite persistence, lean 2.0 FTS5 doc/chunk BM25, trigram, and vector indexes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.ensure_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        active = getattr(self._local, "conn", None)
        if active is not None:
            yield active
            return
        conn = self._open_connection()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextlib.contextmanager
    def connection_scope(self) -> Iterator[sqlite3.Connection]:
        """Reuse a single SQLite connection across multiple read queries in the same thread."""
        active = getattr(self._local, "conn", None)
        if active is not None:
            yield active
            return
        conn = self._open_connection()
        self._local.conn = conn
        try:
            yield conn
        finally:
            self._local.conn = None
            conn.close()

    @contextlib.contextmanager
    def batch_transaction(self) -> Iterator[sqlite3.Connection]:
        """Group multiple write operations into a single SQLite transaction on the current thread."""
        active = getattr(self._local, "conn", None)
        if active is not None:
            yield active
            return
        conn = self._open_connection()
        self._local.conn = conn
        try:
            with conn:
                yield conn
        finally:
            self._local.conn = None
            conn.close()

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_path TEXT,
                    md_path TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    synonyms TEXT NOT NULL,
                    hypothetical_questions TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    assets_json TEXT NOT NULL,
                    is_note INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_source_path
                    ON documents(source_path);
                CREATE INDEX IF NOT EXISTS idx_documents_topic
                    ON documents(topic);
                CREATE INDEX IF NOT EXISTS idx_documents_updated_at
                    ON documents(updated_at DESC);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    section_path TEXT NOT NULL,
                    page_num INTEGER,
                    content TEXT NOT NULL,
                    char_count INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
                    ON chunks(doc_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    doc_id UNINDEXED,
                    title_tok,
                    tags_tok,
                    summary_tok,
                    synonyms_tok,
                    questions_tok
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    title_tok,
                    section_tok,
                    content_tok
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_trigram USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    title,
                    section_path,
                    content,
                    tokenize='trigram'
                );

                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunk_vectors_doc_model
                    ON chunk_vectors(doc_id, model);

                CREATE TABLE IF NOT EXISTS ingest_failures (
                    source_path TEXT PRIMARY KEY,
                    error TEXT NOT NULL,
                    failed_at TEXT NOT NULL
                );
                """
            )
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION};")

    @staticmethod
    def _row_to_doc(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json", "[]"))
        d["assets"] = json.loads(d.pop("assets_json", "[]"))
        d["is_note"] = bool(d.get("is_note", 0))
        return d

    @staticmethod
    def _build_doc_filters(
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if topic:
            clauses.append("d.topic = ?")
            params.append(topic)
        if tag:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(d.tags_json) WHERE lower(value) = lower(?))"
            )
            params.append(tag.strip())
        if only_notes:
            clauses.append("d.is_note = 1")
        sql_part = (" AND " + " AND ".join(clauses)) if clauses else ""
        return sql_part, params

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return self._row_to_doc(row)

    def get_doc_by_source_path(self, source_path: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE source_path = ?", (source_path,)
            ).fetchone()
            return self._row_to_doc(row)

    @staticmethod
    def _escape_like(value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    def find_doc_flexible(
        self,
        identifier: str,
        allow_fuzzy: bool = True,
    ) -> dict[str, Any] | None:
        """Resolve a document by exact doc_id, md_path, source_path, or title match."""
        doc = self.get_doc(identifier)
        if doc is not None:
            return doc
        cleaned = identifier.strip()
        if not cleaned:
            return None
        if cleaned != identifier:
            doc = self.get_doc(cleaned)
            if doc is not None:
                return doc
        norm = cleaned.replace("\\", "/")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE md_path = ? OR source_path = ? OR title = ? LIMIT 1",
                (norm, norm, cleaned),
            ).fetchone()
            if row is None and allow_fuzzy:
                escaped_title = self._escape_like(cleaned)
                escaped_norm = self._escape_like(norm)
                row = conn.execute(
                    r"SELECT * FROM documents WHERE title LIKE ? ESCAPE '\' OR md_path LIKE ? ESCAPE '\' LIMIT 1",
                    (f"%{escaped_title}%", f"%{escaped_norm}%"),
                ).fetchone()
            return self._row_to_doc(row)

    def list_docs(
        self,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        filter_sql, params = self._build_doc_filters(topic=topic, tag=tag, only_notes=only_notes)
        sql = f"SELECT * FROM documents d WHERE 1=1{filter_sql} ORDER BY d.updated_at DESC, d.title ASC"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [d for r in rows if (d := self._row_to_doc(r)) is not None]

    @staticmethod
    def _fetch_topics(conn: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT topic, COUNT(*) AS doc_count,
                   SUM(CASE WHEN is_note = 1 THEN 1 ELSE 0 END) AS note_count
            FROM documents
            GROUP BY topic
            ORDER BY doc_count DESC, topic ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def list_topics(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return self._fetch_topics(conn)

    def list_tags(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT MIN(trim(value)) AS tag, COUNT(DISTINCT d.doc_id) AS doc_count
                FROM documents d, json_each(d.tags_json)
                WHERE trim(value) != ''
                GROUP BY lower(trim(value))
                ORDER BY doc_count DESC, lower(trim(value)) ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _delete_doc_indexes(conn: sqlite3.Connection, doc_id: str) -> None:
        doc_row = conn.execute("SELECT rowid FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if doc_row is not None:
            cur = conn.execute("DELETE FROM docs_fts WHERE rowid = ?", (int(doc_row["rowid"]),))
            if cur.rowcount == 0:
                conn.execute("DELETE FROM docs_fts WHERE doc_id = ?", (doc_id,))

        chunk_rows = conn.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        if chunk_rows:
            cur_fts = conn.execute(
                "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            if cur_fts.rowcount != len(chunk_rows):
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            cur_tri = conn.execute(
                "DELETE FROM chunks_trigram WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            if cur_tri.rowcount != len(chunk_rows):
                conn.execute("DELETE FROM chunks_trigram WHERE doc_id = ?", (doc_id,))

        conn.execute("DELETE FROM chunk_vectors WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def upsert_document(
        self,
        doc_record: dict[str, Any],
        chunk_rows: list[dict[str, Any]],
        doc_tokens: dict[str, str],
    ) -> list[int]:
        doc_id = str(doc_record["doc_id"])
        now = utc_now_iso()
        tags_json = json.dumps(doc_record.get("tags", []), ensure_ascii=False)
        assets_json = json.dumps(doc_record.get("assets", []), ensure_ascii=False)
        inserted_chunk_ids: list[int] = []

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            created_at = (
                str(existing["created_at"])
                if existing is not None
                else str(doc_record.get("created_at") or now)
            )
            updated_at = str(doc_record.get("updated_at") or now)

            self._delete_doc_indexes(conn, doc_id)

            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_path, md_path, source_type, content_hash,
                    title, topic, tags_json, summary, synonyms, hypothetical_questions,
                    word_count, page_count, assets_json, is_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    md_path = excluded.md_path,
                    source_type = excluded.source_type,
                    content_hash = excluded.content_hash,
                    title = excluded.title,
                    topic = excluded.topic,
                    tags_json = excluded.tags_json,
                    summary = excluded.summary,
                    synonyms = excluded.synonyms,
                    hypothetical_questions = excluded.hypothetical_questions,
                    word_count = excluded.word_count,
                    page_count = excluded.page_count,
                    assets_json = excluded.assets_json,
                    is_note = excluded.is_note,
                    updated_at = excluded.updated_at
                """,
                (
                    doc_id,
                    doc_record.get("source_path"),
                    str(doc_record["md_path"]),
                    str(doc_record["source_type"]),
                    str(doc_record["content_hash"]),
                    str(doc_record["title"]),
                    str(doc_record["topic"]),
                    tags_json,
                    str(doc_record.get("summary", "")),
                    str(doc_record.get("synonyms", "")),
                    str(doc_record.get("hypothetical_questions", "")),
                    int(doc_record.get("word_count", 0)),
                    int(doc_record.get("page_count", 1)),
                    assets_json,
                    1 if doc_record.get("is_note") else 0,
                    created_at,
                    updated_at,
                ),
            )

            doc_rowid_row = conn.execute(
                "SELECT rowid FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            title_str = str(doc_record["title"])
            title_tok = doc_tokens.get("title_tok", "")
            tags_tok = doc_tokens.get("tags_tok", "")
            summary_tok = doc_tokens.get("summary_tok", "")
            synonyms_tok = doc_tokens.get("synonyms_tok", "")
            questions_tok = doc_tokens.get("questions_tok", "")

            conn.execute(
                """
                INSERT INTO docs_fts (rowid, doc_id, title_tok, tags_tok, summary_tok, synonyms_tok, questions_tok)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(doc_rowid_row["rowid"]),
                    doc_id,
                    title_tok,
                    tags_tok,
                    summary_tok,
                    synonyms_tok,
                    questions_tok,
                ),
            )

            for chunk in chunk_rows:
                c_idx = int(chunk["chunk_index"])
                cur = conn.execute(
                    """
                    INSERT INTO chunks (doc_id, chunk_index, section_path, page_num, content, char_count)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        c_idx,
                        str(chunk["section_path"]),
                        chunk.get("page_num"),
                        str(chunk["content"]),
                        len(str(chunk["content"])),
                    ),
                )
                chunk_id = int(cur.lastrowid)
                inserted_chunk_ids.append(chunk_id)

                conn.execute(
                    """
                    INSERT INTO chunks_fts (rowid, chunk_id, doc_id, title_tok, section_tok, content_tok)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        chunk_id,
                        doc_id,
                        title_tok,
                        str(chunk.get("section_tok", "")),
                        str(chunk.get("content_tok", "")),
                    ),
                )

                conn.execute(
                    """
                    INSERT INTO chunks_trigram (rowid, chunk_id, doc_id, title, section_path, content)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        chunk_id,
                        doc_id,
                        title_str,
                        str(chunk["section_path"]),
                        str(chunk["content"]),
                    ),
                )

            if doc_record.get("source_path"):
                conn.execute(
                    "DELETE FROM ingest_failures WHERE source_path = ?",
                    (doc_record["source_path"],),
                )
        return inserted_chunk_ids

    def upsert_chunk_vectors(
        self,
        doc_id: str,
        model: str,
        rows: list[tuple[int, list[float]]],
    ) -> None:
        if not rows:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM chunk_vectors WHERE doc_id = ? AND model = ?",
                (doc_id, model),
            )
            for chunk_id, vec in rows:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunk_vectors (chunk_id, doc_id, model, dim, vector_blob)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (int(chunk_id), doc_id, model, len(vec), _pack_vector(vec)),
                )

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            self._delete_doc_indexes(conn, doc_id)
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def record_failure(self, source_path: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingest_failures (source_path, error, failed_at)
                VALUES (?, ?, ?)
                ON CONFLICT(source_path) DO UPDATE SET
                    error = excluded.error,
                    failed_at = excluded.failed_at
                """,
                (source_path, error, utc_now_iso()),
            )

    def list_failures(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source_path, error, failed_at FROM ingest_failures ORDER BY failed_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_failures(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM ingest_failures")
            return int(cur.rowcount or 0)

    def search_docs_fts(
        self,
        match_query: str,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        if not match_query.strip():
            return []
        filter_sql, filter_params = self._build_doc_filters(topic=topic, tag=tag, only_notes=only_notes)
        sql = f"""
            SELECT
                c.chunk_id,
                d.doc_id,
                c.chunk_index,
                c.section_path,
                c.page_num,
                c.content,
                d.title,
                d.topic,
                d.tags_json,
                d.md_path,
                d.source_path,
                d.summary,
                d.is_note,
                bm25(docs_fts, 0.0, 6.0, 5.0, 3.0, 5.0, 5.0) AS bm25_score
            FROM docs_fts
            JOIN documents d ON d.doc_id = docs_fts.doc_id
            JOIN chunks c ON c.chunk_id = (
                SELECT c2.chunk_id FROM chunks c2
                WHERE c2.doc_id = d.doc_id
                ORDER BY c2.chunk_index ASC LIMIT 1
            )
            WHERE docs_fts MATCH ?{filter_sql}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params: list[Any] = [match_query, *filter_params, limit]
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("docs_fts query failed (%s): %s", match_query, exc)
            return []

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json", "[]"))
            item["is_note"] = bool(item.get("is_note", 0))
            results.append(item)
        return results

    def search_fts(
        self,
        match_query: str,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        if not match_query.strip():
            return []
        filter_sql, filter_params = self._build_doc_filters(topic=topic, tag=tag, only_notes=only_notes)
        sql = f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                c.chunk_index,
                c.section_path,
                c.page_num,
                c.content,
                d.title,
                d.topic,
                d.tags_json,
                d.md_path,
                d.source_path,
                d.summary,
                d.is_note,
                bm25(chunks_fts, 0.0, 0.0, 5.0, 4.0, 1.0) AS bm25_score
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE chunks_fts MATCH ?{filter_sql}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params: list[Any] = [match_query, *filter_params, limit]

        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("FTS5 query failed (%s): %s", match_query, exc)
            return []

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json", "[]"))
            item["is_note"] = bool(item.get("is_note", 0))
            results.append(item)
        return results

    def search_trigram(
        self,
        trigram_query: str,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        if not trigram_query.strip():
            return []
        filter_sql, filter_params = self._build_doc_filters(topic=topic, tag=tag, only_notes=only_notes)
        sql = f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                c.chunk_index,
                c.section_path,
                c.page_num,
                c.content,
                d.title,
                d.topic,
                d.tags_json,
                d.md_path,
                d.source_path,
                d.summary,
                d.is_note,
                bm25(chunks_trigram, 0.0, 0.0, 3.0, 2.0, 1.0) AS bm25_score
            FROM chunks_trigram
            JOIN chunks c ON c.chunk_id = chunks_trigram.chunk_id
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE chunks_trigram MATCH ?{filter_sql}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params: list[Any] = [trigram_query, *filter_params, limit]

        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("Trigram query failed (%s): %s", trigram_query, exc)
            return []

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json", "[]"))
            item["is_note"] = bool(item.get("is_note", 0))
            results.append(item)
        return results

    def search_vectors(
        self,
        query_vec: list[float],
        model: str,
        topic: str | None = None,
        tag: str | None = None,
        only_notes: bool = False,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        if not query_vec or limit <= 0:
            return []
        q_arr = array.array("f", (float(x) for x in query_vec))
        q_norm = math.sqrt(_dot_product(q_arr, q_arr))
        if q_norm <= 0.0:
            return []

        filter_sql, filter_params = self._build_doc_filters(topic=topic, tag=tag, only_notes=only_notes)
        if filter_sql:
            phase1_sql = f"""
                SELECT v.chunk_id, v.vector_blob
                FROM chunk_vectors v
                JOIN documents d ON d.doc_id = v.doc_id
                WHERE v.model = ? AND v.dim = ?{filter_sql}
            """
        else:
            phase1_sql = """
                SELECT v.chunk_id, v.vector_blob
                FROM chunk_vectors v
                WHERE v.model = ? AND v.dim = ?
            """
        params: list[Any] = [model, len(query_vec), *filter_params]

        with self.connection_scope() as conn:
            rows = conn.execute(phase1_sql, params).fetchall()
            scored_pairs: list[tuple[float, int]] = []
            for row in rows:
                vec = _unpack_vector(bytes(row["vector_blob"]))
                sim = _cosine_similarity(q_arr, q_norm, vec)
                if sim > 0.0:
                    scored_pairs.append((sim, int(row["chunk_id"])))

            if not scored_pairs:
                return []

            top_pairs = heapq.nlargest(limit, scored_pairs, key=lambda pair: (pair[0], -pair[1]))
            top_ids = [cid for _, cid in top_pairs]
            score_by_id = {cid: sim for sim, cid in top_pairs}
            placeholders = ",".join("?" for _ in top_ids)
            detail_rows = conn.execute(
                f"""
                SELECT
                    c.chunk_id,
                    c.doc_id,
                    c.chunk_index,
                    c.section_path,
                    c.page_num,
                    c.content,
                    d.title,
                    d.topic,
                    d.tags_json,
                    d.md_path,
                    d.source_path,
                    d.summary,
                    d.is_note
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                top_ids,
            ).fetchall()

        detail_by_id: dict[int, dict[str, Any]] = {}
        for row in detail_rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json", "[]"))
            item["is_note"] = bool(item.get("is_note", 0))
            cid = int(item["chunk_id"])
            item["cosine_score"] = score_by_id.get(cid, 0.0)
            detail_by_id[cid] = item

        return [detail_by_id[cid] for cid in top_ids if cid in detail_by_id]

    def optimize(self) -> None:
        """Optimize FTS5 indexes and SQLite query planner statistics."""
        with self._connect() as conn:
            conn.execute("INSERT INTO docs_fts(docs_fts) VALUES ('optimize');")
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize');")
            conn.execute("INSERT INTO chunks_trigram(chunks_trigram) VALUES ('optimize');")
            conn.execute("PRAGMA optimize;")

    def check_integrity(self) -> tuple[bool, str]:
        with self._connect() as conn:
            row = conn.execute("PRAGMA integrity_check;").fetchone()
            msg = str(row[0]) if row else "unknown"
            return (msg.lower() == "ok"), msg

    def get_stats(self) -> dict[str, Any]:
        with self.connection_scope() as conn:
            doc_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_entries,
                    SUM(CASE WHEN is_note = 0 THEN 1 ELSE 0 END) AS total_docs,
                    SUM(CASE WHEN is_note = 1 THEN 1 ELSE 0 END) AS total_notes
                FROM documents
                """
            ).fetchone()
            chunk_row = conn.execute("SELECT COUNT(*) AS total_chunks FROM chunks").fetchone()
            vec_row = conn.execute("SELECT COUNT(*) AS total_vectors FROM chunk_vectors").fetchone()
            fail_row = conn.execute("SELECT COUNT(*) AS total_failures FROM ingest_failures").fetchone()
            topics = self._fetch_topics(conn)

        db_size = self.db_path.stat().st_size if self.db_path.is_file() else 0
        return {
            "total_entries": int((doc_row["total_entries"] if doc_row else 0) or 0),
            "total_docs": int((doc_row["total_docs"] if doc_row else 0) or 0),
            "total_notes": int((doc_row["total_notes"] if doc_row else 0) or 0),
            "total_chunks": int((chunk_row["total_chunks"] if chunk_row else 0) or 0),
            "total_vectors": int((vec_row["total_vectors"] if vec_row else 0) or 0),
            "total_failures": int((fail_row["total_failures"] if fail_row else 0) or 0),
            "topics": topics,
            "db_size_bytes": db_size,
        }

    def reset_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM docs_fts")
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks_trigram")
            conn.execute("DELETE FROM chunk_vectors")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM ingest_failures")
