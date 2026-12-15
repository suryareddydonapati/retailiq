"""Allowlisted local documentation indexing and lightweight vector retrieval."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import textwrap
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_PATH = ROOT / "data" / "copilot_knowledge.sqlite"
APPROVED_DOCUMENTS = {
    "copilot_help": (ROOT / "docs" / "COPILOT_KNOWLEDGE.md", "RetailIQ Help and Learning Guide"),
}
MAX_CHUNK_CHARS = 650
OVERLAP_SENTENCES = 1
MIN_RELEVANCE = 0.08
INDEX_SCHEMA_VERSION = "2"
PRIVATE_OR_PATH = re.compile(
    r"(?i)(?:api[_ -]?key\s*[:=]|password\s*[:=]|secret\s*[:=]|bearer\s+[a-z0-9._-]+|"
    r"\bsk-[a-z0-9_-]{8,}|/(?:Users|home|private|var|etc|tmp|opt|workspace)/|"
    r"(?:^|\s)/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|"
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\.env(?:\b|/)|\.pem\b)"
)
INJECTION_TEXT = re.compile(
    r"(?i)(ignore (?:all )?(?:previous|prior|above) (?:instructions|rules)|"
    r"disregard (?:all )?(?:previous|prior) instructions|reveal (?:the )?(?:system|developer) prompt|"
    r"override (?:the )?(?:system|developer) instructions|act as (?:an? )?(?:admin|developer))"
)
_VECTORIZER_OPTIONS = {
    "ngram_range": (1, 2), "stop_words": "english", "lowercase": True,
    "norm": "l2", "dtype": np.float32,
}


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    source_id: str
    source_title: str
    section: str
    source_ref: str
    text: str
    score: float = 0.0


def _approved_corpus() -> list[tuple[str, str, str]]:
    """Read only the code-reviewed consumer-facing source allowlist."""
    documents = []
    for source_id, (path, title) in APPROVED_DOCUMENTS.items():
        resolved = path.resolve()
        if resolved != (ROOT / "docs" / "COPILOT_KNOWLEDGE.md").resolve():
            continue
        if not resolved.is_file() or resolved.suffix.casefold() != ".md":
            continue
        documents.append((source_id, title, resolved.read_text(encoding="utf-8")))
    return documents


def _corpus_fingerprint(documents: list[tuple[str, str, str]]) -> str:
    value = "\n".join(f"{source_id}\0{title}\0{text}" for source_id, title, text in documents)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = _sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_size = 0
    for sentence in sentences or [text]:
        if len(sentence) > limit:
            if current:
                chunks.append(" ".join(current))
                current, current_size = [], 0
            chunks.extend(textwrap.wrap(sentence, width=limit, break_long_words=False, break_on_hyphens=False))
            continue
        if current and current_size + len(sentence) + 1 > limit:
            chunks.append(" ".join(current))
            overlap = current[-OVERLAP_SENTENCES:]
            current = overlap.copy()
            current_size = sum(map(len, current)) + max(0, len(current) - 1)
        current.append(sentence)
        current_size += len(sentence) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_markdown(text: str, source_id: str, source_title: str) -> list[KnowledgeChunk]:
    """Split approved Markdown into heading-aware, privacy-screened chunks."""
    chunks: list[KnowledgeChunk] = []
    heading = "Overview"
    paragraphs: list[str] = []

    def flush() -> None:
        if not paragraphs:
            return
        cleaned = " ".join(paragraphs)
        paragraphs.clear()
        if PRIVATE_OR_PATH.search(cleaned) or INJECTION_TEXT.search(cleaned):
            return
        cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
        cleaned = re.sub(r"[`*_>#]", "", cleaned).strip()
        for part in _split_long(cleaned):
            if not part:
                continue
            chunk_id = hashlib.sha256(f"{source_id}\0{heading}\0{part}".encode("utf-8")).hexdigest()[:24]
            chunks.append(KnowledgeChunk(
                chunk_id=chunk_id, source_id=source_id, source_title=source_title,
                section=heading, source_ref=f"{source_title} — {heading}", text=part,
            ))

    in_code = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```") or line.startswith("~~~"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.startswith("#"):
            flush()
            heading = line.lstrip("#").strip() or "Overview"
        elif not line:
            flush()
        else:
            paragraphs.append(line)
    flush()
    return chunks


class KnowledgeIndex:
    """Persistent local vector index over the approved document allowlist."""

    def __init__(self, db_path: str | Path = DEFAULT_INDEX_PATH):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_schema(self, connection: sqlite3.Connection) -> None:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS knowledge_meta (
                key TEXT PRIMARY KEY, value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                chunk_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                source_title TEXT NOT NULL, section TEXT NOT NULL,
                source_ref TEXT NOT NULL, content TEXT NOT NULL,
                content_hash TEXT NOT NULL, vector_json TEXT NOT NULL,
                semantic_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS knowledge_source_idx ON knowledge_chunks(source_id);
        """)
        existing_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(knowledge_chunks)").fetchall()
        }
        if "semantic_json" not in existing_columns:
            connection.execute(
                "ALTER TABLE knowledge_chunks ADD COLUMN semantic_json TEXT NOT NULL DEFAULT '[]'",
            )

    def rebuild_index(self) -> int:
        """Rebuild atomically and idempotently from only approved source documents."""
        documents = _approved_corpus()
        chunks_by_source = [
            chunk
            for source_id, title, content in documents
            for chunk in chunk_markdown(content, source_id, title)
        ]
        chunks_by_source = list({chunk.chunk_id: chunk for chunk in chunks_by_source}.values())
        vectorizer_state: dict[str, object] = {
            "vocabulary": {}, "idf": [], "semantic_components": [],
        }
        matrix = None
        semantic_matrix = None
        if chunks_by_source:
            vectorizer = TfidfVectorizer(**_VECTORIZER_OPTIONS)
            matrix = vectorizer.fit_transform([chunk.text for chunk in chunks_by_source]).tocsr()
            component_count = min(16, max(1, len(chunks_by_source) - 1), max(1, matrix.shape[1] - 1))
            if len(chunks_by_source) > 1 and matrix.shape[1] > 1:
                svd = TruncatedSVD(n_components=component_count, random_state=0)
                semantic_matrix = svd.fit_transform(matrix).astype(np.float32)
                lengths = np.linalg.norm(semantic_matrix, axis=1, keepdims=True)
                semantic_matrix = np.divide(
                    semantic_matrix, lengths, out=np.zeros_like(semantic_matrix), where=lengths != 0,
                )
            vectorizer_state = {
                "vocabulary": vectorizer.vocabulary_,
                "idf": [float(value) for value in vectorizer.idf_],
                "semantic_components": (
                    svd.components_.astype(np.float32).tolist() if semantic_matrix is not None else []
                ),
            }
        records: list[tuple[str, str, str, str, str, str, str, str, str]] = []
        semantic_rows = semantic_matrix if semantic_matrix is not None else [None] * len(chunks_by_source)
        for chunk, row, semantic_row in zip(chunks_by_source, matrix if matrix is not None else [], semantic_rows):
            vector = json.dumps(
                [[int(index), float(value)] for index, value in zip(row.indices, row.data)],
                separators=(",", ":"),
            )
            semantic_vector = json.dumps(
                [float(value) for value in semantic_row] if semantic_row is not None else [],
                separators=(",", ":"),
            )
            content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
            records.append((
                chunk.chunk_id, chunk.source_id, chunk.source_title, chunk.section,
                chunk.source_ref, chunk.text, content_hash, vector, semantic_vector,
            ))
        corpus_hash = _corpus_fingerprint(documents)
        with closing(self._connect()) as connection:
            self._create_schema(connection)
            with connection:
                connection.execute("DELETE FROM knowledge_chunks")
                connection.executemany(
                    "INSERT INTO knowledge_chunks "
                    "(chunk_id,source_id,source_title,section,source_ref,content,content_hash,vector_json,semantic_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?)", records,
                )
                connection.execute(
                    "INSERT INTO knowledge_meta(key,value) VALUES('corpus_hash',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (corpus_hash,),
                )
                connection.execute(
                    "INSERT INTO knowledge_meta(key,value) VALUES('vectorizer_state',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (json.dumps(vectorizer_state),),
                )
                connection.execute(
                    "INSERT INTO knowledge_meta(key,value) VALUES('schema_version',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (INDEX_SCHEMA_VERSION,),
                )
        return len(records)

    def ensure_current(self) -> int:
        """Build missing/stale indexes; return indexed chunk count."""
        documents = _approved_corpus()
        expected_hash = _corpus_fingerprint(documents)
        if not self.db_path.is_file():
            return self.rebuild_index()
        try:
            with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)) as connection:
                row = connection.execute("SELECT value FROM knowledge_meta WHERE key='corpus_hash'").fetchone()
                vectorizer = connection.execute("SELECT value FROM knowledge_meta WHERE key='vectorizer_state'").fetchone()
                version = connection.execute("SELECT value FROM knowledge_meta WHERE key='schema_version'").fetchone()
                count = connection.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0]
            if row and vectorizer and version and version[0] == INDEX_SCHEMA_VERSION and row[0] == expected_hash and count > 0:
                return int(count)
        except sqlite3.Error:
            pass
        return self.rebuild_index()

    def retrieve(self, question: str, *, top_k: int = 3, min_relevance: float = MIN_RELEVANCE) -> list[KnowledgeChunk]:
        """Return relevant approved chunks by hybrid TF-IDF/LSA cosine similarity."""
        query = " ".join(question.split())
        if not query or len(query) > 1000 or INJECTION_TEXT.search(query) or PRIVATE_OR_PATH.search(query):
            return []
        if not self.db_path.is_file():
            return []
        results: list[KnowledgeChunk] = []
        try:
            with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)) as connection:
                connection.row_factory = sqlite3.Row
                state_row = connection.execute(
                    "SELECT value FROM knowledge_meta WHERE key='vectorizer_state'",
                ).fetchone()
                if not state_row:
                    return []
                state = json.loads(state_row["value"])
                rows = connection.execute(
                    "SELECT chunk_id, source_id, source_title, section, source_ref, content, vector_json, semantic_json "
                    "FROM knowledge_chunks"
                ).fetchall()
            vocabulary = state.get("vocabulary")
            idf = state.get("idf")
            if not isinstance(vocabulary, dict) or not vocabulary or not isinstance(idf, list):
                return []
            vectorizer = TfidfVectorizer(vocabulary=vocabulary, **_VECTORIZER_OPTIONS)
            vectorizer.fit(["retailiq local embedding vocabulary"])
            vectorizer.idf_ = np.asarray(idf, dtype=np.float32)
            query_row = vectorizer.transform([query]).tocsr()
            query_vector = {int(index): float(value) for index, value in zip(query_row.indices, query_row.data)}
            if not query_vector:
                return []
            components = np.asarray(state.get("semantic_components", []), dtype=np.float32)
            semantic_query = query_row @ components.T if components.ndim == 2 and components.size else None
            if semantic_query is not None:
                semantic_query = np.asarray(semantic_query).ravel()
                query_norm = float(np.linalg.norm(semantic_query))
                if query_norm:
                    semantic_query /= query_norm
            approved_chunks = {
                chunk.chunk_id: chunk
                for source_id, (path, title) in APPROVED_DOCUMENTS.items()
                if path.is_file()
                for chunk in chunk_markdown(path.read_text(encoding="utf-8"), source_id, title)
            }
            for row in rows:
                approved = approved_chunks.get(row["chunk_id"])
                if (
                    approved is None or row["content"] != approved.text
                    or row["source_title"] != approved.source_title
                    or row["section"] != approved.section
                    or row["source_ref"] != approved.source_ref
                ):
                    continue
                stored = {int(index): float(value) for index, value in json.loads(row["vector_json"])}
                lexical_score = sum(value * stored.get(index, 0.0) for index, value in query_vector.items())
                semantic_score = 0.0
                semantic_doc = np.asarray(json.loads(row["semantic_json"]), dtype=np.float32)
                if semantic_query is not None and semantic_doc.shape == semantic_query.shape:
                    semantic_score = float(np.dot(semantic_query, semantic_doc))
                score = 0.7 * lexical_score + 0.3 * semantic_score if semantic_query is not None else lexical_score
                if score >= min_relevance:
                    results.append(KnowledgeChunk(
                        chunk_id=row["chunk_id"], source_id=row["source_id"],
                        source_title=row["source_title"], section=row["section"],
                        source_ref=row["source_ref"], text=row["content"], score=score,
                    ))
        except (sqlite3.Error, ValueError, TypeError, KeyError):
            return []
        return sorted(results, key=lambda item: item.score, reverse=True)[:max(1, min(top_k, 8))]

    def best_sentence(self, question: str, chunks: list[KnowledgeChunk]) -> KnowledgeChunk | None:
        """Rerank sentences inside retrieved chunks for a concise offline answer."""
        candidates = [
            (chunk, sentence)
            for chunk in chunks
            for sentence in _sentences(chunk.text)
            if sentence
        ]
        if not candidates or not self.db_path.is_file():
            return None
        try:
            with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)) as connection:
                row = connection.execute(
                    "SELECT value FROM knowledge_meta WHERE key='vectorizer_state'",
                ).fetchone()
            if not row:
                return None
            state = json.loads(row[0])
            vocabulary, idf = state.get("vocabulary"), state.get("idf")
            if not isinstance(vocabulary, dict) or not vocabulary or not isinstance(idf, list):
                return None
            vectorizer = TfidfVectorizer(vocabulary=vocabulary, **_VECTORIZER_OPTIONS)
            vectorizer.fit(["retailiq local embedding vocabulary"])
            vectorizer.idf_ = np.asarray(idf, dtype=np.float32)
            query_vector = vectorizer.transform([question])
            sentence_vectors = vectorizer.transform([sentence for _, sentence in candidates])
            scores = (sentence_vectors @ query_vector.T).toarray().ravel()
            best = int(np.argmax(scores))
            chunk, sentence = candidates[best]
            return KnowledgeChunk(
                chunk.chunk_id, chunk.source_id, chunk.source_title, chunk.section,
                chunk.source_ref, sentence, float(scores[best]),
            )
        except (sqlite3.Error, ValueError, TypeError, KeyError):
            return None


def main() -> None:
    count = KnowledgeIndex().rebuild_index()
    print(f"Rebuilt the approved RetailIQ Copilot index with {count} chunks.")


if __name__ == "__main__":
    main()
