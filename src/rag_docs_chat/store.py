"""SQLite storage: documents, chunks, a full-text index (FTS5) and a vector index in one file."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from dataclasses import dataclass

import numpy as np

from .errors import ConfigError

# Forward-only migrations. The database's PRAGMA user_version says how many have been applied.
# Version 1 is the original layout (databases created before versioning have user_version 0 and are adopted as 1).
_MIGRATIONS: dict[int, str] = {
    1: """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, collection TEXT NOT NULL, title TEXT NOT NULL, source TEXT NOT NULL,
  sha256 TEXT NOT NULL, created_at REAL NOT NULL, n_chunks INTEGER NOT NULL,
  UNIQUE (collection, source));
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  collection TEXT NOT NULL, idx INTEGER NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL,
  vector BLOB NOT NULL, flagged INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS chunks_collection ON chunks (collection);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, tokenize='porter unicode61');
""",
    2: "ALTER TABLE documents ADD COLUMN redactions INTEGER NOT NULL DEFAULT 0;",
}
SCHEMA_VERSION = max(_MIGRATIONS)


@dataclass(frozen=True)
class DocumentRow:
    id: str
    collection: str
    title: str
    source: str
    sha256: str
    created_at: float
    n_chunks: int
    redactions: int = 0


@dataclass(frozen=True)
class ChunkRow:
    id: int
    doc_id: str
    collection: str
    index: int
    heading: str
    text: str
    vector: np.ndarray
    flagged: bool
    title: str
    source: str


def _split(script: str) -> list[str]:
    """Split a migration script into statements. Migrations here contain no semicolons inside strings."""
    return [part.strip() for part in script.split(";") if part.strip()]


def document_id(collection: str, source: str) -> str:
    return hashlib.sha256(f"{collection}\0{source}".encode()).hexdigest()[:16]


class Store:
    def __init__(self, path: str = ":memory:", *, embedder_name: str, dim: int, adopt: bool = False):
        """`adopt=True` skips the embedder check. Only `reindex` uses it, to rebuild vectors with a new embedder."""
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode = WAL")
        self._migrate()
        self._dim = dim
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if not adopt:
            self._check_meta("embedder", embedder_name)
            self._check_meta("dim", str(dim))

    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise ConfigError(f"this database has schema version {version}, newer than this program supports "
                              f"({SCHEMA_VERSION}); upgrade rag-docs-chat")
        for target in range(version + 1, SCHEMA_VERSION + 1):
            with self._lock:
                self._db.execute("BEGIN")
                try:
                    for statement in _split(_MIGRATIONS[target]):
                        self._db.execute(statement)
                    self._db.execute(f"PRAGMA user_version = {target}")
                    self._db.execute("COMMIT")
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise

    @property
    def schema_version(self) -> int:
        return self._db.execute("PRAGMA user_version").fetchone()[0]

    def _check_meta(self, key: str, value: str) -> None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            self._db.execute("INSERT INTO meta VALUES (?, ?)", (key, value))
            self._db.commit()
        elif row["value"] != value:
            raise ConfigError(
                f"this database was built with {key}={row['value']!r} but you are using {value!r}; "
                "use a new database file or re-ingest your documents"
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # writes -----------------------------------------------------------------------------------

    def upsert_document(self, collection: str, title: str, source: str, sha256: str,
                        chunks: list[tuple[str, str, bool]], vectors: np.ndarray,
                        redactions: int = 0) -> tuple[str, str]:
        """Insert or replace a document. Returns (document id, 'created' | 'updated' | 'unchanged')."""
        if vectors.shape != (len(chunks), self._dim):
            raise ValueError("vectors must have shape (n_chunks, dim)")
        doc_id = document_id(collection, source)
        with self._lock, self._db:
            existing = self._db.execute("SELECT sha256 FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if existing and existing["sha256"] == sha256:
                return doc_id, "unchanged"
            if existing:
                self._delete(doc_id)
            self._db.execute(
                "INSERT INTO documents (id, collection, title, source, sha256, created_at, n_chunks, redactions) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (doc_id, collection, title, source, sha256, time.time(), len(chunks), redactions))
            for index, ((heading, text, flagged), vector) in enumerate(zip(chunks, vectors)):
                cursor = self._db.execute(
                    "INSERT INTO chunks (doc_id, collection, idx, heading, text, vector, flagged) VALUES (?,?,?,?,?,?,?)",
                    (doc_id, collection, index, heading, text, vector.astype(np.float32).tobytes(), int(flagged)))
                self._db.execute("INSERT INTO chunks_fts (rowid, text, heading) VALUES (?,?,?)",
                                 (cursor.lastrowid, text, heading))
            self._cache.pop(collection, None)
        return doc_id, "updated" if existing else "created"

    def _delete(self, doc_id: str) -> None:
        self._db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)", (doc_id,))
        self._db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))  # chunks go via ON DELETE CASCADE

    def delete_document(self, collection: str, doc_id: str) -> bool:
        with self._lock, self._db:
            row = self._db.execute("SELECT 1 FROM documents WHERE id = ? AND collection = ?", (doc_id, collection)).fetchone()
            if not row:
                return False
            self._delete(doc_id)
            self._cache.pop(collection, None)
            return True

    # reads ------------------------------------------------------------------------------------

    def find_document(self, collection: str, source: str) -> DocumentRow | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM documents WHERE id = ?", (document_id(collection, source),)).fetchone()
        return DocumentRow(**dict(row)) if row else None

    def list_documents(self, collection: str) -> list[DocumentRow]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM documents WHERE collection = ? ORDER BY title", (collection,)).fetchall()
        return [DocumentRow(**dict(row)) for row in rows]

    def collections(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT collection, COUNT(*) AS n FROM documents GROUP BY collection ORDER BY collection").fetchall()
        return {row["collection"]: row["n"] for row in rows}

    def stats(self) -> dict[str, int]:
        with self._lock:
            docs = self._db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": docs, "chunks": chunks}

    def _matrix(self, collection: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._cache.get(collection)
        if cached is None:
            rows = self._db.execute("SELECT id, vector FROM chunks WHERE collection = ? ORDER BY id", (collection,)).fetchall()
            ids = np.fromiter((row["id"] for row in rows), dtype=np.int64, count=len(rows))
            matrix = (np.vstack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
                      if rows else np.zeros((0, self._dim), dtype=np.float32))
            cached = self._cache[collection] = (ids, matrix)
        return cached

    def search_vectors(self, collection: str, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Exact cosine search (vectors are normalised). Fine up to roughly a few hundred thousand chunks."""
        with self._lock:
            ids, matrix = self._matrix(collection)
        if not len(ids):
            return []
        scores = matrix @ query.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(int(ids[i]), float(scores[i])) for i in top]

    def search_keywords(self, collection: str, words: list[str], k: int) -> list[tuple[int, float]]:
        """BM25 over the full-text index. `words` are plain [a-z0-9] tokens, so quoting them is safe."""
        words = [w for w in words if w.isalnum()]
        if not words:
            return []
        query = " OR ".join(f'"{w}"' for w in words)
        with self._lock:
            rows = self._db.execute(
                "SELECT c.id AS id, bm25(chunks_fts, 1.0, 2.0) AS score FROM chunks_fts "
                "JOIN chunks c ON c.id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? AND c.collection = ? ORDER BY score LIMIT ?",
                (query, collection, k)).fetchall()
        return [(row["id"], -float(row["score"])) for row in rows]  # FTS5 bm25 is lower-is-better

    def list_flagged(self, collection: str) -> list[ChunkRow]:
        """Chunks held back because they look like instructions to the model."""
        with self._lock:
            ids = [r["id"] for r in self._db.execute(
                "SELECT id FROM chunks WHERE collection = ? AND flagged = 1 ORDER BY id", (collection,))]
        found = self.get_chunks(ids)
        return [found[i] for i in ids if i in found]

    def reindex(self, embedder_name: str, dim: int, embed, batch: int = 64, progress=None) -> int:
        """Re-embed every stored chunk with a new embedder. `embed(texts) -> (n, dim) array`. Returns chunk count.

        All new vectors are computed first and written in one transaction, so a failure part-way (for example the
        provider going down) leaves the database exactly as it was.
        """
        with self._lock:
            rows = self._db.execute("SELECT id, heading, text FROM chunks ORDER BY id").fetchall()
        new: list[tuple[bytes, int]] = []
        for start in range(0, len(rows), batch):
            part = rows[start:start + batch]
            vectors = embed([f"{r['heading']}\n{r['text']}" if r["heading"] else r["text"] for r in part])
            if vectors.shape[1] != dim:
                raise ConfigError(f"the embedder returned dimension {vectors.shape[1]}, expected {dim}")
            new.extend((v.astype(np.float32).tobytes(), r["id"]) for v, r in zip(vectors, part))
            if progress:
                progress(min(start + batch, len(rows)), len(rows))
        with self._lock, self._db:
            self._db.executemany("UPDATE chunks SET vector = ? WHERE id = ?", new)
            for key, value in (("embedder", embedder_name), ("dim", str(dim))):
                self._db.execute("INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                                 (key, value))
            self._dim = dim
            self._cache.clear()
        return len(rows)

    def get_chunks(self, ids: list[int]) -> dict[int, ChunkRow]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT c.*, d.title AS title, d.source AS source FROM chunks c "
                f"JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({marks})", ids).fetchall()
        return {
            row["id"]: ChunkRow(row["id"], row["doc_id"], row["collection"], row["idx"], row["heading"], row["text"],
                                np.frombuffer(row["vector"], dtype=np.float32), bool(row["flagged"]),
                                row["title"], row["source"])
            for row in rows
        }
