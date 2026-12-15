import sqlite3

import numpy as np
import pytest

from conftest import ROOT, make_service
from rag_docs_chat.embeddings import HashingEmbedder
from rag_docs_chat.errors import ConfigError
from rag_docs_chat.service import build_service
from rag_docs_chat.config import Settings
from rag_docs_chat.store import SCHEMA_VERSION, Store

V1 = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents (id TEXT PRIMARY KEY, collection TEXT NOT NULL, title TEXT NOT NULL, source TEXT NOT NULL,
  sha256 TEXT NOT NULL, created_at REAL NOT NULL, n_chunks INTEGER NOT NULL, UNIQUE (collection, source));
CREATE TABLE chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  collection TEXT NOT NULL, idx INTEGER NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,
  flagged INTEGER NOT NULL DEFAULT 0);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, heading, tokenize='porter unicode61');
INSERT INTO meta VALUES ('embedder', 'hashing-1024'), ('dim', '1024');
INSERT INTO documents VALUES ('d1', 'c', 'Old', 'old.md', 'abc', 1.0, 1);
"""


def test_database_from_before_versioning_is_upgraded_in_place(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript(V1)
    db.commit()
    db.close()
    store = Store(path, embedder_name="hashing-1024", dim=1024)
    assert store.schema_version == SCHEMA_VERSION
    doc = store.list_documents("c")[0]
    assert doc.title == "Old" and doc.redactions == 0
    store.close()
    Store(path, embedder_name="hashing-1024", dim=1024).close()  # opening again is a no-op


def test_database_from_a_newer_version_is_refused(tmp_path):
    path = str(tmp_path / "new.db")
    Store(path, embedder_name="x", dim=64).close()
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    db.commit()
    db.close()
    with pytest.raises(ConfigError, match="newer"):
        Store(path, embedder_name="x", dim=64)


def test_reindex_switches_embedder_and_keeps_search_working(tmp_path):
    path = str(tmp_path / "rag.db")
    first = build_service(Settings(db_path=path))
    first.ingest_dir("default", ROOT / "sample_docs")
    first.store.close()

    with pytest.raises(ConfigError):  # the safety check still applies to normal opens
        Store(path, embedder_name="hashing-256", dim=256)

    new = HashingEmbedder(dim=256)
    store = Store(path, embedder_name=new.name, dim=new.dim, adopt=True)
    seen = []
    count = store.reindex(new.name, new.dim, new.embed, batch=16, progress=lambda done, total: seen.append((done, total)))
    store.close()
    assert count > 0 and seen[-1] == (count, count)

    from rag_docs_chat.llm import MockLLM
    from rag_docs_chat.service import RagService
    reopened = RagService(Store(path, embedder_name=new.name, dim=new.dim), new, MockLLM(), Settings())
    assert "24 days" in reopened.ask("How many days of annual leave do full-time employees get?").answer


def test_failed_reindex_changes_nothing(tmp_path):
    service = make_service()
    service.ingest_text("c", "Doc", "# Doc\n\nSome text about leave.")
    before = service.store.get_chunks([1])[1].vector.copy()

    def boom(texts):
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        service.store.reindex("other", 128, boom)
    assert np.array_equal(service.store.get_chunks([1])[1].vector, before)
    assert service.store.stats()["chunks"] == 1


def test_reindex_rejects_wrong_dimension():
    service = make_service()
    service.ingest_text("c", "Doc", "# Doc\n\nSome text about leave.")
    with pytest.raises(ConfigError, match="dimension"):
        service.store.reindex("other", 128, HashingEmbedder(dim=64).embed)
