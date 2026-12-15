import numpy as np
import pytest

from rag_docs_chat.embeddings import HashingEmbedder
from rag_docs_chat.errors import ConfigError
from rag_docs_chat.store import Store

E = HashingEmbedder()


def vec(*texts):
    return E.embed(list(texts))


def make_store():
    return Store(":memory:", embedder_name=E.name, dim=E.dim)


def test_embeddings_are_deterministic_unit_length_and_empty_safe():
    a, b = vec("annual leave days"), vec("annual leave days")
    assert np.array_equal(a, b) and abs(np.linalg.norm(a[0]) - 1) < 1e-5
    assert np.linalg.norm(vec("")[0]) == 0  # nothing to hash, no NaNs
    assert not np.isnan(vec("the of and")).any()


def test_related_text_scores_higher_than_unrelated():
    q, related, unrelated = vec("how many leave days", "annual leave days per year", "server cluster autoscaler")
    assert q @ related > q @ unrelated + 0.2


def test_embedder_rejects_tiny_dimensions():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=8)


def put(store, collection="c", source="a.md", text="Leave is 24 days.", sha="1", chunks=None):
    chunks = chunks or [("H", text, False)]
    return store.upsert_document(collection, "Doc", source, sha, chunks, E.embed([c[1] for c in chunks]))


def test_upsert_is_idempotent_and_replaces_changed_documents():
    store = make_store()
    doc_id, status = put(store)
    assert status == "created" and store.stats() == {"documents": 1, "chunks": 1}
    assert put(store) == (doc_id, "unchanged")
    assert put(store, text="Leave is 30 days.", sha="2") == (doc_id, "updated")
    assert store.stats() == {"documents": 1, "chunks": 1}
    assert store.search_keywords("c", ["30"], 5) and not store.search_keywords("c", ["24"], 5)


def test_delete_removes_chunks_and_search_entries():
    store = make_store()
    doc_id, _ = put(store)
    assert store.delete_document("c", doc_id) and not store.delete_document("c", doc_id)
    assert store.stats() == {"documents": 0, "chunks": 0}
    assert store.search_keywords("c", ["leave"], 5) == [] and store.search_vectors("c", vec("leave")[0], 5) == []


def test_collections_are_isolated_and_delete_is_scoped():
    store = make_store()
    id_a, _ = put(store, collection="a")
    put(store, collection="b")
    assert [i for i, _ in store.search_keywords("b", ["leave"], 5)] != [i for i, _ in store.search_keywords("a", ["leave"], 5)]
    assert not store.delete_document("b", id_a)        # a document id from another collection does nothing
    assert store.collections() == {"a": 1, "b": 1}


def test_vector_search_orders_by_similarity_and_cache_follows_writes():
    store = make_store()
    put(store, source="1", sha="1", text="annual leave is 24 days", chunks=[("", "annual leave is 24 days", False)])
    put(store, source="2", sha="2", text="expense limit 500 euros", chunks=[("", "expense limit 500 euros", False)])
    first = store.search_vectors("c", vec("how many days of leave")[0], 2)
    chunks = store.get_chunks([i for i, _ in first])
    assert "leave" in chunks[first[0][0]].text and first[0][1] > first[1][1]
    put(store, source="3", sha="3", text="leave leave leave days", chunks=[("", "leave leave leave days", False)])
    assert len(store.search_vectors("c", vec("leave")[0], 10)) == 3


def test_keyword_search_is_safe_against_fts_syntax():
    store = make_store()
    put(store)
    for nasty in (['"'], ["leave", "AND", "OR"], ["a*"], ["x)", "(y"], ["NEAR(leave"], []):
        store.search_keywords("c", nasty, 5)  # must not raise
    assert store.search_keywords("c", ["days"], 5)


def test_stemming_in_keyword_search():
    store = make_store()
    put(store, text="Employees receive paid vacations.")
    assert store.search_keywords("c", ["vacation"], 5)


def test_mismatched_embedder_is_refused(tmp_path):
    path = str(tmp_path / "x.db")
    Store(path, embedder_name="hashing-1024", dim=1024).close()
    with pytest.raises(ConfigError):
        Store(path, embedder_name="openai-small", dim=1536)
    Store(path, embedder_name="hashing-1024", dim=1024).close()  # same settings reopen fine


def test_wrong_vector_shape_is_rejected():
    with pytest.raises(ValueError):
        make_store().upsert_document("c", "t", "s", "x", [("", "text", False)], np.zeros((2, E.dim), dtype=np.float32))
