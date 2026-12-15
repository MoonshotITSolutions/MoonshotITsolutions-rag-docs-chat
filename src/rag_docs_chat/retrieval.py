"""Hybrid retrieval: vector search and keyword search, merged with reciprocal rank fusion."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .embeddings import Embedder
from .store import ChunkRow, Store
from .text import terms

Mode = Literal["hybrid", "vector", "keyword"]


@dataclass(frozen=True)
class Hit:
    chunk: ChunkRow
    score: float          # ranking score (RRF for hybrid, raw otherwise)
    cosine: float         # similarity between the question and this chunk
    coverage: float       # share of the question's meaningful words found in the chunk (0..1)


def retrieve(store: Store, embedder: Embedder, query: str, collection: str, *, k: int = 5,
             mode: Mode = "hybrid", pool: int = 25, rrf_k: int = 60) -> list[Hit]:
    query_terms = terms(query)
    qvec = embedder.embed([query])[0]

    vector_ranked = [i for i, _ in store.search_vectors(collection, qvec, pool)] if mode != "keyword" else []
    keyword_ranked = [i for i, _ in store.search_keywords(collection, sorted(set(query_terms_raw(query))), pool)] \
        if mode != "vector" else []

    fused: dict[int, float] = {}
    for ranked in (vector_ranked, keyword_ranked):
        for rank, chunk_id in enumerate(ranked):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]

    chunks = store.get_chunks(order)
    wanted = set(query_terms)
    hits = []
    for chunk_id in order:
        chunk = chunks.get(chunk_id)
        if chunk is None:
            continue
        found = set(terms(f"{chunk.heading} {chunk.text}"))
        coverage = len(wanted & found) / len(wanted) if wanted else 0.0
        hits.append(Hit(chunk, fused[chunk_id], float(chunk.vector @ qvec), coverage))
    return hits


def query_terms_raw(query: str) -> list[str]:
    """Words for the FTS query. The FTS tokenizer stems them itself, so pass unstemmed words."""
    from .text import STOPWORDS, tokens
    return [w for w in tokens(query) if w not in STOPWORDS]
