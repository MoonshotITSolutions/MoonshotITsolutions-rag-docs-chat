# Architecture

```
file / text ──▶ loaders ──▶ chunking ──▶ embedder ──▶ SQLite (documents, chunks, FTS5 index, vectors)

question ──▶ hybrid retrieval ──▶ relevance gate ──▶ quarantine ──▶ prompt ──▶ model ──▶ citation check ──▶ answer
              vectors + BM25         cosine or word     flagged       numbered     any        invalid [n]
              fused by RRF           coverage           passages      passages     provider   stripped
                                                        withheld
```

| Module | Job |
|---|---|
| `chunking.py` | Splits text by heading and sentence; chunks never cross a heading and overlap by one sentence. |
| `embeddings.py` | `HashingEmbedder` (offline, lexical) and `OpenAIEmbedder` (any OpenAI-compatible endpoint). |
| `store.py` | One SQLite file: documents, chunks, an FTS5 full-text index and float32 vectors searched by exact cosine. Refuses a database built with a different embedder. |
| `retrieval.py` | Vector and keyword searches fused with reciprocal rank fusion. |
| `service.py` | Ingestion, the relevance gate, quarantine, prompt building, citation validation. |
| `llm.py` | Offline extractive model, Anthropic Messages API, OpenAI-compatible chat. |
| `evaluation.py` | Hit@k, MRR, citation accuracy and refusal accuracy on a golden set, with a regression gate. |
| `api.py` | FastAPI routes. Thin: each calls `RagService`. Adds key checks, rate limits, audit, request ids and metrics. |
| `auth.py` | Hashed API keys with per-collection, per-action permissions; token-bucket rate limiter. |
| `audit.py` | Hash-chained audit log and its verifier. |
| `security.py` | Injection detection (normalisation, decoding layers, multilingual patterns) and context-tag neutralising. |
| `faithfulness.py` | Checks each answer sentence against the passage it cites (lexical, or LLM judge). |
| `pii.py` | Masks or blocks emails, phones, PAN, Aadhaar and card numbers before storage. |
| `resilience.py` | Retries with backoff and a circuit breaker around model and embedding calls. |
| `observability.py` | JSON logs and Prometheus-style metrics. |

## Decisions

1. **SQLite for everything.** One file, no server, transactional deletes, built-in full-text search. The vector index is exact search over a NumPy matrix, which is fine for tens of thousands of chunks. Beyond that, implement the same four `Store` methods on a vector database such as pgvector or Qdrant.
2. **Answer only with citations, and check them.** The model must cite passage numbers. Numbers that do not exist are removed, and an answer with no valid citation is marked `grounded: false` with a warning.
3. **Refuse before spending money.** If no retrieved passage passes the relevance gate, the model is not called.
4. **Retrieved text is untrusted.** Passages that look like instructions are flagged at ingestion and withheld from the prompt by default; the prompt tells the model to treat passages as data; passages cannot close the `<context>` block. This reduces risk and does not remove it.
5. **Offline first.** The default embedder and model need no network, so tests and the evaluation are deterministic.
6. **Schema versions and safe re-embedding.** The database carries a schema version and upgrades itself with forward-only migrations; a database from a newer release is refused. `rag-docs reindex` re-embeds every chunk when you change embedder; vectors are computed first and written in one transaction, so a provider failure leaves the data untouched.
7. **Fail fast on a failing provider.** Transient errors are retried with jittered exponential backoff. After repeated failures a circuit breaker pauses calls for a cooldown, then lets one probe through. Permanent errors (such as a bad key) are never retried.
8. **Keys are hashed, scoped and revocable.** A key file holds hashes only. Each key lists the collections and actions (`read`, `ingest`, `delete`) it may use, and changes to the file take effect without a restart.
9. **Checks on answers, not only on inputs.** After the model replies, citations are validated and each sentence is compared with the passage it cites. Unsupported sentences raise a warning and lower the `faithfulness` score; the eval gates on it.
