# Changelog

## 0.2.0

### Reliability
- Retries with jittered backoff, request timeouts and a circuit breaker for model and embedding calls.
- Forward-only database migrations (`PRAGMA user_version`); `rag-docs reindex` to switch embedders safely.

### Security
- Several API keys, stored hashed, with per-collection and per-action permissions; revoke without restart.
- Per-key rate limiting (`429` with `Retry-After`; an ingest costs five requests).
- Hash-chained audit log and `rag-docs audit-verify`.
- Stronger injection detection (Unicode normalisation, base64 and rot13 decoding, hidden HTML comments, several languages) and an attack corpus with detection and false-positive rates in the eval.
- `rag-docs quarantine` and `GET /collections/{c}/quarantine` list withheld passages with the reasons.
- Optional PII masking or blocking at ingestion (`RAG_PII`).

### Quality
- Faithfulness check on every answer (lexical by default, optional LLM judge), reported in answers and gated in the eval.
- Paraphrased question set in the eval, reported separately and gated on non-regression.
- The FastAPI tests can no longer be skipped in CI.

### Operations
- JSON request logs with request ids, and a `/metrics` endpoint (Prometheus text format).

## 0.1.0
- Initial release.
