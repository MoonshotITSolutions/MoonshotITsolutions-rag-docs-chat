# Security policy

Report vulnerabilities privately with GitHub's "Report a vulnerability" button on the Security tab. Please do not open a public issue.

## Before exposing the API to anyone else

1. Create keys instead of running open: `rag-docs keys create analyst --collections hr --actions read` (set `RAG_KEYS_FILE` first). Tokens are shown once and stored only as SHA-256 hashes. Give each client its own key; revoke one with `rag-docs keys revoke`, no restart needed.
2. Set `RAG_RATE_PER_MIN` and `RAG_AUDIT_PATH` (the audit log covers HTTP API actions, not CLI use); check the audit chain with `rag-docs audit-verify`.
3. Run behind TLS.
4. Decide on `RAG_PII` (`mask` or `block`) if documents may contain personal data.
5. Read the notes on prompt injection in `docs/ARCHITECTURE.md` and the limits in `docs/LIMITATIONS.md`.

`RAG_API_KEY` still works as a single all-powerful key for local use. With neither it nor `RAG_KEYS_FILE` set, the API is open, which is only appropriate on your own machine.

Logs and the audit trail never contain tokens, document text or question text (questions are recorded as a short hash).
