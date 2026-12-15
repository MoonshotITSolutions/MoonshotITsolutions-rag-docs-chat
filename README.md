# MoonshotITsolutions-rag-docs-chat

[![CI](https://github.com/MoonshotITSolutions/MoonshotITsolutions-rag-docs-chat/actions/workflows/ci.yml/badge.svg)](https://github.com/MoonshotITSolutions/MoonshotITsolutions-rag-docs-chat/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-blue)

Ask questions about your own documents and get answers with citations. Grounded document Q&A in Python and FastAPI: hybrid retrieval (vector search plus full-text), an answer step that must cite its sources and refuses when the documents don't say, protection against instructions hidden in documents, and an evaluation harness that fails the build when quality drops.

## Try it in two minutes (no API key)

```bash
pip install -e ".[dev]"
rag-docs ingest sample_docs
rag-docs ask "How many days of annual leave do full-time employees get?"
```

```
Full-time employees receive 24 days of paid annual leave per calendar year. [1]
  [1] Leave Policy > Annual leave  (leave-policy.md)
```

`sample_docs/` holds an invented company handbook. Ask about anything in it, and also ask something it can't answer, such as "What is the capital of Australia?", to see it refuse.

## Use a real model

Copy `.env.example` to `.env` and fill in one provider:

```
RAG_PROVIDER=anthropic          # or openai (any OpenAI-compatible server)
ANTHROPIC_API_KEY=your-key
RAG_EMBEDDER=openai             # optional: real semantic search
OPENAI_API_KEY=your-key
```

## Run the API

```bash
export RAG_KEYS_FILE=data/keys.json
rag-docs keys create analyst --collections hr --actions read      # prints the token once
rag-docs keys create uploader --collections hr --actions read,ingest
rag-docs serve                  # http://127.0.0.1:8000/docs for the interactive API page
export TOKEN=rdc_...           # the token printed above, used by the examples below

curl -X POST localhost:8000/collections/hr/documents/file?filename=handbook.pdf \
     -H "authorization: Bearer $TOKEN" --data-binary @handbook.pdf
curl -X POST localhost:8000/collections/hr/ask -H "authorization: Bearer $TOKEN" \
     -H "content-type: application/json" -d '{"question": "How long is parental leave?"}'
```

| Route | Purpose |
|---|---|
| `POST /collections/{c}/documents` | add text: `{"title", "text", "source"?}` |
| `POST /collections/{c}/documents/file?filename=x.pdf` | add a file as the raw request body (`.txt .md .html .pdf .docx`) |
| `GET /collections/{c}/documents` | list documents |
| `DELETE /collections/{c}/documents/{id}` | remove a document |
| `POST /collections/{c}/ask` | `{"question", "k"?}` returns the answer, citations and warnings |
| `GET /collections/{c}/quarantine` | passages withheld because they look like instructions to the model, with reasons |
| `GET /metrics` | Prometheus-format counters and latencies (needs a key) |
| `GET /healthz` | status and schema version (no token needed) |

Keys are stored as hashes and carry the collections and actions (`read`, `ingest`, `delete`) they may use. A missing or wrong token gets `401`, a key used outside its scope gets `403`, and exceeding `RAG_RATE_PER_MIN` gets `429` with `Retry-After`. `RAG_API_KEY` still works as one all-powerful key for local use. Set `RAG_AUDIT_PATH` for a tamper-evident audit trail of HTTP API actions and check it with `rag-docs audit-verify`. Every response carries an `X-Request-ID`, and logs are JSON lines.

Docker: `docker build -t rag-docs-chat . && docker run -p 8000:8000 -e RAG_KEYS_FILE=/data/keys.json -v rag-data:/data rag-docs-chat`.

## What you get back

```json
{
  "answer": "Full-time employees receive 24 days of paid annual leave per calendar year. [1]",
  "citations": [{"n": 1, "title": "Leave Policy", "source": "leave-policy.md",
                 "heading": "Leave Policy > Annual leave", "snippet": "…", "score": 0.0325}],
  "refused": false, "grounded": true, "warnings": [],
  "faithfulness": 1.0, "unsupported": []
}
```

`grounded` means the answer cites at least one passage that was really provided. Citation numbers the model invents are removed. If nothing relevant is found, the model is not called at all. `faithfulness` is the share of answer sentences that are supported by the passage they cite; unsupported sentences are listed with a reason and produce a warning.

## How it works

1. **Ingest:** files are loaded, split by heading and sentence, embedded, and stored in one SQLite file together with a full-text index.
2. **Retrieve:** the question runs against both the vectors and the full-text index, and the two rankings are merged (reciprocal rank fusion).
3. **Gate:** if no passage looks relevant, the answer is a refusal and no model call is made.
4. **Protect:** passages that look like instructions to the model are flagged on ingestion and withheld by default.
5. **Answer:** the model gets numbered passages and must cite them; citations are verified afterwards.
6. **Check:** each answer sentence is compared with the passage it cites, and unsupported ones are flagged.

Model calls are retried with backoff and guarded by a circuit breaker. Documents can be scanned for personal data on the way in (`RAG_PII=mask` or `block`).

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Retrieval and embeddings

The built-in embedder runs offline and matches shared vocabulary, so tests and the evaluation are deterministic. For semantic matching, switch to a real embedding model (`RAG_EMBEDDER=openai`) or implement the small `Embedder` interface. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for what the offline mode can and cannot do.

## Evaluate quality

```bash
rag-docs eval                  # offline, deterministic, fails if scores drop below eval/baseline.json
rag-docs eval --live           # same questions through your configured real model
rag-docs eval --docs my_docs --golden my_questions.json --update-baseline
```

It reports hit@1, hit@3 and MRR for hybrid, vector-only and keyword-only retrieval, the same again for paraphrased questions (`eval/paraphrase.json`, worded differently from the documents, which is where embeddings matter), how often the answer cites the right document, how often unanswerable questions are refused, how many answer sentences are supported by their citation, and how many prompt-injection attacks in `eval/attacks.json` are detected against how many benign texts are wrongly flagged. The build fails if any gated score drops below `eval/baseline.json`. Add your own documents and questions to `eval/golden.json` (`{"id", "question", "doc": "file.md" | null}`) and the build will protect their quality.

## Operate

```bash
rag-docs reindex               # after changing RAG_EMBEDDER: re-embed everything, all or nothing
rag-docs quarantine -c hr      # passages withheld from answers, with the reasons
rag-docs keys list|revoke ID   # manage API keys
rag-docs audit-verify          # detect edits to the audit log
```

The database upgrades itself between versions (see [CHANGELOG.md](CHANGELOG.md)).

## Develop

```bash
pip install -e ".[dev]"
python -m pytest
python -m rag_docs_chat eval
```

## Documentation

[Architecture and decisions](docs/ARCHITECTURE.md) · [Limitations](docs/LIMITATIONS.md) · [Changelog](CHANGELOG.md) · [Security policy](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## License

MIT, see [LICENSE](LICENSE).
