# Limitations

What this project does not do, so you can decide whether it fits.

## Retrieval and answers

- **The built-in embedder is lexical.** It matches shared words, not meaning ("car" will not match "automobile"). The paraphrase section of `rag-docs eval` shows the gap: hybrid hit@3 drops from 1.00 to about 0.83 when questions avoid the documents' wording. For semantic search set `RAG_EMBEDDER=openai` or implement the `Embedder` protocol, then run `rag-docs reindex`.
- **The offline model is extractive, not a language model.** It quotes the best matching sentence. It misses synonyms and can answer from a loosely related sentence (the sample eval keeps one such failure, u02, on purpose). Judge answer quality with `rag-docs eval --live` and a real model.
- **The sample evaluation is small.** Eight short documents, 33 questions plus 18 paraphrased ones. Replace the corpus and golden set with your own.
- **The relevance gate is heuristic.** Two thresholds (`RAG_MIN_COSINE`, `RAG_MIN_COVERAGE`) decide whether to answer at all. Tune them on your own questions.
- **The faithfulness check is approximate.** The default `lexical` check catches invented numbers, claims about things the passage never mentions, and flipped negation. It cannot judge meaning, so a sentence that reuses the passage's words with a different sense can pass, and a faithful paraphrase can be flagged. `RAG_FAITHFULNESS=llm` asks the model to judge each sentence, which is better at meaning but costs a call per sentence and a model can be wrong too. Flagged sentences produce a warning; they do not block the answer.
- **Exact vector search.** Memory and latency grow with the number of chunks in a collection. There is no approximate index and no Postgres backend yet.

## Security

- **Injection detection is pattern based.** It normalises Unicode, decodes base64 and rot13, and covers several languages, but it misses attacks that are reworded or only make sense semantically. The shipped corpus (`eval/attacks.json`) records the known misses: about 89% of the attacks in it are detected, and none of the benign texts is flagged. Treat it as one layer. Keep the model's permissions minimal; this service gives it no tools.
- **PII masking is pattern based.** It finds emails, phone numbers, PAN, Aadhaar (checksum verified) and card numbers (Luhn verified). It does not find names, addresses or free-text details.
- **The audit log detects tampering, it does not prevent it.** Someone with write access to the file can delete all of it. Ship it to storage they cannot modify if that matters.
- **Rate limits and the circuit breaker are per process.** Running several replicas multiplies the limit and each replica trips its own breaker.
- **Access control is by key and collection.** There are no user accounts, no row-level permissions inside a collection and no encryption at rest for the database file; use disk encryption.

## Operations

- **Provider adapters are tested against fake HTTP only**, not the live Anthropic or OpenAI services.
- **No streaming**, no web UI, no background ingestion queue.
