# Contributing

1. `pip install -e ".[dev]"`
2. `python -m pytest` and `python -m rag_docs_chat eval` must pass.
3. Add a test for any behaviour you change. Add a golden question to `eval/golden.json` when you change retrieval or answering, and update the baseline only with a reason in the pull request.
4. Never commit keys, `.env` files or real documents.
