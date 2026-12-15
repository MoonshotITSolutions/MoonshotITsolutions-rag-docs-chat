from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings, load_dotenv
from .errors import RagError
from .prompts import label
from .service import build_service

DEFAULT_GOLDEN = "eval/golden.json"
DEFAULT_BASELINE = "eval/baseline.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-docs", description="Ask questions about your documents, with citations.")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="add a file or a folder of documents")
    ingest.add_argument("path")
    ingest.add_argument("-c", "--collection", default="default")

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("-c", "--collection", default="default")
    ask.add_argument("-k", type=int, default=None, help="passages to retrieve (1-20)")
    ask.add_argument("--json", action="store_true", help="print the full answer as JSON")

    docs = sub.add_parser("docs", help="list documents")
    docs.add_argument("-c", "--collection", default="default")

    delete = sub.add_parser("delete", help="remove a document by id")
    delete.add_argument("document_id")
    delete.add_argument("-c", "--collection", default="default")

    quarantine = sub.add_parser("quarantine", help="list passages held back because they look like instructions to the model")
    quarantine.add_argument("-c", "--collection", default="default")

    sub.add_parser("reindex", help="re-embed every stored chunk with the configured embedder (after switching embedder)")

    keys = sub.add_parser("keys", help="manage API keys (stored hashed in RAG_KEYS_FILE)")
    keys_sub = keys.add_subparsers(dest="keys_command", required=True)
    create = keys_sub.add_parser("create", help="create a key; the token is shown once")
    create.add_argument("key_id")
    create.add_argument("--collections", default="*", help="comma-separated collection names, or * for all")
    create.add_argument("--actions", default="read,ingest,delete", help="comma-separated: read, ingest, delete")
    create.add_argument("--expires-days", type=float, default=None)
    keys_sub.add_parser("list", help="list keys (never shows tokens)")
    revoke = keys_sub.add_parser("revoke", help="revoke a key; takes effect without restarting the server")
    revoke.add_argument("key_id")

    sub.add_parser("audit-verify", help="check the audit log's hash chain for tampering")

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    evaluate = sub.add_parser("eval", help="score retrieval and answers on the golden questions")
    evaluate.add_argument("--docs", default="sample_docs")
    evaluate.add_argument("--golden", default=DEFAULT_GOLDEN)
    evaluate.add_argument("--paraphrase", default="eval/paraphrase.json")
    evaluate.add_argument("--attacks", default="eval/attacks.json")
    evaluate.add_argument("--baseline", default=DEFAULT_BASELINE)
    evaluate.add_argument("--update-baseline", action="store_true")
    evaluate.add_argument("--live", action="store_true", help="use the configured model instead of the offline mock")
    return parser


def _run_eval(args, settings: Settings) -> int:
    from .evaluation import GATED, compare, evaluate, load_golden

    if not args.live:
        settings = Settings(provider="mock", embedder="hashing", chunk_chars=settings.chunk_chars,
                            min_cosine=settings.min_cosine, min_coverage=settings.min_coverage)
    service = build_service(settings, db_path=":memory:")
    _, failures = service.ingest_dir("default", args.docs)
    if failures:
        print("could not ingest:", failures, file=sys.stderr)
        return 2
    paraphrase = load_golden(args.paraphrase) if Path(args.paraphrase).is_file() else None
    attacks = json.loads(Path(args.attacks).read_text(encoding="utf-8")) if Path(args.attacks).is_file() else None
    report = evaluate(service, load_golden(args.golden), paraphrase, attacks)
    mode = "live model" if args.live else "offline mock model"
    print(f"Evaluation ({mode}): {report['answerable']} answerable and {report['unanswerable']} unanswerable questions\n")
    print(f"{'retrieval':<10}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}")
    for m in ("hybrid", "vector", "keyword"):
        print(f"{m:<10}{report[m + '_hit_at_1']:>8.2f}{report[m + '_hit_at_3']:>8.2f}{report[m + '_mrr']:>8.2f}")
    if "paraphrase_questions" in report:
        print(f"\nParaphrased questions ({report['paraphrase_questions']}, little shared vocabulary with the documents):")
        print(f"{'retrieval':<10}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}")
        for m in ("hybrid", "vector", "keyword"):
            print(f"{m:<10}{report['paraphrase_' + m + '_hit_at_1']:>8.2f}{report['paraphrase_' + m + '_hit_at_3']:>8.2f}"
                  f"{report['paraphrase_' + m + '_mrr']:>8.2f}")
    print(f"\nanswered (answerable):      {report['answer_rate']:.2f}")
    print(f"cited the right document:   {report['citation_hit_rate']:.2f}")
    print(f"refused (unanswerable):     {report['refusal_rate']:.2f}")
    if "faithfulness" in report:
        print(f"answer sentences supported: {report['faithfulness']:.2f}")
    if "injection_detection_rate" in report:
        print(f"\ninjection attacks detected: {report['injection_detection_rate']:.2f}   "
              f"benign text wrongly flagged: {report['injection_false_positive_rate']:.2f}")
        if report["injection_missed"]:
            print("  known misses: " + ", ".join(report["injection_missed"]))
    for failure in report["failures"]:
        print(f"  - {failure['id']}: {failure['problem']}" + (f" -> {failure['answer']!r}" if "answer" in failure else ""))
    baseline_path = Path(args.baseline)
    if args.update_baseline:
        baseline_path.write_text(json.dumps({k: report[k] for k in GATED if k in report}, indent=2) + "\n")
        print(f"\nBaseline written to {baseline_path}")
        return 0
    if not args.live and baseline_path.is_file():
        regressions = compare(report, json.loads(baseline_path.read_text()))
        if regressions:
            print("\nREGRESSION: " + "; ".join(regressions), file=sys.stderr)
            return 1
        print("\nNo regression against the baseline.")
    return 0


def _keys(args, settings: Settings) -> int:
    from .auth import create_key, list_keys, revoke_key
    from .errors import ConfigError

    if not settings.keys_file:
        raise ConfigError("set RAG_KEYS_FILE to the path where keys should be stored (for example data/keys.json)")
    if args.keys_command == "create":
        token = create_key(settings.keys_file, args.key_id, [c.strip() for c in args.collections.split(",") if c.strip()],
                           [a.strip() for a in args.actions.split(",") if a.strip()], args.expires_days)
        print(f"created key {args.key_id!r}. Copy the token now, it cannot be shown again:\n\n  {token}\n")
    elif args.keys_command == "list":
        for key in list_keys(settings.keys_file):
            state = "revoked" if key["revoked"] else "active"
            print(f"{key['id']:<20} {state:<8} collections={','.join(key['collections'])} actions={','.join(key['actions'])}")
    else:
        revoke_key(settings.keys_file, args.key_id)
        print(f"revoked {args.key_id!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.command == "eval":
            return _run_eval(args, settings)
        if args.command == "keys":
            return _keys(args, settings)
        if args.command == "audit-verify":
            from .audit import verify
            from .errors import ConfigError

            if not settings.audit_path:
                raise ConfigError("set RAG_AUDIT_PATH to the audit log to verify")
            ok, count, message = verify(settings.audit_path)
            print(("OK: " if ok else "TAMPERED: ") + message)
            return 0 if ok else 1
        if args.command == "reindex":
            service = build_service(settings, adopt=True)
            total = service.reindex(progress=lambda done, n: print(f"\rre-embedded {done}/{n}", end="", file=sys.stderr))
            print(f"\nre-embedded {total} chunks with {service.embedder.name}")
            return 0
        if args.command == "serve":
            import uvicorn

            from .api import create_app
            uvicorn.run(create_app(settings=settings), host=args.host, port=args.port)
            return 0
        service = build_service(settings)
        if args.command == "ingest":
            target = Path(args.path)
            if target.is_dir():
                results, failures = service.ingest_dir(args.collection, target)
                for r in results:
                    print(f"{r.status:<9} {r.source}  ({r.chunks} chunks{', ' + str(r.flagged_chunks) + ' flagged' if r.flagged_chunks else ''})")
                for name, reason in failures:
                    print(f"skipped   {name}: {reason}", file=sys.stderr)
                return 1 if failures and not results else 0
            r = service.ingest_path(args.collection, target)
            print(f"{r.status} {r.source} ({r.chunks} chunks, id {r.document_id})")
        elif args.command == "ask":
            answer = service.ask(args.question, args.collection, args.k)
            if args.json:
                print(json.dumps(answer.to_dict(), indent=2))
            else:
                print(answer.answer)
                for c in answer.citations:
                    print(f"  [{c.n}] {label(c.title, c.heading)}  ({c.source})")
                if answer.faithfulness is not None and answer.unsupported:
                    print(f"  faithfulness: {answer.faithfulness:.2f}", file=sys.stderr)
                for w in answer.warnings:
                    print(f"  warning: {w}", file=sys.stderr)
        elif args.command == "quarantine":
            held = service.quarantined(args.collection)
            for item in held:
                print(f"chunk {item['chunk_id']}  {item['source']}  [{', '.join(item['reasons'])}]\n    {item['snippet'][:120]!r}")
            print(f"{len(held)} passage(s) quarantined")
        elif args.command == "docs":
            for d in service.list_documents(args.collection):
                print(f"{d.id}  {d.n_chunks:>3} chunks  {d.title}  ({d.source})")
        elif args.command == "delete":
            service.delete_document(args.collection, args.document_id)
            print("deleted")
        return 0
    except RagError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
