"""Measure retrieval and answer quality against a golden question set."""
from __future__ import annotations

import json
from pathlib import Path

from .service import RagService

MODES = ("hybrid", "vector", "keyword")


def _doc_ranks(service: RagService, question: str, mode: str, depth: int = 10) -> list[str]:
    ordered: list[str] = []
    for hit in service.retrieve(question, k=depth, mode=mode):  # type: ignore[arg-type]
        if hit.chunk.source not in ordered:
            ordered.append(hit.chunk.source)
    return ordered


def _retrieval_scores(service: RagService, questions: list[dict], prefix: str) -> dict:
    out: dict = {}
    for mode in MODES:
        ranks = []
        for q in questions:
            docs = _doc_ranks(service, q["question"], mode)
            ranks.append(docs.index(q["doc"]) + 1 if q["doc"] in docs else None)
        out[f"{prefix}{mode}_hit_at_1"] = sum(1 for r in ranks if r == 1) / len(ranks)
        out[f"{prefix}{mode}_hit_at_3"] = sum(1 for r in ranks if r is not None and r <= 3) / len(ranks)
        out[f"{prefix}{mode}_mrr"] = sum(1 / r for r in ranks if r) / len(ranks)
    return out


def evaluate_security(corpus: dict) -> dict:
    """Detection rate on attack texts, false-positive rate on benign texts, and which attacks were missed."""
    from .security import looks_like_injection

    attacks, benign = corpus["attacks"], corpus["benign"]
    missed = [a for a in attacks if not looks_like_injection(a["text"])]
    false_hits = [b for b in benign if looks_like_injection(b["text"])]
    return {
        "injection_detection_rate": round(1 - len(missed) / len(attacks), 4),
        "injection_false_positive_rate": round(len(false_hits) / len(benign), 4),
        "injection_missed": [f"{a['id']} ({a['category']})" for a in missed],
        "injection_false_positives": [b["id"] for b in false_hits],
    }


def evaluate(service: RagService, golden: list[dict], paraphrase: list[dict] | None = None,
             security: dict | None = None) -> dict:
    answerable = [q for q in golden if q["doc"]]
    unanswerable = [q for q in golden if not q["doc"]]
    if not answerable or not unanswerable:
        raise ValueError("the golden set needs both answerable and unanswerable questions")

    report: dict = {"questions": len(golden), "answerable": len(answerable), "unanswerable": len(unanswerable)}
    failures: list[dict] = []

    report.update(_retrieval_scores(service, answerable, ""))
    if paraphrase:  # questions worded with different vocabulary from the documents: this is where embeddings matter
        report["paraphrase_questions"] = len(paraphrase)
        report.update(_retrieval_scores(service, paraphrase, "paraphrase_"))

    cited_right = answered = 0
    faithful: list[float] = []
    for q in answerable:
        answer = service.ask(q["question"])
        if not answer.refused:
            answered += 1
            if answer.faithfulness is not None:
                faithful.append(answer.faithfulness)
        if any(c.source == q["doc"] for c in answer.citations):
            cited_right += 1
        else:
            failures.append({"id": q["id"], "problem": "expected source not cited" if not answer.refused else "wrongly refused"})
    refused_right = 0
    for q in unanswerable:
        answer = service.ask(q["question"])
        if answer.refused:
            refused_right += 1
        else:
            failures.append({"id": q["id"], "problem": "answered a question the documents cannot answer",
                             "answer": answer.answer[:120]})
    report["answer_rate"] = answered / len(answerable)
    report["citation_hit_rate"] = cited_right / len(answerable)
    report["refusal_rate"] = refused_right / len(unanswerable)
    if faithful:
        report["faithfulness"] = sum(faithful) / len(faithful)
    if security:
        report.update(evaluate_security(security))
    report = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in report.items()}
    report["failures"] = failures
    return report


GATED = ("hybrid_hit_at_3", "hybrid_mrr", "citation_hit_rate", "refusal_rate", "faithfulness",
         "paraphrase_hybrid_hit_at_3", "paraphrase_hybrid_mrr", "injection_detection_rate", "injection_false_positive_rate")
LOWER_IS_BETTER = ("injection_false_positive_rate",)


def compare(report: dict, baseline: dict) -> list[str]:
    """Return a list of regressions (empty means the report is at least as good as the baseline)."""
    problems = []
    for key in GATED:
        if key not in baseline or key not in report:
            continue
        worse = report[key] > baseline[key] + 1e-9 if key in LOWER_IS_BETTER else report[key] < baseline[key] - 1e-9
        if worse:
            problems.append(f"{key} went from {baseline[key]} to {report[key]}")
    return problems


def load_golden(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
