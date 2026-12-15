"""Is each sentence of an answer actually supported by the passage it cites?

Two checks:
- `lexical` (default, offline): the sentence's content words and every number in it must appear in the cited passage.
  It catches invented numbers and statements about things the passage never mentions. It cannot judge meaning, so a
  sentence that reuses the passage's words but reverses its sense (for example "not") can still pass.
- `llm` (optional): asks the configured model to judge each sentence against its passage. Better at meaning, but it
  costs a call per sentence and a model can be wrong too.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import _SENTENCE_END
from .text import terms

_CITATION = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
NEGATIONS = frozenset({"not", "no", "never", "cannot", "without", "n't"})

JUDGE_SYSTEM = ("You check whether a statement is fully supported by a passage. "
                "Reply with exactly one word: SUPPORTED or UNSUPPORTED.")


@dataclass(frozen=True)
class SentenceCheck:
    sentence: str
    cited: tuple[int, ...]
    supported: bool
    reason: str


@dataclass(frozen=True)
class Faithfulness:
    score: float                       # supported sentences / checked sentences (1.0 if none to check)
    unsupported: tuple[SentenceCheck, ...]
    checked: int


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def _negated(text: str) -> bool:
    return bool(set(re.findall(r"[a-z']+", text.lower())) & NEGATIONS)


def lexical_support(sentence: str, passage_texts: list[str], min_coverage: float = 0.7) -> tuple[bool, str]:
    sentence = _CITATION.sub("", sentence)  # the [1] markers are not claims
    wanted = set(terms(sentence))
    if not wanted:
        return True, "nothing to check"
    combined = " ".join(passage_texts)
    have = set(terms(combined))
    missing_numbers = _numbers(sentence) - _numbers(combined)
    if missing_numbers:
        return False, f"number(s) not in the cited passage: {', '.join(sorted(missing_numbers))}"
    coverage = len(wanted & have) / len(wanted)
    if coverage < min_coverage:
        return False, f"only {coverage:.0%} of its content words appear in the cited passage"
    # Compare negation with the passage sentence(s) that best match this claim, not with the whole passage.
    candidates = [(len(wanted & set(terms(s))), s) for s in _SENTENCE_END.split(combined) if s.strip()]
    best = max(score for score, _ in candidates)
    nearest = " ".join(s for score, s in candidates if score == best)
    if _negated(sentence) != _negated(nearest):
        return False, "negation differs from the closest sentence in the cited passage"
    return True, "supported"


def check_answer(answer: str, passages: list[str], *, mode: str = "lexical", llm=None) -> Faithfulness:
    """`passages[i]` is the text of citation [i+1]. Sentences with no citation count as unsupported."""
    # models often write "...year. [1]": move the marker before the full stop so it stays with its sentence
    answer = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", answer)
    sentences = [s.strip() for s in _SENTENCE_END.split(answer) if s.strip()]
    unsupported: list[SentenceCheck] = []
    checked = 0
    for sentence in sentences:
        cited = tuple(sorted({int(n) for n in _CITATION.findall(sentence) if 1 <= int(n) <= len(passages)}))
        if not _CITATION.sub("", sentence).strip():
            continue
        checked += 1
        if not cited:
            unsupported.append(SentenceCheck(sentence, (), False, "makes a claim without citing a passage"))
            continue
        texts = [passages[n - 1] for n in cited]
        if mode == "llm" and llm is not None:
            verdict = llm.complete(JUDGE_SYSTEM, f"Passage:\n{chr(10).join(texts)}\n\nStatement:\n{_CITATION.sub('', sentence).strip()}")
            ok, reason = verdict.strip().upper().startswith("SUPPORTED"), "judged by the model"
        else:
            ok, reason = lexical_support(sentence, texts)
        if not ok:
            unsupported.append(SentenceCheck(sentence, cited, False, reason))
    score = 1.0 if not checked else (checked - len(unsupported)) / checked
    return Faithfulness(round(score, 4), tuple(unsupported), checked)
