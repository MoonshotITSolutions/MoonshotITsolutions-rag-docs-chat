"""Tokenising helpers shared by the embedder, the keyword search and the offline model."""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before but by can could did do does
    for from get had has have how i if in into is it its may me more my no not of on or our should
    so some than that the their them then there these they this to was we were what when where which
    who whom why will with would you your during between much many per each""".split()
)


def stem(word: str) -> str:
    """A deliberately crude suffix stripper so 'days' matches 'day'. Good enough for matching."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def terms(text: str) -> list[str]:
    """Meaningful, stemmed words of a text (stopwords removed, order kept)."""
    return [stem(w) for w in tokens(text) if w not in STOPWORDS]
