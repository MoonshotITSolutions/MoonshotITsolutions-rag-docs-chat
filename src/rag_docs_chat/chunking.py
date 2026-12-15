"""Heading-aware chunking: chunks never cross a heading and overlap by whole sentences."""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    index: int
    heading: str
    text: str


def _split_long(sentence: str, max_chars: int) -> list[str]:
    words, parts, current = sentence.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        parts.append(current)
    return parts


def _units(text: str, max_chars: int) -> list[tuple[str, str]]:
    """Return (heading path, sentence) pairs in reading order."""
    units: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    paragraph: list[str] = []

    def path() -> str:
        return " > ".join(title for _, title in stack)

    def add(sentence: str) -> None:
        for piece in _split_long(sentence, max_chars) if len(sentence) > max_chars else [sentence]:
            units.append((path(), piece))

    def flush() -> None:
        if paragraph:
            for sentence in _SENTENCE_END.split(" ".join(paragraph)):
                if sentence.strip():
                    add(sentence.strip())
            paragraph.clear()

    for line in text.split("\n"):
        heading = _HEADING.match(line)
        item = _LIST_ITEM.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2)))
        elif item:
            flush()
            add(item.group(1))
        elif not line.strip():
            flush()
        else:
            paragraph.append(line.strip())
    flush()
    return units


def chunk_text(text: str, max_chars: int = 700, overlap_sentences: int = 1) -> list[Chunk]:
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must not be negative")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    chunks: list[Chunk] = []
    heading = None
    window: list[str] = []
    fresh = 0  # sentences in the window that are not just carried-over overlap

    def emit() -> None:
        nonlocal window, fresh
        if fresh:
            chunks.append(Chunk(len(chunks), heading or "", " ".join(window)))
        keep = window[-overlap_sentences:] if overlap_sentences and fresh > overlap_sentences else []
        window, fresh = list(keep), 0

    for unit_heading, sentence in _units(text, max_chars):
        if heading is not None and unit_heading != heading:
            emit()
            window = []  # no overlap across headings
        heading = unit_heading
        if window and len(" ".join(window)) + 1 + len(sentence) > max_chars:
            emit()
        window.append(sentence)
        fresh += 1
    emit()
    return chunks
