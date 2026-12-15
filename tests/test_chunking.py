import pytest

from rag_docs_chat.chunking import chunk_text

DOC = """# Policy

## Leave

Employees get 24 days. Carry over is capped at 5 days. Days expire in March.

## Sick

Ten sick days per year. A certificate is needed after 3 days.
"""


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == [] and chunk_text("   \n\n ") == []


def test_chunks_follow_headings_and_never_cross_them():
    chunks = chunk_text(DOC)
    assert [c.heading for c in chunks] == ["Policy > Leave", "Policy > Sick"]
    assert "Sick" not in chunks[0].text and "24 days" not in chunks[1].text


def test_size_limit_is_respected_and_text_is_not_lost():
    sentences = [f"Sentence number {i} is here." for i in range(60)]
    chunks = chunk_text(" ".join(sentences), max_chars=200, overlap_sentences=0)
    assert len(chunks) > 3 and all(len(c.text) <= 200 for c in chunks)
    assert " ".join(c.text for c in chunks) == " ".join(sentences)


def test_overlap_repeats_the_last_sentence_of_the_previous_chunk():
    text = " ".join(f"Sentence number {i} is here." for i in range(30))
    first, second = chunk_text(text, max_chars=200, overlap_sentences=1)[:2]
    assert first.text.split(". ")[-1].rstrip(".") in second.text


def test_single_huge_sentence_is_split_by_words():
    chunks = chunk_text("word " * 1000, max_chars=300)
    assert len(chunks) > 5 and all(len(c.text) <= 300 for c in chunks)


def test_list_items_become_their_own_sentences():
    chunks = chunk_text("# Rules\n\n- Wear a badge\n- Lock your screen\n- Report incidents\n", max_chars=100)
    assert "Wear a badge" in chunks[0].text and "Report incidents" in " ".join(c.text for c in chunks)


def test_indexes_are_sequential_and_windows_always_make_progress():
    chunks = chunk_text("A. " * 500, max_chars=100, overlap_sentences=3)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_bad_arguments():
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=10)
    with pytest.raises(ValueError):
        chunk_text("x", overlap_sentences=-1)
