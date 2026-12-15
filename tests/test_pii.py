import pytest

from conftest import make_service
from rag_docs_chat.errors import ValidationError
from rag_docs_chat.pii import luhn_valid, redact, verhoeff_valid

_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def with_verhoeff_digit(eleven: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(eleven)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return eleven + str(_INV[c])


def test_checksums():
    assert luhn_valid("4111111111111111") and not luhn_valid("4111111111111112")
    aadhaar = with_verhoeff_digit("23456789012")
    assert verhoeff_valid(aadhaar) and not verhoeff_valid(aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10))


def test_masks_each_kind_and_counts_them():
    aadhaar = with_verhoeff_digit("23456789012")
    spaced = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"
    text = (f"Mail asha.rao@example.com. PAN ABCDE1234F. Card 4111 1111 1111 1111. Aadhaar {spaced}. "
            "Call +91 98765 43210 or 9876543210.")
    result = redact(text)
    assert result.counts == {"EMAIL": 1, "PAN": 1, "CARD": 1, "AADHAAR": 1, "PHONE": 2}
    for secret in ("asha.rao", "ABCDE1234F", "4111", spaced, "98765"):
        assert secret not in result.text


def test_leaves_ordinary_numbers_alone():
    text = "Claims are paid on the 25th. Hotels are capped at 160 euros. Reference 2024 0101 2345. Code 1234567890123."
    assert redact(text).total == 0


def test_service_masks_before_storing_and_reports_counts():
    service = make_service(pii_mode="mask")
    result = service.ingest_text("c", "Contacts", "# Contacts\n\nEmail the desk at help@example.com for leave questions.")
    assert result.redactions == {"EMAIL": 1}
    stored = service.store.get_chunks([c for c in range(1, 5)])
    assert all("help@example.com" not in chunk.text for chunk in stored.values())
    assert service.list_documents("c")[0].redactions == 1


def test_block_mode_refuses_documents_with_personal_data():
    service = make_service(pii_mode="block")
    with pytest.raises(ValidationError, match="EMAIL"):
        service.ingest_text("c", "Contacts", "Reach me at me@example.com")
    assert service.ingest_text("c", "Clean", "Nothing personal here.").status == "created"


def test_default_leaves_text_untouched():
    service = make_service()
    assert service.ingest_text("c", "Contacts", "Reach me at me@example.com").redactions == {}
