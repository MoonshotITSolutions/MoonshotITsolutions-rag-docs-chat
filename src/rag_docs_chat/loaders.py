"""Turn files into (title, text). PDF and DOCX support need the optional extras."""
from __future__ import annotations

import io
import re
from pathlib import Path

from .errors import PayloadTooLargeError, ValidationError

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".log"}
SUPPORTED = TEXT_SUFFIXES | {".html", ".htm", ".pdf", ".docx"}


def _title_from(text: str, filename: str) -> str:
    for line in text.splitlines():
        match = re.match(r"^#\s+(.*\S)", line)
        if match:
            return match.group(1)[:200]
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip()[:200] or filename


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    for level in range(1, 7):
        raw = re.sub(rf"(?is)<h{level}[^>]*>(.*?)</h{level}>", lambda m, n=level: f"\n\n{'#' * n} {m.group(1)}\n\n", raw)
    raw = re.sub(r"(?i)<(br|/p|/div|/li|/tr)[^>]*>", "\n\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = (raw.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
           .replace("&#39;", "'").replace("&nbsp;", " "))
    return re.sub(r"[ \t]+", " ", raw)


def _pdf_to_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValidationError("PDF support needs the 'pdf' extra: pip install 'rag-docs-chat[pdf]'") from None
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValidationError("encrypted PDFs are not supported")
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except ValidationError:
        raise
    except Exception:
        raise ValidationError("could not read this PDF") from None


def _docx_to_text(data: bytes) -> str:
    try:
        import docx
    except ImportError:
        raise ValidationError("DOCX support needs the 'docx' extra: pip install 'rag-docs-chat[docx]'") from None
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception:
        raise ValidationError("could not read this DOCX file") from None
    lines: list[str] = []
    for paragraph in document.paragraphs:
        style = (paragraph.style.name or "") if paragraph.style is not None else ""
        match = re.match(r"Heading (\d)", style)
        text = paragraph.text.strip()
        if text:
            lines.append(f"{'#' * int(match.group(1))} {text}" if match else text)
            lines.append("")
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        lines.append("")
    return "\n".join(lines)


def load_bytes(filename: str, data: bytes, *, max_bytes: int) -> tuple[str, str]:
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"file is larger than the {max_bytes} byte limit")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValidationError(f"unsupported file type {suffix or '(none)'}; supported: {', '.join(sorted(SUPPORTED))}")
    if suffix == ".pdf":
        text = _pdf_to_text(data)
    elif suffix == ".docx":
        text = _docx_to_text(data)
    else:
        text = data.decode("utf-8-sig", errors="replace")
        if suffix in (".html", ".htm"):
            text = _html_to_text(text)
    if "\x00" in text:
        raise ValidationError("file looks binary")
    if not text.strip():
        raise ValidationError("no text could be extracted from this file")
    return _title_from(text, filename), text


def load_path(path: str | Path, *, max_bytes: int) -> tuple[str, str]:
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"not a file: {path}")
    if path.stat().st_size > max_bytes:
        raise PayloadTooLargeError(f"{path.name} is larger than the {max_bytes} byte limit")
    return load_bytes(path.name, path.read_bytes(), max_bytes=max_bytes)
