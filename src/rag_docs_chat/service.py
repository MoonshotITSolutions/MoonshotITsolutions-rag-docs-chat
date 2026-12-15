"""The application layer. Everything the CLI and the HTTP API do goes through RagService."""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .chunking import chunk_text
from .config import Settings
from .embeddings import Embedder
from .errors import NotFoundError, PayloadTooLargeError, ValidationError
from .faithfulness import check_answer
from .pii import redact
from .llm import LLM
from .loaders import SUPPORTED, load_bytes, load_path
from .prompts import REFUSAL, SYSTEM_PROMPT, Passage, build_user_prompt
from .retrieval import Mode, retrieve
from .security import injection_reasons
from .store import DocumentRow, Store

COLLECTION = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class IngestResult:
    document_id: str
    collection: str
    title: str
    source: str
    status: str            # created | updated | unchanged
    chunks: int
    flagged_chunks: int
    redactions: dict[str, int] = field(default_factory=dict)


@dataclass
class Citation:
    n: int
    document_id: str
    title: str
    source: str
    heading: str
    chunk_id: int
    snippet: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    refused: bool
    grounded: bool         # the answer cites at least one passage that was really provided
    warnings: list[str] = field(default_factory=list)
    passages_used: int = 0
    faithfulness: float | None = None            # share of answer sentences supported by their cited passage
    unsupported: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def check_collection(name: str) -> str:
    if not COLLECTION.match(name or ""):
        raise ValidationError("collection names use lowercase letters, digits, '-' and '_' (max 63 characters)")
    return name


class RagService:
    def __init__(self, store: Store, embedder: Embedder, llm: LLM, settings: Settings | None = None):
        self.store, self.embedder, self.llm = store, embedder, llm
        self.settings = settings or Settings()

    # ingestion ---------------------------------------------------------------------------------

    def ingest_text(self, collection: str, title: str, text: str, source: str | None = None) -> IngestResult:
        check_collection(collection)
        title = (title or "").strip()
        if not title or len(title) > 200:
            raise ValidationError("title must be 1 to 200 characters")
        if not (text or "").strip():
            raise ValidationError("document text is empty")
        if len(text.encode()) > self.settings.max_doc_bytes:
            raise PayloadTooLargeError(f"document is larger than the {self.settings.max_doc_bytes} byte limit")
        source = (source or title).strip()[:500]
        redactions: dict[str, int] = {}
        if self.settings.pii_mode != "off":
            result = redact(text)
            if result.total and self.settings.pii_mode == "block":
                raise ValidationError("document contains personal data (" + ", ".join(sorted(result.counts)) +
                                      "); remove it or set RAG_PII=mask")
            text, redactions = result.text, result.counts
        sha = hashlib.sha256(text.encode()).hexdigest()

        existing = self.store.find_document(collection, source)
        if existing and existing.sha256 == sha:
            return IngestResult(existing.id, collection, existing.title, source, "unchanged", existing.n_chunks, 0,
                                redactions)

        chunks = chunk_text(text, max_chars=self.settings.chunk_chars)
        if not chunks:
            raise ValidationError("no text could be split into chunks")
        vectors = self.embedder.embed([f"{c.heading}\n{c.text}" if c.heading else c.text for c in chunks])
        rows = [(c.heading, c.text, bool(injection_reasons(f"{c.heading}\n{c.text}"))) for c in chunks]
        doc_id, status = self.store.upsert_document(collection, title, source, sha, rows, vectors,
                                                    redactions=sum(redactions.values()))
        return IngestResult(doc_id, collection, title, source, status, len(rows), sum(1 for r in rows if r[2]),
                            redactions)

    def ingest_bytes(self, collection: str, filename: str, data: bytes) -> IngestResult:
        title, text = load_bytes(filename, data, max_bytes=self.settings.max_doc_bytes)
        return self.ingest_text(collection, title, text, source=Path(filename).name)

    def ingest_path(self, collection: str, path: str | Path) -> IngestResult:
        title, text = load_path(path, max_bytes=self.settings.max_doc_bytes)
        return self.ingest_text(collection, title, text, source=Path(path).name)

    def ingest_dir(self, collection: str, folder: str | Path) -> tuple[list[IngestResult], list[tuple[str, str]]]:
        """Ingest every supported file under a folder. Returns (results, [(file, reason), ...] for failures)."""
        results, failures = [], []
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED:
                try:
                    results.append(self.ingest_path(collection, path))
                except (ValidationError, OSError) as error:
                    failures.append((str(path), str(error)))
        return results, failures

    # management --------------------------------------------------------------------------------

    def list_documents(self, collection: str) -> list[DocumentRow]:
        return self.store.list_documents(check_collection(collection))

    def delete_document(self, collection: str, document_id: str) -> None:
        if not self.store.delete_document(check_collection(collection), document_id):
            raise NotFoundError("no such document in this collection")

    def quarantined(self, collection: str) -> list[dict]:
        """Passages withheld from answers because they look like instructions to the model, with the reasons."""
        return [{"chunk_id": c.id, "document_id": c.doc_id, "title": c.title, "source": c.source, "heading": c.heading,
                 "reasons": injection_reasons(f"{c.heading}\n{c.text}"), "snippet": c.text[:240]}
                for c in self.store.list_flagged(check_collection(collection))]

    def reindex(self, progress=None) -> int:
        """Re-embed every stored chunk with the current embedder (after changing RAG_EMBEDDER or the model)."""
        if not self.embedder.dim:
            self.embedder.embed(["dimension probe"])
        return self.store.reindex(self.embedder.name, self.embedder.dim, self.embedder.embed, progress=progress)

    # question answering ------------------------------------------------------------------------

    def retrieve(self, question: str, collection: str = "default", k: int | None = None, mode: Mode = "hybrid"):
        return retrieve(self.store, self.embedder, question, check_collection(collection),
                        k=self.settings.top_k if k is None else k, mode=mode)

    def ask(self, question: str, collection: str = "default", k: int | None = None) -> Answer:
        question = (question or "").strip()
        if not question or len(question) > 2000:
            raise ValidationError("question must be 1 to 2000 characters")
        k = self.settings.top_k if k is None else k
        if not 1 <= k <= 20:
            raise ValidationError("k must be between 1 and 20")

        s = self.settings
        hits = self.retrieve(question, collection, k)
        relevant = [h for h in hits if h.cosine >= s.min_cosine or h.coverage >= s.min_coverage]
        warnings: list[str] = []
        usable = relevant
        if s.quarantine_suspicious:
            usable = [h for h in relevant if not h.chunk.flagged]
            held_back = len(relevant) - len(usable)
            if held_back:
                warnings.append(f"{held_back} retrieved passage(s) were withheld because they contain text "
                                "that looks like instructions to the model")
        if not usable:
            return Answer(question, REFUSAL, [], refused=True, grounded=False, warnings=warnings)

        passages = [Passage(i, h.chunk.title, h.chunk.heading, h.chunk.text) for i, h in enumerate(usable, 1)]
        raw = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, passages))

        valid = sorted({int(n) for n in _CITATION.findall(raw) if 1 <= int(n) <= len(passages)})
        text = _CITATION.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(passages) else "", raw)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        refused = text.lower().startswith("i don't know") or not text
        if not refused and not valid:
            warnings.append("the model answered without citing any passage, so treat this answer as unverified")
        citations = [
            Citation(n, usable[n - 1].chunk.doc_id, usable[n - 1].chunk.title, usable[n - 1].chunk.source,
                     usable[n - 1].chunk.heading, usable[n - 1].chunk.id,
                     usable[n - 1].chunk.text[:240], round(usable[n - 1].score, 5))
            for n in valid
        ]
        score, unsupported = None, []
        if not refused and s.faithfulness != "off":
            check = check_answer(text, [p.text for p in passages], mode=s.faithfulness, llm=self.llm)
            score = check.score
            unsupported = [{"sentence": c.sentence, "reason": c.reason} for c in check.unsupported]
            if unsupported:
                warnings.append(f"{len(unsupported)} sentence(s) are not supported by the passage they cite; "
                                "treat those parts as unverified")
        return Answer(question, text or REFUSAL, citations, refused=refused,
                      grounded=bool(valid) and not refused, warnings=warnings, passages_used=len(passages),
                      faithfulness=score, unsupported=unsupported)


def build_service(settings: Settings | None = None, *, db_path: str | None = None, adopt: bool = False) -> RagService:
    """Wire up the store, embedder and model from settings."""
    from .embeddings import HashingEmbedder, OpenAIEmbedder
    from .llm import AnthropicLLM, MockLLM, OpenAICompatLLM
    from .resilience import CircuitBreaker, Resilient, ResilientEmbedder, ResilientLLM

    settings = settings or Settings.from_env()
    embedder: Embedder = (OpenAIEmbedder(settings.openai_api_key, settings.embed_model,
                                         (settings.base_url if settings.provider == "openai" else "")
                                         or "https://api.openai.com/v1")
                          if settings.embedder == "openai" else HashingEmbedder())
    def resilient() -> Resilient:  # one breaker per provider, so a failing model does not block embeddings
        return Resilient(settings.llm_retries, breaker=CircuitBreaker(settings.breaker_threshold, settings.breaker_cooldown))

    if settings.embedder == "openai":
        embedder = ResilientEmbedder(embedder, resilient())
        if not embedder.dim:
            embedder.embed(["dimension probe"])
    if settings.provider == "anthropic":
        llm: LLM = AnthropicLLM(settings.anthropic_api_key, settings.model or "claude-sonnet-5-5",
                                settings.base_url or "https://api.anthropic.com", timeout=settings.llm_timeout)
    elif settings.provider == "openai":
        llm = OpenAICompatLLM(settings.openai_api_key, settings.model or "gpt-4o-mini",
                              settings.base_url or "https://api.openai.com/v1", timeout=settings.llm_timeout)
    else:
        llm = MockLLM()
    if settings.provider != "mock":
        llm = ResilientLLM(llm, resilient())
    path = db_path or settings.db_path
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return RagService(Store(path, embedder_name=embedder.name, dim=embedder.dim, adopt=adopt), embedder, llm, settings)
