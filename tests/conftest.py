from pathlib import Path

import pytest

from rag_docs_chat.config import Settings
from rag_docs_chat.embeddings import HashingEmbedder
from rag_docs_chat.llm import MockLLM
from rag_docs_chat.service import RagService
from rag_docs_chat.store import Store

ROOT = Path(__file__).resolve().parent.parent


class ScriptedLLM:
    """Returns canned replies and records the prompts it was given."""

    name = "scripted"

    def __init__(self, *replies: str):
        self.replies, self.calls = list(replies), []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def make_service(llm=None, **settings) -> RagService:
    embedder = HashingEmbedder()
    return RagService(Store(":memory:", embedder_name=embedder.name, dim=embedder.dim), embedder,
                      llm or MockLLM(), Settings(**settings))


@pytest.fixture
def service():
    return make_service()


@pytest.fixture
def loaded(service):
    service.ingest_dir("default", ROOT / "sample_docs")
    return service
