from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError


def load_dotenv(path: str = ".env", environ: dict[str, str] | None = None) -> None:
    """Read KEY=VALUE lines from a .env file. Real environment variables always win."""
    environ = os.environ if environ is None else environ
    file = Path(path)
    if not file.is_file():
        return
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        environ.setdefault(key.strip(), value)


@dataclass(frozen=True)
class Settings:
    db_path: str = "data/rag.db"
    provider: str = "mock"            # mock | anthropic | openai
    model: str = ""
    base_url: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    embedder: str = "hashing"         # hashing | openai
    embed_model: str = "text-embedding-3-small"
    api_key: str = ""                 # protects this service's own HTTP API (empty = open, for local use only)
    max_doc_bytes: int = 2_000_000
    top_k: int = 5
    chunk_chars: int = 700
    min_cosine: float = 0.25
    min_coverage: float = 0.5
    quarantine_suspicious: bool = True
    keys_file: str = ""               # JSON file of hashed API keys with per-collection permissions
    rate_per_minute: int = 0          # 0 = no rate limit
    audit_path: str = ""              # empty = no audit log
    pii_mode: str = "off"             # off | mask | block
    faithfulness: str = "lexical"     # off | lexical | llm
    llm_timeout: float = 60.0
    llm_retries: int = 2
    breaker_threshold: int = 5
    breaker_cooldown: float = 30.0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)
        problems: list[str] = []

        def number(name: str, default, kind, low, high):
            raw = env.get(name)
            if raw in (None, ""):
                return default
            try:
                value = kind(raw)
            except ValueError:
                problems.append(f"{name} must be a number, got {raw!r}")
                return default
            if not low <= value <= high:
                problems.append(f"{name} must be between {low} and {high}")
                return default
            return value

        def choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
            value = env.get(name, default) or default
            if value not in allowed:
                problems.append(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
                return default
            return value

        settings = cls(
            db_path=env.get("RAG_DB_PATH", cls.db_path),
            provider=choice("RAG_PROVIDER", "mock", ("mock", "anthropic", "openai")),
            model=env.get("RAG_MODEL", ""),
            base_url=env.get("RAG_BASE_URL", ""),
            anthropic_api_key=env.get("ANTHROPIC_API_KEY", ""),
            openai_api_key=env.get("OPENAI_API_KEY", ""),
            embedder=choice("RAG_EMBEDDER", "hashing", ("hashing", "openai")),
            embed_model=env.get("RAG_EMBED_MODEL", cls.embed_model),
            api_key=env.get("RAG_API_KEY", ""),
            max_doc_bytes=number("RAG_MAX_DOC_BYTES", cls.max_doc_bytes, int, 1_000, 200_000_000),
            top_k=number("RAG_TOP_K", cls.top_k, int, 1, 20),
            chunk_chars=number("RAG_CHUNK_CHARS", cls.chunk_chars, int, 100, 5000),
            min_cosine=number("RAG_MIN_COSINE", cls.min_cosine, float, 0.0, 1.0),
            min_coverage=number("RAG_MIN_COVERAGE", cls.min_coverage, float, 0.0, 1.0),
            quarantine_suspicious=env.get("RAG_QUARANTINE_SUSPICIOUS", "true").lower() != "false",
            keys_file=env.get("RAG_KEYS_FILE", ""),
            rate_per_minute=number("RAG_RATE_PER_MIN", cls.rate_per_minute, int, 0, 1_000_000),
            audit_path=env.get("RAG_AUDIT_PATH", ""),
            pii_mode=choice("RAG_PII", "off", ("off", "mask", "block")),
            faithfulness=choice("RAG_FAITHFULNESS", "lexical", ("off", "lexical", "llm")),
            llm_timeout=number("RAG_LLM_TIMEOUT", cls.llm_timeout, float, 1.0, 600.0),
            llm_retries=number("RAG_LLM_RETRIES", cls.llm_retries, int, 0, 10),
            breaker_threshold=number("RAG_BREAKER_THRESHOLD", cls.breaker_threshold, int, 1, 100),
            breaker_cooldown=number("RAG_BREAKER_COOLDOWN", cls.breaker_cooldown, float, 0.0, 3600.0),
            log_level=choice("RAG_LOG_LEVEL", "INFO", ("DEBUG", "INFO", "WARNING", "ERROR")),
        )
        if settings.provider == "anthropic" and not settings.anthropic_api_key:
            problems.append("RAG_PROVIDER=anthropic needs ANTHROPIC_API_KEY")
        if (settings.provider == "openai" or settings.embedder == "openai") and not settings.openai_api_key:
            problems.append("the openai provider or embedder needs OPENAI_API_KEY")
        if problems:
            raise ConfigError("invalid configuration: " + "; ".join(problems))
        return settings
