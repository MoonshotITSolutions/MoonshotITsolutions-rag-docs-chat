"""Answer generators: an offline extractive model for demos and tests, plus two HTTP providers."""
from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from typing import Protocol

from .chunking import _SENTENCE_END
from .errors import ConfigError, LLMError
from .prompts import REFUSAL
from .text import terms


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class MockLLM:
    """Extractive and deterministic: quotes the best matching sentences and cites their passages.

    It is NOT a language model. It exists so the whole pipeline runs offline and the evaluation is repeatable.
    """

    name = "mock-extractive"

    _PASSAGE = re.compile(r"^\[(\d+)\] [^\n]*\n(.*?)(?=\n\n\[\d+\] |\n</context>)", re.M | re.S)

    def complete(self, system: str, user: str) -> str:
        question = user.rsplit("\n\nQuestion: ", 1)[-1]
        wanted = set(terms(question))
        if not wanted:
            return REFUSAL
        scored: list[tuple[int, int, int, str]] = []  # (-score, passage order, sentence order, text)
        for order, match in enumerate(self._PASSAGE.finditer(user)):
            number, body = int(match.group(1)), match.group(2)
            for position, sentence in enumerate(_SENTENCE_END.split(body)):
                score = len(wanted & set(terms(sentence)))
                scored.append((-score, order, position, f"{sentence.strip()} [{number}]"))
        scored.sort()
        if not scored:
            return REFUSAL
        best = -scored[0][0]
        if best < min(2, len(wanted)) or best / len(wanted) < 0.34:
            return REFUSAL
        keep = [s for s in scored if -s[0] >= best * 0.75][:2]
        keep.sort(key=lambda s: (s[1], s[2]))
        return " ".join(s[3] for s in keep)


def _post_json(url: str, headers: dict[str, str], body: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # Never include the response body or headers: they can echo request details.
        raise LLMError(f"model provider returned HTTP {error.code}", status=error.code,
                       retryable=error.code in (408, 429, 500, 502, 503, 504)) from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise LLMError(f"model provider call failed: {type(error).__name__}", retryable=True) from None


class AnthropicLLM:
    """Anthropic Messages API. Tested with a fake transport only, not against the live service."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-5-5", base_url: str = "https://api.anthropic.com",
                 max_tokens: int = 1024, timeout: float = 60.0):
        if not api_key:
            raise ConfigError("ANTHROPIC_API_KEY is not set")
        self._key, self._base, self._max, self._timeout = api_key, base_url.rstrip("/"), max_tokens, timeout
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str) -> str:
        data = _post_json(
            f"{self._base}/v1/messages",
            {"x-api-key": self._key, "anthropic-version": "2023-06-01"},
            {"model": self.model, "max_tokens": self._max, "system": system,
             "messages": [{"role": "user", "content": user}]},
            self._timeout)
        try:
            return "".join(block["text"] for block in data["content"] if block.get("type") == "text").strip()
        except (KeyError, TypeError):
            raise LLMError("unexpected response shape from the model provider") from None


class OpenAICompatLLM:
    """Any OpenAI-compatible /chat/completions server. Tested with a fake transport only."""

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1",
                 max_tokens: int = 1024, timeout: float = 60.0):
        if not api_key:
            raise ConfigError("OPENAI_API_KEY is not set")
        self._key, self._base, self._max, self._timeout = api_key, base_url.rstrip("/"), max_tokens, timeout
        self.model = model
        self.name = f"openai:{model}"

    def complete(self, system: str, user: str) -> str:
        data = _post_json(
            f"{self._base}/chat/completions",
            {"authorization": f"Bearer {self._key}"},
            {"model": self.model, "max_tokens": self._max,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            self._timeout)
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError):
            raise LLMError("unexpected response shape from the model provider") from None
