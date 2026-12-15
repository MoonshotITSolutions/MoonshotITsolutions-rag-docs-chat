"""Embedders. The default needs no model and no network; swap in a real model for semantic search."""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
import zlib
from collections import Counter
from typing import Protocol

import numpy as np

from .errors import ConfigError, LLMError
from .text import terms


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised rows."""


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Feature-hashed bag of words and word pairs.

    Deterministic, offline and fast. It captures shared vocabulary, NOT meaning: "car" and
    "automobile" look unrelated to it. Use OpenAIEmbedder (or your own) for real semantic search.
    """

    def __init__(self, dim: int = 1024):
        if dim < 64:
            raise ValueError("dim must be at least 64")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = terms(text)
            features: Counter[str] = Counter(words)
            for a, b in zip(words, words[1:]):
                features[f"{a}_{b}"] += 0.7  # pairs count a little less than single words
            for feature, count in features.items():
                if count <= 0:
                    continue
                h = zlib.crc32(feature.encode())
                sign = 1.0 if (h >> 31) & 1 else -1.0
                out[row, h % self.dim] += sign * (1.0 + math.log(count))
        return _normalise(out)


class OpenAIEmbedder:
    """Any OpenAI-compatible /embeddings endpoint. Not exercised against a live API in this repo's tests."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small",
                 base_url: str = "https://api.openai.com/v1", timeout: float = 30.0, dim: int | None = None):
        if not api_key:
            raise ConfigError("an API key is required for the OpenAI embedder")
        self._key, self._model, self._base, self._timeout = api_key, model, base_url.rstrip("/"), timeout
        self.name = f"openai-{model}"
        self.dim = dim or 0

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            request = urllib.request.Request(
                f"{self._base}/embeddings",
                data=json.dumps({"model": self._model, "input": batch}).encode(),
                headers={"content-type": "application/json", "authorization": f"Bearer {self._key}"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    payload = json.load(response)
            except urllib.error.HTTPError as error:
                raise LLMError(f"embedding request failed with HTTP {error.code}", status=error.code,
                               retryable=error.code in (429, 500, 502, 503, 504)) from None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                raise LLMError(f"embedding request failed: {type(error).__name__}", retryable=True) from None
            rows.extend(item["embedding"] for item in sorted(payload["data"], key=lambda item: item["index"]))
        matrix = np.asarray(rows, dtype=np.float32).reshape(len(texts), -1)
        self.dim = matrix.shape[1] if len(texts) else self.dim
        return _normalise(matrix)
