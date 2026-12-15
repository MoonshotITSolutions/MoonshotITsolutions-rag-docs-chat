"""Retries with backoff and a circuit breaker for calls to model and embedding providers."""
from __future__ import annotations

import random
import threading
import time
from typing import Callable

import numpy as np

from .errors import LLMError


class CircuitBreaker:
    """Stops calling a failing provider for a while instead of piling up slow failures.

    closed -> (threshold consecutive failures) -> open -> (cooldown passes) -> half-open:
    one trial call is let through; success closes the breaker, failure reopens it.
    """

    def __init__(self, threshold: int = 5, cooldown: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.threshold, self.cooldown, self._clock = threshold, cooldown, clock
        self._failures, self._opened_at, self._trial = 0, None, False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            return "half-open" if self._clock() - self._opened_at >= self.cooldown else "open"

    def before_call(self) -> None:
        with self._lock:
            if self._opened_at is None:
                return
            if self._clock() - self._opened_at < self.cooldown:
                raise LLMError("the model provider is failing repeatedly; calls are paused for a short while",
                               status=503, retryable=False)
            if self._trial:
                raise LLMError("the model provider is being probed after repeated failures; try again shortly",
                               status=503, retryable=False)
            self._trial = True  # exactly one probe call is allowed through

    def success(self) -> None:
        with self._lock:
            self._failures, self._opened_at, self._trial = 0, None, False

    def release(self) -> None:
        """A call ended in a way that says nothing about provider health (for example a 401)."""
        with self._lock:
            self._trial = False

    def failure(self) -> None:
        with self._lock:
            self._trial = False
            self._failures += 1
            if self._failures >= self.threshold or self._opened_at is not None:
                self._opened_at = self._clock()


class Resilient:
    """Retry policy plus circuit breaker shared by the wrappers below."""

    def __init__(self, retries: int = 2, backoff: float = 0.5, max_backoff: float = 8.0,
                 breaker: CircuitBreaker | None = None,
                 sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random):
        self.retries, self.backoff, self.max_backoff = retries, backoff, max_backoff
        self.breaker = breaker or CircuitBreaker()
        self._sleep, self._rng = sleep, rng

    def call(self, fn: Callable[[], object]):
        attempt = 0
        while True:
            self.breaker.before_call()
            try:
                result = fn()
            except LLMError as error:
                # Only transient failures (timeouts, 429, 5xx) count against the provider.
                if not error.retryable:
                    self.breaker.release()
                    raise
                self.breaker.failure()
                if attempt >= self.retries:
                    raise
                delay = min(self.max_backoff, self.backoff * (2 ** attempt))
                self._sleep(delay * (0.5 + self._rng() / 2))  # jitter: 50% to 100% of the delay
                attempt += 1
            except Exception:
                self.breaker.release()
                raise
            else:
                self.breaker.success()
                return result


class ResilientLLM:
    def __init__(self, inner, resilient: Resilient | None = None):
        self.inner, self.resilient = inner, resilient or Resilient()
        self.name = inner.name

    def complete(self, system: str, user: str) -> str:
        return self.resilient.call(lambda: self.inner.complete(system, user))


class ResilientEmbedder:
    def __init__(self, inner, resilient: Resilient | None = None):
        self.inner, self.resilient = inner, resilient or Resilient()
        self.name = inner.name

    @property
    def dim(self) -> int:
        return self.inner.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.resilient.call(lambda: self.inner.embed(texts))
