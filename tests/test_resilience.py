import pytest

from rag_docs_chat.errors import ConfigError, LLMError
from rag_docs_chat.resilience import CircuitBreaker, Resilient, ResilientLLM


class Flaky:
    name = "flaky"

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def complete(self, system, user):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make(llm, retries=2, threshold=3, cooldown=30.0, clock=None):
    sleeps = []
    clock = clock or (lambda: 0.0)
    resilient = Resilient(retries, backoff=1.0, breaker=CircuitBreaker(threshold, cooldown, clock),
                          sleep=sleeps.append, rng=lambda: 1.0)
    return ResilientLLM(llm, resilient), sleeps


def test_retries_transient_failures_with_exponential_backoff():
    llm = Flaky(LLMError("busy", status=429, retryable=True), LLMError("busy", status=503, retryable=True), "ok")
    wrapped, sleeps = make(llm)
    assert wrapped.complete("s", "u") == "ok"
    assert llm.calls == 3 and sleeps == [1.0, 2.0]


def test_gives_up_after_the_configured_retries():
    llm = Flaky(LLMError("busy", status=503, retryable=True))
    wrapped, _ = make(llm, retries=2, threshold=10)
    with pytest.raises(LLMError):
        wrapped.complete("s", "u")
    assert llm.calls == 3


def test_does_not_retry_permanent_errors():
    llm = Flaky(LLMError("bad key", status=401, retryable=False))
    wrapped, sleeps = make(llm)
    with pytest.raises(LLMError):
        wrapped.complete("s", "u")
    assert llm.calls == 1 and sleeps == []


def test_breaker_opens_then_probes_then_closes():
    now = [0.0]
    llm = Flaky(LLMError("down", status=503, retryable=True))
    wrapped, _ = make(llm, retries=0, threshold=2, cooldown=30.0, clock=lambda: now[0])
    for _ in range(2):
        with pytest.raises(LLMError):
            wrapped.complete("s", "u")
    assert wrapped.resilient.breaker.state == "open"
    calls = llm.calls
    with pytest.raises(LLMError, match="paused"):
        wrapped.complete("s", "u")
    assert llm.calls == calls  # no call was made while open
    now[0] = 31.0
    assert wrapped.resilient.breaker.state == "half-open"
    llm.outcomes = ["back"]
    assert wrapped.complete("s", "u") == "back"
    assert wrapped.resilient.breaker.state == "closed"


def test_failed_probe_reopens_the_breaker():
    now = [0.0]
    llm = Flaky(LLMError("down", status=503, retryable=True))
    wrapped, _ = make(llm, retries=0, threshold=1, cooldown=10.0, clock=lambda: now[0])
    with pytest.raises(LLMError):
        wrapped.complete("s", "u")
    now[0] = 11.0
    with pytest.raises(LLMError, match="down"):
        wrapped.complete("s", "u")  # the probe is let through and fails
    assert wrapped.resilient.breaker.state == "open"


def test_unexpected_exception_does_not_wedge_the_probe_slot():
    now = [0.0]
    llm = Flaky(LLMError("down", status=503, retryable=True))
    wrapped, _ = make(llm, retries=0, threshold=1, cooldown=10.0, clock=lambda: now[0])
    with pytest.raises(LLMError):
        wrapped.complete("s", "u")
    now[0] = 11.0
    llm.outcomes = [ConfigError("boom")]
    with pytest.raises(ConfigError):
        wrapped.complete("s", "u")
    llm.outcomes = ["fine"]
    assert wrapped.complete("s", "u") == "fine"  # a second probe is allowed
