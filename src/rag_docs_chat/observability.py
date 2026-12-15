"""Structured JSON logs and Prometheus-style metrics, with no extra dependencies."""
from __future__ import annotations

import json
import logging
import threading
from collections import defaultdict

LOGGER = logging.getLogger("rag_docs_chat")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"), "level": record.levelname,
                "message": record.getMessage()}
        data.update(getattr(record, "fields", {}))
        return json.dumps(data, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    if LOGGER.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    LOGGER.addHandler(handler)
    LOGGER.setLevel(level.upper())
    LOGGER.propagate = False


def log(message: str, **fields) -> None:
    LOGGER.info(message, extra={"fields": fields})


class Metrics:
    """Counters and a latency summary. Labels must be low-cardinality (route templates, not raw paths)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self._sums: dict[tuple[str, tuple], list[float]] = defaultdict(lambda: [0.0, 0.0])

    def inc(self, name: str, amount: float = 1.0, **labels: str) -> None:
        with self._lock:
            self._counters[(name, tuple(sorted(labels.items())))] += amount

    def observe(self, name: str, value: float, **labels: str) -> None:
        with self._lock:
            entry = self._sums[(name, tuple(sorted(labels.items())))]
            entry[0] += value
            entry[1] += 1

    @staticmethod
    def _labels(labels: tuple) -> str:
        if not labels:
            return ""
        escaped = ",".join('%s="%s"' % (k, str(v).replace("\\", "\\\\").replace('"', '\\"')) for k, v in labels)
        return "{" + escaped + "}"

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()):
                lines.append(f"{name}{self._labels(labels)} {value:g}")
            for (name, labels), (total, count) in sorted(self._sums.items()):
                lines.append(f"{name}_sum{self._labels(labels)} {total:.6f}")
                lines.append(f"{name}_count{self._labels(labels)} {count:g}")
        return "\n".join(lines) + "\n"
