"""A tamper-evident audit trail: one JSON line per event, each line hashing the one before it.

It records who did what and to which object, never document text or question text (questions are stored as a short
hash so repeats can be spotted). Editing or deleting a line breaks the chain, and `verify` finds the first bad line.
This detects tampering; it does not prevent someone with write access from deleting the whole file.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

GENESIS = "0" * 64


def _digest(previous: str, body: dict) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256((previous + canonical).encode()).hexdigest()


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class AuditLog:
    def __init__(self, path: str, clock=time.time):
        self.path, self._clock, self._lock = Path(path), clock, threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last, self._seq = self._tail()

    def _tail(self) -> tuple[str, int]:
        last, seq = GENESIS, 0
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    last, seq = entry["hash"], entry["seq"]
        return last, seq

    def record(self, actor: str, action: str, collection: str = "", target: str = "", **detail) -> dict:
        with self._lock:
            body = {"seq": self._seq + 1, "ts": round(self._clock(), 3), "actor": actor, "action": action,
                    "collection": collection, "target": target, "detail": detail}
            entry = {**body, "prev": self._last, "hash": _digest(self._last, body)}
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._last, self._seq = entry["hash"], entry["seq"]
            return entry


def verify(path: str) -> tuple[bool, int, str]:
    """Return (ok, number of entries checked, message)."""
    file = Path(path)
    if not file.is_file():
        return True, 0, "no audit log yet"
    previous, count = GENESIS, 0
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            body = {k: v for k, v in entry.items() if k not in ("prev", "hash")}
        except (ValueError, AttributeError):
            return False, count, f"line {number} is not valid JSON"
        if entry.get("prev") != previous or entry.get("hash") != _digest(previous, body) or entry.get("seq") != count + 1:
            return False, count, f"line {number} does not match the chain: the log was edited, reordered or truncated"
        previous, count = entry["hash"], count + 1
    return True, count, f"{count} entries verified"
