"""API keys, per-collection permissions and rate limiting.

Keys live in a JSON file as SHA-256 hashes, so the file alone cannot be used to call the API. The token is shown once,
when it is created. The file is re-read when it changes, so a key can be revoked without restarting the server.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError, ValidationError

ACTIONS = ("read", "ingest", "delete")
TOKEN_PREFIX = "rdc_"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass(frozen=True)
class Principal:
    key_id: str
    collections: tuple[str, ...] = ("*",)
    actions: frozenset[str] = frozenset(ACTIONS)

    def allows(self, action: str, collection: str) -> bool:
        return action in self.actions and ("*" in self.collections or collection in self.collections)


ANONYMOUS = Principal("anonymous")  # only used when no keys are configured (local development)


class KeyRing:
    def __init__(self, path: str = "", legacy_key: str = "", clock=time.time):
        self._path, self._clock = path, clock
        self._legacy = hash_token(legacy_key) if legacy_key else ""
        self._mtime, self._entries, self._lock = None, [], threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self._path or self._legacy)

    def _load(self) -> list[dict]:
        if not self._path:
            return []
        file = Path(self._path)
        if not file.is_file():
            return []
        mtime = file.stat().st_mtime_ns
        with self._lock:
            if mtime != self._mtime:
                try:
                    data = json.loads(file.read_text(encoding="utf-8"))
                    self._entries = list(data.get("keys", []))
                except (OSError, ValueError, AttributeError) as error:
                    raise ConfigError(f"cannot read the keys file: {type(error).__name__}") from None
                self._mtime = mtime
            return self._entries

    def authenticate(self, token: str) -> Principal | None:
        """Constant-time comparison against every key, so timing does not reveal which one was close."""
        digest = hash_token(token or "")
        match: Principal | None = None
        if self._legacy and hmac.compare_digest(digest, self._legacy):
            match = Principal("legacy-admin")
        for entry in self._load():
            if not hmac.compare_digest(digest, str(entry.get("sha256", ""))):
                continue
            expires = entry.get("expires_at")
            if entry.get("revoked") or (expires is not None and expires < self._clock()):
                continue
            match = Principal(str(entry["id"]), tuple(entry.get("collections", [])) or ("*",),
                              frozenset(entry.get("actions", ACTIONS)))
        return match


# --- key management (used by the CLI) ---------------------------------------------------------

def _read(path: str) -> dict:
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {"keys": []}


def _write(path: str, data: dict) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=file.parent, prefix=".keys-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
        os.chmod(temp, 0o600)
        os.replace(temp, file)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def create_key(path: str, key_id: str, collections: list[str] | None = None, actions: list[str] | None = None,
               expires_days: float | None = None, now: float | None = None) -> str:
    """Add a key and return the token. The token is not stored anywhere: only its hash is."""
    if not key_id or not all(c.isalnum() or c in "-_." for c in key_id):
        raise ValidationError("key id may contain letters, digits, '-', '_' and '.'")
    actions = actions or list(ACTIONS)
    if not set(actions) <= set(ACTIONS):
        raise ValidationError(f"actions must be from: {', '.join(ACTIONS)}")
    data = _read(path)
    if any(k["id"] == key_id for k in data["keys"]):
        raise ValidationError(f"a key named {key_id!r} already exists")
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    now = time.time() if now is None else now
    data["keys"].append({"id": key_id, "sha256": hash_token(token), "collections": collections or ["*"],
                         "actions": actions, "created_at": now,
                         "expires_at": now + expires_days * 86400 if expires_days else None, "revoked": False})
    _write(path, data)
    return token


def revoke_key(path: str, key_id: str) -> None:
    data = _read(path)
    for key in data["keys"]:
        if key["id"] == key_id:
            key["revoked"] = True
            _write(path, data)
            return
    raise ValidationError(f"no key named {key_id!r}")


def list_keys(path: str) -> list[dict]:
    return [{k: v for k, v in key.items() if k != "sha256"} for key in _read(path)["keys"]]


# --- rate limiting -----------------------------------------------------------------------------

class RateLimiter:
    """Token bucket per key: `per_minute` tokens refill continuously; a burst of up to per_minute is allowed."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self._clock = per_minute, clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key_id: str, cost: float = 1.0) -> float:
        """Return 0.0 if allowed, otherwise the number of seconds to wait."""
        if self.per_minute <= 0:
            return 0.0
        rate, now = self.per_minute / 60.0, self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key_id, (float(self.per_minute), now))
            tokens = min(float(self.per_minute), tokens + (now - last) * rate)
            if tokens >= cost:
                self._buckets[key_id] = (tokens - cost, now)
                return 0.0
            self._buckets[key_id] = (tokens, now)
            return (cost - tokens) / rate
