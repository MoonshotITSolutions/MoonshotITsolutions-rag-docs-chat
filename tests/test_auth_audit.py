import json
import os
import stat

import pytest

from rag_docs_chat.audit import AuditLog, verify
from rag_docs_chat.auth import (KeyRing, Principal, RateLimiter, create_key, hash_token, list_keys, revoke_key)
from rag_docs_chat.errors import ValidationError


def test_tokens_are_stored_hashed_and_file_is_private(tmp_path):
    path = str(tmp_path / "keys.json")
    token = create_key(path, "ci-bot")
    text = open(path).read()
    assert token not in text and hash_token(token) in text
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert "sha256" not in json.dumps(list_keys(path))


def test_authenticate_scopes_and_actions(tmp_path):
    path = str(tmp_path / "keys.json")
    reader = create_key(path, "hr-reader", collections=["hr"], actions=["read"])
    admin = create_key(path, "admin")
    ring = KeyRing(path)
    principal = ring.authenticate(reader)
    assert principal.key_id == "hr-reader"
    assert principal.allows("read", "hr")
    assert not principal.allows("read", "finance") and not principal.allows("ingest", "hr")
    assert ring.authenticate(admin).allows("delete", "anything")
    assert ring.authenticate("rdc_wrong") is None and ring.authenticate("") is None


def test_revocation_and_expiry_take_effect_without_restart(tmp_path):
    path = str(tmp_path / "keys.json")
    token = create_key(path, "temp")
    short = create_key(path, "short", expires_days=1, now=1000.0)
    ring = KeyRing(path, clock=lambda: 1000.0 + 2 * 86400)
    assert ring.authenticate(short) is None
    assert ring.authenticate(token) is not None
    revoke_key(path, "temp")
    os.utime(path, ns=(10**18, 10**18 + 5))  # make sure the change is seen even on coarse file timestamps
    assert ring.authenticate(token) is None


def test_legacy_single_key_still_works_and_open_mode_is_explicit(tmp_path):
    assert KeyRing(legacy_key="secret").authenticate("secret").key_id == "legacy-admin"
    assert not KeyRing().enabled


def test_key_management_validation(tmp_path):
    path = str(tmp_path / "keys.json")
    create_key(path, "a")
    for bad in (lambda: create_key(path, "a"), lambda: create_key(path, "b c"), lambda: create_key(path, "b", actions=["root"]),
                lambda: revoke_key(path, "missing")):
        with pytest.raises(ValidationError):
            bad()


def test_principal_allows():
    assert Principal("x", ("hr",), frozenset({"read"})).allows("read", "hr")


def test_rate_limiter_bursts_then_refills():
    now = [0.0]
    limiter = RateLimiter(60, clock=lambda: now[0])  # one token per second, burst of 60
    assert all(limiter.check("k") == 0 for _ in range(60))
    wait = limiter.check("k")
    assert 0.9 < wait <= 1.0
    now[0] += 2
    assert limiter.check("k") == 0
    assert limiter.check("other") == 0  # buckets are per key
    assert RateLimiter(0).check("k", 999) == 0  # 0 means unlimited


def test_rate_limiter_charges_heavy_calls_more():
    limiter = RateLimiter(10, clock=lambda: 0.0)
    assert limiter.check("k", 5) == 0 and limiter.check("k", 5) == 0 and limiter.check("k", 5) > 0


def test_audit_chain_verifies_and_detects_tampering(tmp_path):
    path = str(tmp_path / "audit.jsonl")
    log = AuditLog(path, clock=lambda: 1.0)
    for i in range(3):
        log.record("ci-bot", "ingest", "hr", f"doc{i}", chunks=i)
    ok, count, _ = verify(path)
    assert ok and count == 3
    lines = open(path).read().splitlines()
    forged = json.loads(lines[1])
    forged["actor"] = "someone-else"
    for name, edited in {
        "edit": [lines[0], json.dumps(forged), lines[2]],
        "delete": [lines[0], lines[2]],
        "reorder": [lines[1], lines[0], lines[2]],
        "truncate-middle": [lines[0], lines[1]][:1] + [lines[2]],
    }.items():
        open(path, "w").write("\n".join(edited) + "\n")
        assert verify(path)[0] is False, name


def test_audit_log_continues_the_chain_after_restart(tmp_path):
    path = str(tmp_path / "audit.jsonl")
    AuditLog(path).record("a", "ask")
    AuditLog(path).record("a", "ask")
    assert verify(path) == (True, 2, "2 entries verified")
