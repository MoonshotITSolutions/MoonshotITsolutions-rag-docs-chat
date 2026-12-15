import json
from pathlib import Path

from conftest import ROOT
from rag_docs_chat.cli import main
from rag_docs_chat.config import Settings
from rag_docs_chat.evaluation import compare, evaluate, load_golden
from rag_docs_chat.service import build_service


def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "rag.db"))
    for name in ("RAG_PROVIDER", "RAG_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_cli_ingest_ask_docs_delete_roundtrip(tmp_path, monkeypatch, capsys):
    env(tmp_path, monkeypatch)
    assert main(["ingest", str(ROOT / "sample_docs")]) == 0
    assert main(["ask", "How many days of annual leave do full-time employees get?"]) == 0
    out = capsys.readouterr().out
    assert "24 days" in out and "leave-policy.md" in out
    assert main(["ask", "How many days of annual leave do full-time employees get?", "--json"]) == 0
    assert json.loads(capsys.readouterr().out.split("\n", 0)[0])["grounded"] is True
    main(["docs"])
    first_id = capsys.readouterr().out.split()[0]
    assert main(["delete", first_id]) == 0
    assert main(["delete", first_id]) == 2  # already gone: clean error, no traceback


def test_cli_errors_are_clean(tmp_path, monkeypatch, capsys):
    env(tmp_path, monkeypatch)
    assert main(["ingest", str(tmp_path / "nope.md")]) == 2
    assert main(["ask", "x" * 3000]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_reads_dotenv(tmp_path, monkeypatch, capsys):
    env(tmp_path, monkeypatch)
    (tmp_path / ".env").write_text("RAG_PROVIDER=anthropic\n")  # invalid without a key
    monkeypatch.delenv("RAG_PROVIDER", raising=False)
    assert main(["docs"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    monkeypatch.delenv("RAG_PROVIDER", raising=False)


def test_shipped_baseline_is_met():
    service = build_service(Settings(), db_path=":memory:")
    service.ingest_dir("default", ROOT / "sample_docs")
    report = evaluate(service, load_golden(ROOT / "eval" / "golden.json"))
    baseline = json.loads((ROOT / "eval" / "baseline.json").read_text())
    assert compare(report, baseline) == []


def test_compare_flags_regressions():
    assert compare({"hybrid_hit_at_3": 0.9, "hybrid_mrr": 1, "citation_hit_rate": 1, "refusal_rate": 1},
                   {"hybrid_hit_at_3": 1.0, "hybrid_mrr": 1}) == ["hybrid_hit_at_3 went from 1.0 to 0.9"]


def test_cli_eval_command_passes_and_detects_a_regression(tmp_path, monkeypatch, capsys):
    env(tmp_path, monkeypatch)
    base = ["eval", "--docs", str(ROOT / "sample_docs"), "--golden", str(ROOT / "eval/golden.json")]
    assert main(base + ["--baseline", str(ROOT / "eval/baseline.json")]) == 0
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"refusal_rate": 1.0}))
    assert main(base + ["--baseline", str(strict)]) == 1
    assert "REGRESSION" in capsys.readouterr().err
