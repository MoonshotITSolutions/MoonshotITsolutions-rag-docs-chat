import json
import logging

import pytest

from rag_docs_chat.config import Settings
from rag_docs_chat.errors import ConfigError
from rag_docs_chat.observability import JsonFormatter, Metrics


def test_metrics_render_prometheus_text():
    m = Metrics()
    m.inc("rag_answers_total", outcome="answered")
    m.inc("rag_answers_total", outcome="answered")
    m.observe("rag_http_request_seconds", 0.25, route="/ask")
    text = m.render()
    assert 'rag_answers_total{outcome="answered"} 2' in text
    assert 'rag_http_request_seconds_sum{route="/ask"} 0.250000' in text and 'rag_http_request_seconds_count{route="/ask"} 1' in text


def test_metric_labels_are_escaped():
    m = Metrics()
    m.inc("x", route='a"b\\c')
    assert 'route="a\\"b\\\\c"' in m.render()


def test_json_logs_include_fields():
    record = logging.LogRecord("t", logging.INFO, "", 0, "request", (), None)
    record.fields = {"status": 200}
    assert json.loads(JsonFormatter().format(record))["status"] == 200


def test_new_settings_are_validated():
    s = Settings.from_env({"RAG_PII": "mask", "RAG_RATE_PER_MIN": "30", "RAG_LLM_RETRIES": "4", "RAG_FAITHFULNESS": "llm"})
    assert (s.pii_mode, s.rate_per_minute, s.llm_retries, s.faithfulness) == ("mask", 30, 4, "llm")
    with pytest.raises(ConfigError) as error:
        Settings.from_env({"RAG_PII": "everything", "RAG_RATE_PER_MIN": "-1", "RAG_LLM_RETRIES": "99"})
    for name in ("RAG_PII", "RAG_RATE_PER_MIN", "RAG_LLM_RETRIES"):
        assert name in str(error.value)
