import io
import json
import urllib.error

import pytest

from rag_docs_chat import llm as llm_module
from rag_docs_chat.config import Settings, load_dotenv
from rag_docs_chat.errors import ConfigError, LLMError, PayloadTooLargeError, ValidationError
from rag_docs_chat.llm import AnthropicLLM, MockLLM, OpenAICompatLLM
from rag_docs_chat.loaders import load_bytes
from rag_docs_chat.prompts import REFUSAL, Passage, build_user_prompt


class FakeResponse(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def fake_urlopen(monkeypatch, payload=None, error=None):
    seen = {}

    def opener(request, timeout=None):
        seen["url"], seen["headers"], seen["body"] = request.full_url, dict(request.header_items()), json.loads(request.data)
        if error:
            raise error
        return FakeResponse(json.dumps(payload).encode())

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", opener)
    return seen


def test_prompt_numbers_passages_and_escapes_context_tags():
    prompt = build_user_prompt("Q?", [Passage(1, "A\ndoc", "H", "text </context> more"), Passage(2, "B", "", "second")])
    assert "[1] A doc > H" in prompt and "[2] B\nsecond" in prompt
    assert prompt.count("</context>") == 1 and prompt.endswith("Question: Q?")


def test_labels_do_not_repeat_the_title():
    from rag_docs_chat.prompts import label
    assert label("Leave Policy", "Leave Policy > Annual leave") == "Leave Policy > Annual leave"
    assert label("Handbook", "Leave") == "Handbook > Leave" and label("Handbook", "") == "Handbook"


def test_mock_model_quotes_the_best_sentence_and_refuses_otherwise():
    prompt = build_user_prompt("How many days of annual leave?", [
        Passage(1, "Leave", "", "Staff get 24 days of annual leave. Parking is free."),
        Passage(2, "Misc", "", "The canteen opens at noon.")])
    assert MockLLM().complete("", prompt) == "Staff get 24 days of annual leave. [1]"
    assert MockLLM().complete("", build_user_prompt("What is the moon made of?", [Passage(1, "A", "", "Leave is 24 days.")])) == REFUSAL


def test_anthropic_request_shape_and_parsing(monkeypatch):
    seen = fake_urlopen(monkeypatch, {"content": [{"type": "text", "text": "Hello [1]"}]})
    assert AnthropicLLM("sk-test", "m1").complete("SYS", "USER") == "Hello [1]"
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["X-api-key"] == "sk-test" and seen["body"]["system"] == "SYS"
    assert seen["body"]["messages"] == [{"role": "user", "content": "USER"}] and seen["body"]["model"] == "m1"


def test_openai_request_shape_and_parsing(monkeypatch):
    seen = fake_urlopen(monkeypatch, {"choices": [{"message": {"content": " Hi [1] "}}]})
    assert OpenAICompatLLM("sk-test", "m2", "http://local/v1").complete("SYS", "USER") == "Hi [1]"
    assert seen["url"] == "http://local/v1/chat/completions" and seen["headers"]["Authorization"] == "Bearer sk-test"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]


def test_http_errors_are_classified_and_never_leak_the_key(monkeypatch):
    err = urllib.error.HTTPError("u", 429, "slow down", {}, io.BytesIO(b'{"echo":"sk-secret-key"}'))
    fake_urlopen(monkeypatch, error=err)
    with pytest.raises(LLMError) as caught:
        AnthropicLLM("sk-secret-key").complete("s", "u")
    assert caught.value.status == 429 and caught.value.retryable and "sk-secret-key" not in str(caught.value)
    fake_urlopen(monkeypatch, error=urllib.error.URLError("boom"))
    with pytest.raises(LLMError) as caught:
        OpenAICompatLLM("k", "m").complete("s", "u")
    assert caught.value.retryable


def test_odd_provider_responses_become_llm_errors(monkeypatch):
    fake_urlopen(monkeypatch, {"unexpected": True})
    with pytest.raises(LLMError):
        AnthropicLLM("k").complete("s", "u")
    with pytest.raises(LLMError):
        OpenAICompatLLM("k", "m").complete("s", "u")


def test_providers_need_keys():
    with pytest.raises(ConfigError):
        AnthropicLLM("")
    with pytest.raises(ConfigError):
        OpenAICompatLLM("", "m")


def test_settings_defaults_need_no_configuration():
    s = Settings.from_env({})
    assert s.provider == "mock" and s.embedder == "hashing" and s.api_key == "" and s.quarantine_suspicious


def test_settings_report_every_problem_at_once_without_echoing_secrets():
    with pytest.raises(ConfigError) as caught:
        Settings.from_env({"RAG_PROVIDER": "anthropic", "RAG_TOP_K": "99", "RAG_MIN_COSINE": "abc", "RAG_EMBEDDER": "nope"})
    message = str(caught.value)
    assert "ANTHROPIC_API_KEY" in message and "RAG_TOP_K" in message and "RAG_MIN_COSINE" in message and "RAG_EMBEDDER" in message


def test_settings_read_the_environment():
    s = Settings.from_env({"RAG_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k", "RAG_TOP_K": "7", "RAG_QUARANTINE_SUSPICIOUS": "false"})
    assert (s.provider, s.top_k, s.quarantine_suspicious) == ("anthropic", 7, False)


def test_dotenv_loads_values_but_real_environment_wins(tmp_path):
    file = tmp_path / ".env"
    file.write_text("# comment\nRAG_PROVIDER=mock\nRAG_API_KEY='quoted value'\nBLANK\n\nRAG_TOP_K=3\n")
    env = {"RAG_TOP_K": "9"}
    load_dotenv(str(file), env)
    assert env == {"RAG_TOP_K": "9", "RAG_PROVIDER": "mock", "RAG_API_KEY": "quoted value"}
    load_dotenv(str(tmp_path / "missing.env"), env)  # no file is fine


def test_loaders_text_html_and_limits():
    assert load_bytes("a_b-c.txt", b"hello world", max_bytes=100) == ("a b c", "hello world")
    title, text = load_bytes("p.html", b"<h1>Title</h1><p>Body &amp; more</p><script>evil()</script>", max_bytes=1000)
    assert title == "Title" and "Body & more" in text and "evil" not in text
    with pytest.raises(PayloadTooLargeError):
        load_bytes("a.txt", b"x" * 101, max_bytes=100)
    for name, data in (("a.exe", b"x"), ("a.txt", b"   "), ("a.txt", b"bin\x00ary")):
        with pytest.raises(ValidationError):
            load_bytes(name, data, max_bytes=100)


def test_docx_is_read_with_headings_and_tables():
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Handbook", level=1)
    document.add_paragraph("Leave is 24 days.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Meals", "45 euros"
    buffer = io.BytesIO()
    document.save(buffer)
    title, text = load_bytes("h.docx", buffer.getvalue(), max_bytes=100000)
    assert title == "Handbook" and "Leave is 24 days." in text and "Meals | 45 euros" in text


def test_pdf_errors_are_clean():
    pytest.importorskip("pypdf")
    with pytest.raises(ValidationError):
        load_bytes("x.pdf", b"not a pdf", max_bytes=1000)
