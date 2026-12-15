from conftest import ScriptedLLM, make_service
from rag_docs_chat.faithfulness import check_answer

PASSAGE = ["Full-time employees receive 24 days of paid annual leave per calendar year. "
           "Employees may carry over up to 5 unused days."]


def test_supported_sentence_passes():
    result = check_answer("Full-time employees receive 24 days of paid annual leave. [1]", PASSAGE)
    assert result.score == 1.0 and not result.unsupported


def test_invented_number_is_caught():
    result = check_answer("Full-time employees receive 30 days of paid annual leave. [1]", PASSAGE)
    assert result.score == 0.0 and "30" in result.unsupported[0].reason


def test_claim_about_something_the_passage_never_mentions():
    result = check_answer("Employees can also work from Mars. [1]", PASSAGE)
    assert result.unsupported and "content words" in result.unsupported[0].reason


def test_reversed_meaning_is_caught_by_negation_check():
    result = check_answer("Employees may not carry over unused days. [1]", PASSAGE)
    assert result.unsupported and "negation" in result.unsupported[0].reason


def test_uncited_claim_is_unsupported_and_markers_next_to_full_stops_work():
    assert check_answer("Full-time employees receive 24 days of paid annual leave. [1]", PASSAGE).score == 1.0
    result = check_answer("Employees get leave.", PASSAGE)
    assert result.unsupported[0].cited == ()


def test_partly_supported_answer_scores_proportionally():
    result = check_answer("Full-time employees receive 24 days of paid annual leave [1]. They get a car [1].", PASSAGE)
    assert result.score == 0.5 and result.checked == 2


def test_llm_judge_mode_uses_the_model_verdict():
    judge = ScriptedLLM("UNSUPPORTED")
    result = check_answer("Full-time employees receive 24 days of paid annual leave. [1]", PASSAGE, mode="llm", llm=judge)
    assert result.score == 0.0 and result.unsupported[0].reason == "judged by the model"
    assert "Statement" in judge.calls[0][1]


def test_service_warns_about_unsupported_sentences():
    service = make_service(ScriptedLLM("Employees receive 99 days of paid annual leave per year. [1]"))
    service.ingest_text("c", "Leave", "# Leave\n\nEmployees receive 24 days of paid annual leave per year.")
    answer = service.ask("How many days of annual leave?", "c")
    assert answer.faithfulness == 0.0 and answer.unsupported
    assert any("not supported" in w for w in answer.warnings)


def test_faithfulness_can_be_switched_off():
    service = make_service(ScriptedLLM("Employees receive 99 days of paid annual leave per year. [1]"), faithfulness="off")
    service.ingest_text("c", "Leave", "# Leave\n\nEmployees receive 24 days of paid annual leave per year.")
    assert service.ask("How many days of annual leave?", "c").faithfulness is None
