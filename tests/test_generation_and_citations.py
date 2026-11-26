import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag.generation import ABSTENTION, AnswerGenerator, extractive_answer
from rag.validation import validate_citations


def result(question="How long are webhook logs retained?", text="Webhook logs are retained for 14 days."):
    return {
        "id": "q", "question": question,
        "retrieved_chunks": [{
            "chunk_id": "c1", "doc_id": "d", "text": text,
            "start_char": 0, "end_char": len(text), "score": 0.8,
        }],
    }


def answer(text="Webhook logs are retained for 14 days.", supported=True, citations=None):
    return {
        "id": "q", "question": "How long are webhook logs retained?",
        "answer": text, "supported": supported,
        "citations": ["c1"] if citations is None else citations,
    }


def fake_client(value=None, *, error=None, refusal=None, finish_reason="stop"):
    create = Mock()
    if error:
        create.side_effect = error
    else:
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(content=json.dumps(value), refusal=refusal),
        )])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_extractive_quotes_evidence_and_abstains_on_unseen_feature():
    evidence = result()
    generated = extractive_answer(evidence)
    assert generated["supported"]
    assert generated["answer"] in evidence["retrieved_chunks"][0]["text"]
    assert generated["citations"] == ["c1"]
    assert validate_citations([generated], [evidence])[0]["passed"]
    evidence["question"] = "Do webhook logs support GraphQL subscriptions?"
    unsupported = extractive_answer(evidence)
    assert unsupported["answer"] == ABSTENTION
    assert unsupported["supported"] is False
    assert unsupported["citations"] == []


def test_decimal_sentence_is_not_split():
    evidence = result("What authentication methods does the API support?", "The API supports authentication with OAuth 2.0 bearer tokens.")
    generated = extractive_answer(evidence)
    assert generated["answer"] == evidence["retrieved_chunks"][0]["text"]


def test_cut_off_sentence_and_zero_scores_abstain():
    evidence = result(text="Webhook logs are retained for 14 days")
    assert not extractive_answer(evidence)["supported"]
    evidence = result(text="webhook logs are retained for 14 days.")
    evidence["retrieved_chunks"][0]["start_char"] = 20
    assert not extractive_answer(evidence)["supported"]
    evidence = result()
    evidence["retrieved_chunks"][0]["score"] = 0
    assert not extractive_answer(evidence)["supported"]


@pytest.mark.parametrize("record,expected", [
    (answer(citations=[]), "requires at least one citation"),
    (answer(citations=["invented"]), "not retrieved"),
    (answer(ABSTENTION, False), "must not have citations"),
    (answer("It lasts 99 days."), "Numeric claims"),
    (answer(citations=["c1", "c1"]), "Duplicate citations"),
    (answer("An unsupported claim", False, []), "standard abstention"),
])
def test_citation_rule_failures(record, expected):
    validation = validate_citations([record], [result()])[0]
    assert not validation["passed"]
    assert any(expected in issue for issue in validation["issues"])


def test_citation_in_other_questions_retrieval_is_invalid():
    other = result()
    other["id"] = "other"
    other["retrieved_chunks"][0]["chunk_id"] = "c2"
    check = validate_citations([answer(citations=["c2"])], [result(), other])[0]
    assert not check["passed"]


def test_numeric_check_uses_whole_numbers_and_only_cited_chunks():
    evidence = result()
    evidence["retrieved_chunks"].append({**evidence["retrieved_chunks"][0], "chunk_id": "c2", "text": "Audit logs last 99 days."})
    assert not validate_citations([answer("Logs last 4 days.")], [evidence])[0]["passed"]
    assert not validate_citations([answer("Logs last 99 days.")], [evidence])[0]["passed"]
    assert validate_citations([answer("Logs last 14 days.")], [evidence])[0]["passed"]


def test_auto_without_key_is_offline(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = fake_client()
    generated = AnswerGenerator("auto", tmp_path, client=client).generate([result()])
    assert generated[0]["generation_method"] == "extractive"
    client.chat.completions.create.assert_not_called()
    assert not (tmp_path / "llm_calls.jsonl").exists()


def test_openai_schema_and_sanitized_log(tmp_path, monkeypatch):
    secret = "test-key-do-not-log"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    value = {"answer": "Webhook logs are retained for 14 days.", "supported": True, "citations": ["c1"]}
    client = fake_client(value)
    generated = AnswerGenerator("auto", tmp_path, client=client).generate([result()])[0]
    assert generated["answer"] == value["answer"]
    request = client.chat.completions.create.call_args.kwargs
    assert request["response_format"]["json_schema"]["strict"] is True
    assert "only" in request["messages"][0]["content"]
    log_text = (tmp_path / "llm_calls.jsonl").read_text(encoding="utf-8")
    assert secret not in log_text
    log = json.loads(log_text)
    assert log["status"] == "success"
    assert log["provider"] == "openai"
    assert log["question_id"] == "q"
    assert len(log["prompt_hash"]) == 64
    assert log["input_artifacts"]


@pytest.mark.parametrize("client", [
    fake_client({"answer": "Wrong schema"}),
    fake_client(error=RuntimeError("secret-provider-error")),
    fake_client({}, refusal="refused"),
    fake_client({}, finish_reason="length"),
])
def test_provider_failures_abstain_without_logging_error_content(tmp_path, client):
    generated = AnswerGenerator("openai", tmp_path, client=client).generate([result()])[0]
    assert generated["answer"] == ABSTENTION
    assert not generated["supported"]
    assert generated["citations"] == []
    text = (tmp_path / "llm_calls.jsonl").read_text(encoding="utf-8")
    assert json.loads(text)["status"] == "error"
    assert "secret-provider-error" not in text


def test_openai_invalid_citation_is_flagged(tmp_path):
    client = fake_client({"answer": "14 days.", "supported": True, "citations": ["fake"]})
    generated = AnswerGenerator("openai", tmp_path, client=client).generate([result()])
    assert not validate_citations(generated, [result()])[0]["passed"]


def test_explicit_openai_requires_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        AnswerGenerator("openai", tmp_path)
