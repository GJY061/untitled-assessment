"""Labelled behavior evaluation, independent of artifact-validation passed flags."""

import json
from pathlib import Path

import pytest

from rag.chunking import chunk_documents
from rag.generation import ABSTENTION, extractive_answer
from rag.retrieval import TfidfRetriever
from rag.validation import validate_citations


CASES = json.loads(Path(__file__).with_name("semantic_cases.json").read_text(encoding="utf-8"))


def evaluate():
    counts = dict(correct_supported=0, correct_abstentions=0, false_supported=0,
                  incorrect_supported_answers=0, false_abstentions=0)
    rows = []
    for case in CASES:
        chunks = chunk_documents([{"doc_id": str(i), "text": t} for i, t in enumerate(case["documents"])])
        result = TfidfRetriever(chunks).retrieve([{"id": case["name"], "question": case["question"]}])[0]
        answer = extractive_answer(result)
        if answer["supported"]:
            if not case["supported"]:
                outcome = "false_supported"
            elif all(fragment.lower() in answer["answer"].lower() for fragment in case["contains"]):
                outcome = "correct_supported"
            else:
                outcome = "incorrect_supported_answers"
        else:
            outcome = "false_abstentions" if case["supported"] else "correct_abstentions"
        counts[outcome] += 1
        rows.append({"name": case["name"], "outcome": outcome, "answer": answer,
                     "citation_validation": validate_citations([answer], [result])[0]})
    return {"counts": counts, "cases": rows}


@pytest.fixture(scope="module")
def evaluation():
    return evaluate()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_labelled_answer(case, evaluation):
    row = next(row for row in evaluation["cases"] if row["name"] == case["name"])
    assert row["outcome"] in {"correct_supported", "correct_abstentions"}, row
    if not row["answer"]["supported"]:
        assert row["answer"]["answer"] == ABSTENTION and row["answer"]["citations"] == []


def test_evaluation_has_useful_positive_coverage(evaluation):
    counts = evaluation["counts"]
    assert counts["correct_supported"] >= 10
    assert counts["correct_abstentions"] >= 10
    assert counts["false_supported"] == counts["incorrect_supported_answers"] == counts["false_abstentions"] == 0


def test_paragraph_negation_cannot_validate_as_isolated_positive():
    text = "The following statement is false.\n\nGraphQL subscriptions are supported."
    chunk = {"chunk_id": "c", "doc_id": "d", "text": text, "start_char": 0, "score": 1.0}
    result = {"id": 1, "question": "Are GraphQL subscriptions supported?", "retrieved_chunks": [chunk]}
    for method in ("extractive", "openai"):
        answer = {"id": 1, "answer": "GraphQL subscriptions are supported.",
                  "supported": True, "citations": ["c"], "generation_method": method}
        assert not validate_citations([answer], [result])[0]["passed"]


@pytest.mark.parametrize("counter", ["Webhook logs are not retained.", "Webhook logs are retained for 30 days."])
def test_validation_considers_uncited_retrieved_counterevidence(counter):
    chunks = chunk_documents([{"doc_id": "positive", "text": "Webhook logs are retained for 14 days."},
                              {"doc_id": "negative", "text": counter}])
    result = TfidfRetriever(chunks).retrieve([{"id": 1, "question": "How long are webhook logs retained?"}])[0]
    for method in ("extractive", "openai"):
        answer = {"id": 1, "answer": chunks[0]["text"], "supported": True,
                  "citations": [chunks[0]["chunk_id"]], "generation_method": method}
        assert not validate_citations([answer], [result])[0]["passed"]


def test_free_ancillary_service_does_not_ground_free_subscription():
    chunks = chunk_documents([{"doc_id": "d", "text": "The subscription offers free onboarding."}])
    result = TfidfRetriever(chunks).retrieve([{"id": 1, "question": "Is the subscription free?"}])[0]
    answer = {"id": 1, "answer": "The subscription is free.", "supported": True,
              "citations": [chunks[0]["chunk_id"]], "generation_method": "openai"}
    assert not validate_citations([answer], [result])[0]["passed"]


def test_counterevidence_survives_missing_prefix_filter():
    chunks = chunk_documents([{"doc_id": "yes", "text": "Webhook logs are retained for 14 days."},
                              {"doc_id": "no", "text": "Webhook logs are not retained."}])
    # The negative chunk is retrieved without the beginning of its document.
    # It is unsafe to quote, but still makes the positive policy ambiguous.
    chunks[1]["start_char"] = 500
    chunks[1]["end_char"] += 500
    result = {"id": 1, "question": "How long are webhook logs retained?",
              "retrieved_chunks": [{**c, "score": 0.8} for c in chunks]}
    assert not extractive_answer(result)["supported"]
    answer = {"id": 1, "answer": chunks[0]["text"], "supported": True,
              "citations": [chunks[0]["chunk_id"]], "generation_method": "openai"}
    assert not validate_citations([answer], [result])[0]["passed"]
