"""Deterministic citation checks and independent checks of saved artifacts."""

from collections import Counter
import math
from pathlib import Path

from rag.chunking import chunk_documents
from rag.evidence import (
    NUMBER, complete_quote, conflicting, evidence_passages, grounded_claims,
    normalize_numbers, select_passages,
)
from rag.generation import ABSTENTION, check_answer_shape
from rag.ingestion import load_documents, load_questions
from rag.io import read_json


REQUIRED_ARTIFACTS = (
    "documents.json", "chunks.json", "retrieval_results.json", "answers.json",
    "citation_validation.json", "final_answers.json", "questions.json", "index.json",
    "stage_history.json",
)
STAGES = (
    "INIT", "DOCUMENTS_LOADED", "CHUNKS_CREATED", "INDEX_BUILT", "QUESTIONS_LOADED",
    "RETRIEVAL_COMPLETE", "ANSWERS_GENERATED", "CITATIONS_VALIDATED",
    "RESULTS_EXPORTED", "VALIDATION_COMPLETE",
)


def numbers(text: str) -> set[str]:
    return {match.group() for match in NUMBER.finditer(normalize_numbers(text))}


def validate_citations(answers: list[dict], results: list[dict]) -> list[dict]:
    retrieved = {r["id"]: r for r in results}
    validations = []
    for answer in answers:
        issues = []
        try:
            check_answer_shape({k: answer[k] for k in ("answer", "supported", "citations")})
        except (ValueError, KeyError) as error:
            validations.append({"id": answer.get("id"), "passed": False, "issues": [str(error)]})
            continue
        result = retrieved.get(answer["id"])
        if result is None:
            issues.append("Question has no retrieval result")
        allowed = {c["chunk_id"]: c["text"] for c in result["retrieved_chunks"]} if result else {}
        citations = answer["citations"]
        invalid = sorted(set(citations) - allowed.keys())
        if invalid:
            issues.append(f"Citations were not retrieved for this question: {invalid}")
        if len(citations) != len(set(citations)):
            issues.append("Duplicate citations")
        if answer["supported"] and not citations:
            issues.append("Supported answer requires at least one citation")
        if not answer["supported"]:
            if citations:
                issues.append("Unsupported answer must not have citations")
            if answer["answer"] != ABSTENTION:
                issues.append("Unsupported answer must use the standard abstention message")
        if answer["supported"]:
            cited_text = "\n".join(allowed[c] for c in citations if c in allowed)
            missing_numbers = numbers(answer["answer"]) - numbers(cited_text)
            if missing_numbers:
                issues.append(f"Numeric claims absent from cited text: {sorted(missing_numbers)}")
            cited_chunks = [c for c in result["retrieved_chunks"] if c["chunk_id"] in citations] if result else []
            passages = evidence_passages(cited_chunks)
            try:
                context = evidence_passages(result["retrieved_chunks"]) if result else []
            except ValueError:
                # Standalone citation callers may omit consistent source-window
                # metadata. Do not merge disagreeing text. The artifact validator
                # separately enforces canonical source slices and offsets.
                context = [p for c in result["retrieved_chunks"] for p in evidence_passages([c])]
            if result and conflicting(result["question"], result["retrieved_chunks"]):
                issues.append("Retrieved context contains unresolved counterevidence")
            if answer.get("generation_method") == "extractive":
                if not complete_quote(answer["answer"], passages):
                    issues.append("Extractive answer must preserve complete supporting evidence spans")
                if result and not select_passages(result["question"], context, context=result["retrieved_chunks"]):
                    issues.append("Retrieved evidence does not establish the requested relationship")
            elif not grounded_claims(answer["answer"], passages):
                issues.append("Claim terms, entity, quantity, unit, or polarity lack local cited support")
        validations.append({"id": answer["id"], "passed": not issues, "issues": issues})
    return validations


def combine_results(answers: list[dict], results: list[dict], validations: list[dict]) -> list[dict]:
    by_question = {r["id"]: r for r in results}
    checks = {v["id"]: v for v in validations}
    return [{
        **answer,
        "retrieved_chunk_ids": [c["chunk_id"] for c in by_question[answer["id"]]["retrieved_chunks"]],
        "validation": checks[answer["id"]],
    } for answer in answers]


def validate_artifacts(
    artifacts_dir: Path, questions_path: Path, docs_dir: Path,
    *, allow_pending_validation: bool = False,
) -> dict:
    """Re-read inputs and recompute checks; never trust stored passed flags."""
    issues = []
    data = {}
    for filename in REQUIRED_ARTIFACTS:
        try:
            data[filename] = read_json(artifacts_dir / filename)
        except (OSError, ValueError) as error:
            issues.append(f"{filename}: {error}")
    if issues:
        return {"passed": False, "issues": issues}
    try:
        questions = load_questions(questions_path)
        documents = load_documents(docs_dir)
        issues.extend(_check_artifacts(data, questions, documents, allow_pending_validation))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as error:
        issues.append(f"Invalid input or artifact structure: {error}")
    return {"passed": not issues, "issues": issues}


def _check_artifacts(data: dict, questions: list[dict], documents: list[dict], allow_pending_validation: bool) -> list[str]:
    issues = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            issues.append(message)

    # Check basic structure before following IDs or offsets.
    for filename in REQUIRED_ARTIFACTS:
        expected = dict if filename == "index.json" else list
        if not isinstance(data[filename], expected):
            raise ValueError(f"{filename} must contain a {expected.__name__}")
    require(data["questions.json"] == questions, "Saved questions do not match the input questions")
    require(data["documents.json"] == documents, "Saved documents do not match current source files")
    history = data["stage_history.json"]
    expected_history = list(STAGES[:-1]) if allow_pending_validation else list(STAGES)
    require(history == expected_history, "Missing or out-of-order pipeline stages")
    question_ids = Counter(q["id"] for q in questions)
    for filename in ("retrieval_results.json", "answers.json", "citation_validation.json", "final_answers.json"):
        rows = data[filename]
        require(Counter(row["id"] for row in rows) == question_ids, f"{filename}: expected exactly one record per question")
    question_text = {q["id"]: q["question"] for q in questions}
    documents_by_id = {d["doc_id"]: d for d in data["documents.json"]}
    chunks = data["chunks.json"]
    index = data["index.json"]
    expected_chunks = chunk_documents(documents, index["chunk_size"], index["overlap"])
    require(chunks == expected_chunks, "Chunks differ from source windows, stable IDs, or recorded configuration")
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    require(len(chunks_by_id) == len(chunks), "Duplicate chunk IDs")
    for chunk in chunks:
        source = documents_by_id.get(chunk["doc_id"])
        require(source is not None, f"Unknown document for chunk {chunk['chunk_id']}")
        if source:
            start, end = chunk["start_char"], chunk["end_char"]
            require(type(start) is int and type(end) is int and 0 <= start < end <= len(source["text"]), "Invalid chunk offsets")
            require(source["text"][start:end] == chunk["text"], "Chunk text differs from exact source slice")
    require(data["index.json"]["chunk_ids"] == [c["chunk_id"] for c in chunks], "Index chunk IDs differ from saved chunks")
    for result in data["retrieval_results.json"]:
        require(result["question"] == question_text.get(result["id"]), "Retrieval question text differs from input")
        retrieved = result["retrieved_chunks"]
        require(len(retrieved) == min(3, len(chunks)), "Expected top 3 chunks (or all available if fewer)")
        require(len({c["chunk_id"] for c in retrieved}) == len(retrieved), "Duplicate retrieved chunks")
        scores = []
        for chunk in retrieved:
            canonical = chunks_by_id.get(chunk["chunk_id"])
            require(canonical is not None, "Retrieved chunk does not exist in chunks.json")
            if canonical:
                require(all(chunk[k] == canonical[k] for k in canonical), "Retrieved chunk differs from saved source chunk")
            score = chunk["score"]
            require(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1 + 1e-9, "Invalid cosine score")
            scores.append(score)
        require(scores == sorted(scores, reverse=True), "Retrieval scores are not descending")
    answers = data["answers.json"]
    for answer in answers:
        require(answer["question"] == question_text.get(answer["id"]), "Answer question text differs from input")
        check_answer_shape({k: answer[k] for k in ("answer", "supported", "citations")})
        require(answer.get("generation_method") != "openai_error", f"Question {answer['id']}: operational generation failure")
    recomputed = validate_citations(answers, data["retrieval_results.json"])
    for result in recomputed:
        issues.extend(f"Question {result['id']}: {issue}" for issue in result["issues"])
    require(recomputed == data["citation_validation.json"], "Saved citation validation differs from recomputed checks")
    expected_final = combine_results(answers, data["retrieval_results.json"], recomputed)
    require(expected_final == data["final_answers.json"], "Final answers differ from the intermediate artifacts")
    return issues
