"""Explicit pipeline orchestration; each stage writes its own inspectable output."""

from pathlib import Path

from rag.chunking import chunk_documents
from rag.generation import AnswerGenerator
from rag.ingestion import load_documents, load_questions
from rag.io import write_json
from rag.retrieval import TfidfRetriever
from rag.validation import STAGES, combine_results, validate_artifacts, validate_citations


def run_pipeline(
    docs_dir: Path, questions_path: Path, artifacts_dir: Path,
    chunk_size: int = 600, overlap: int = 100, generator: str = "extractive",
) -> dict:
    # make directory and parent directory
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    history = []

    def advance(stage: str) -> None:
        # stage-transition helper
        if STAGES[len(history)] != stage:
            raise RuntimeError(f"Unexpected stage: {stage}")
        history.append(stage)
        write_json(artifacts_dir / "stage_history.json", history)
        print(stage)
        # nested advance() function accesses history and artifacts_dir from its enclosing run_pipeline() call.

    advance("INIT")
    # Each run gets its own call log; no stale calls from a prior run.
    (artifacts_dir / "llm_calls.jsonl").write_text("", encoding="utf-8")
    # Writing an empty string creates an empty log or truncates an existing one.
    documents = load_documents(docs_dir)
    write_json(artifacts_dir / "documents.json", documents)
    advance("DOCUMENTS_LOADED")

    # A chunk is a fixed character window. Ranking smaller sections can locate the relevant material more precisely.
    chunks = chunk_documents(documents, chunk_size, overlap)
    write_json(artifacts_dir / "chunks.json", chunks)
    advance("CHUNKS_CREATED")

    retriever = TfidfRetriever(chunks)
    # BM25 adds retrieval parameters and another implementation
    # TF-IDF provides transparent local retrieval without credentials or a model service. It is suitable for this small corpus, although it is weaker at matching paraphrases
    write_json(artifacts_dir / "index.json", {
        **retriever.describe(), "chunk_size": chunk_size, "overlap": overlap,
    })
    advance("INDEX_BUILT")

    questions = load_questions(questions_path)
    write_json(artifacts_dir / "questions.json", questions)
    advance("QUESTIONS_LOADED")

    results = retriever.retrieve(questions)
    write_json(artifacts_dir / "retrieval_results.json", results)
    advance("RETRIEVAL_COMPLETE")

    answers = AnswerGenerator(generator, artifacts_dir).generate(results)
    write_json(artifacts_dir / "answers.json", answers)
    advance("ANSWERS_GENERATED")

    validations = validate_citations(answers, results)
    write_json(artifacts_dir / "citation_validation.json", validations)
    advance("CITATIONS_VALIDATED")

    write_json(artifacts_dir / "final_answers.json", combine_results(answers, results, validations))
    advance("RESULTS_EXPORTED")

    report = validate_artifacts(artifacts_dir, questions_path, docs_dir, allow_pending_validation=True)
    write_json(artifacts_dir / "validation_report.json", report)
    advance("VALIDATION_COMPLETE")
    summary = {
        "documents": len(documents), "chunks": len(chunks), "questions": len(questions),
        "supported_answers": sum(a["supported"] for a in answers),
        "generation_errors": sum(a.get("generation_method") == "openai_error" for a in answers),
        "citation_failures": sum(not v["passed"] for v in validations),
        "validation_failures": len(report["issues"]),
        "passed": report["passed"],
    }
    print(" | ".join(f"{key}: {value}" for key, value in summary.items()))
    return summary
