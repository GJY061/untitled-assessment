from pathlib import Path
import subprocess
import sys

import pytest

from rag.io import read_json, write_json
from rag.pipeline import run_pipeline
from rag.validation import REQUIRED_ARTIFACTS, STAGES, validate_artifacts


@pytest.fixture
def inputs(tmp_path):
    docs = tmp_path / "new-knowledge" / "nested"
    docs.mkdir(parents=True)
    (docs / "anything.txt").write_bytes(b"Falcon delivery logs are retained for 21 days.\r\n")
    (docs.parent / "other.md").write_text("Falcon accepts access tokens for API authentication.", encoding="utf-8")
    questions_path = tmp_path / "new-questions.json"
    write_json(questions_path, [
        {"id": "unknown", "question": "Does Falcon support quantum replication?"},
        {"id": 91, "question": "How long are Falcon delivery logs retained?"},
    ])
    return docs.parent, questions_path, tmp_path / "outputs"


def test_full_pipeline_replacement_inputs_and_reproducibility(inputs):
    docs, questions, artifacts = inputs
    summary = run_pipeline(docs, questions, artifacts, chunk_size=120, overlap=20, generator="extractive")
    assert summary["passed"]
    assert summary["documents"] == 2
    assert summary["supported_answers"] == 1
    assert read_json(artifacts / "stage_history.json") == list(STAGES)
    assert all((artifacts / f).is_file() for f in REQUIRED_ARTIFACTS)
    final = read_json(artifacts / "final_answers.json")
    assert final[0]["supported"] is False
    assert "21 days" in final[1]["answer"]
    assert len(final[1]["retrieved_chunk_ids"]) == 2
    assert validate_artifacts(artifacts, questions, docs)["passed"]
    snapshots = {f: (artifacts / f).read_bytes() for f in REQUIRED_ARTIFACTS}
    run_pipeline(docs, questions, artifacts, 120, 20, "extractive")
    assert snapshots == {f: (artifacts / f).read_bytes() for f in REQUIRED_ARTIFACTS}


@pytest.mark.parametrize("tamper", ["missing", "json", "answer", "citation", "source", "final", "offset", "retrieval", "stage", "chunk_id"])
def test_independent_validator_detects_tampering(inputs, tamper):
    docs, questions, artifacts = inputs
    run_pipeline(docs, questions, artifacts, generator="extractive")
    if tamper == "missing":
        (artifacts / "chunks.json").unlink()
    elif tamper == "json":
        (artifacts / "answers.json").write_text("{bad json", encoding="utf-8")
    elif tamper == "answer":
        rows = read_json(artifacts / "answers.json")
        write_json(artifacts / "answers.json", rows + rows[:1])
    elif tamper == "citation":
        rows = read_json(artifacts / "answers.json")
        rows[1]["citations"] = ["fake"]
        write_json(artifacts / "answers.json", rows)
    elif tamper == "source":
        (docs / "other.md").write_text("Changed policy", encoding="utf-8")
    elif tamper == "final":
        rows = read_json(artifacts / "final_answers.json")
        rows[1]["answer"] = "Made up answer"
        write_json(artifacts / "final_answers.json", rows)
    elif tamper == "offset":
        rows = read_json(artifacts / "chunks.json")
        rows[0]["start_char"] += 1
        write_json(artifacts / "chunks.json", rows)
    elif tamper == "stage":
        write_json(artifacts / "stage_history.json", list(STAGES[:-1]))
    elif tamper == "chunk_id":
        rows = read_json(artifacts / "chunks.json")
        rows[0]["chunk_id"] = "wrong-stable-id"
        write_json(artifacts / "chunks.json", rows)
    else:
        rows = read_json(artifacts / "retrieval_results.json")
        rows[0]["retrieved_chunks"] *= 2
        write_json(artifacts / "retrieval_results.json", rows)
    report = validate_artifacts(artifacts, questions, docs)
    assert not report["passed"]
    assert report["issues"]


def test_empty_documents_still_produce_abstentions(inputs):
    docs, questions, artifacts = inputs
    for path in docs.rglob("*"):
        if path.is_file():
            path.write_text("", encoding="utf-8")
    summary = run_pipeline(docs, questions, artifacts, generator="extractive")
    assert summary["passed"]
    assert summary["chunks"] == 0
    assert summary["supported_answers"] == 0


def test_both_clis_and_nonzero_validation_exit(inputs):
    docs, questions, artifacts = inputs
    root = Path(__file__).resolve().parents[1]
    options = ["--docs", str(docs), "--questions", str(questions), "--artifacts", str(artifacts)]
    process = subprocess.run([sys.executable, "run.py", *options, "--generator", "extractive"], cwd=root, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    process = subprocess.run([sys.executable, "validate.py", *options], cwd=root, capture_output=True, text=True)
    assert process.returncode == 0, process.stdout
    write_json(artifacts / "answers.json", [])
    process = subprocess.run([sys.executable, "validate.py", *options], cwd=root, capture_output=True, text=True)
    assert process.returncode == 1
    assert "FAIL" in process.stdout
