"""Load inputs without depending on source filenames or question order."""

import hashlib
from pathlib import Path

from rag.io import read_json


def load_documents(docs_dir: Path) -> list[dict]:
    if not docs_dir.is_dir():
        raise ValueError(f"Document directory does not exist: {docs_dir}")
    # docs_dir.rglob("*") Recursively discovers entries under the directory, including nested folders
    # p.is_file()	Keeps files and excludes directories
    # p.suffix	Gets the final extension, such as .txt
    # p.relative_to(docs_dir)	Removes the document-root prefix
    # .as_posix()	Represents separators using /
    paths = sorted(
        (p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}),
        key=lambda p: p.relative_to(docs_dir).as_posix(),
    )
    # Recursive discovery supports replacement knowledge bases without code changes. Relative paths avoid tying artifacts to one developer’s machine.
    if not paths:
        raise ValueError(f"No .md or .txt documents found in {docs_dir}")
    documents = []
    for path in paths:
        relative_path = path.relative_to(docs_dir).as_posix()
        # Relative paths make IDs independent of the checkout's absolute location.
        doc_id = "doc_" + hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]
        # newline="" preserves CRLF characters for exact source offsets.
        # newline="" preserves original newline character so later chunks can accurately describe their positions within it
        with path.open(encoding="utf-8", newline="") as source:
            text = source.read()
        documents.append({"doc_id": doc_id, "path": relative_path, "text": text})
        # The ID identifies the source location. It is not a content-version identifier or a semantic representation.
    return documents


def load_questions(path: Path) -> list[dict]:
    questions = read_json(path)
    if not isinstance(questions, list):
        raise ValueError("questions.json must contain a JSON array")
    seen = set()
    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Each question must be an object")
        qid = question.get("id")
        if type(qid) not in (int, str) or (isinstance(qid, str) and not qid.strip()):
            raise ValueError("Question IDs must be integers or nonempty strings")
        if qid in seen:
            # unique question IDs
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        if not isinstance(question.get("question"), str) or not question["question"].strip():
            raise ValueError(f"Question {qid} must contain nonempty question text")
    return [{"id": q["id"], "question": q["question"]} for q in questions]
