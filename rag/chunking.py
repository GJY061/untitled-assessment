"""Fixed character windows with exact, end-exclusive source offsets."""

import hashlib


def chunk_documents(documents: list[dict], chunk_size: int = 600, overlap: int = 100) -> list[dict]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks = []
    for document in documents:
        text = document["text"]
        for start in range(0, len(text), chunk_size - overlap):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]
            if chunk_text.strip():
                identity = f"{document['doc_id']}:{start}:{end}:" + chunk_text
                chunk_id = "chunk_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
                chunks.append({
                    "chunk_id": chunk_id,
                    "doc_id": document["doc_id"],
                    "text": chunk_text,
                    "start_char": start,
                    "end_char": end,
                })
            if end == len(text):
                # break because overlap can otherwise produce a redundant trailing window
                break
    return chunks
