"""Runtime TF-IDF indexing and cosine ranking, with deterministic tie-breaking."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        # IDF(term) = ln((1 + N) / (1 + DF(term))) + 1
        self.matrix = None
        # Rows correspond to chunks. Columns correspond to learned unigram or bigram features. Each value is a normalized TF-IDF weight
        if chunks:
            try:
                self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])
            except ValueError as error:
                # Stopword-only and punctuation-only corpora have no usable vocabulary.
                if "empty vocabulary" not in str(error):
                    raise

    def describe(self) -> dict:
        # returns metadata
        return {
            "method": "sklearn TfidfVectorizer + cosine_similarity",
            "stop_words": "english",
            "ngram_range": [1, 2],
            "chunk_ids": [c["chunk_id"] for c in self.chunks],
            "vocabulary": self.vectorizer.vocabulary_ if self.matrix is not None else {},
            "idf": self.vectorizer.idf_.tolist() if self.matrix is not None else [],
        }

    def retrieve(self, questions: list[dict], top_k: int = 3) -> list[dict]:
        if not 1 <= top_k <= 3:
            raise ValueError("top_k must be between 1 and 3")
        results = []
        for question in questions:
            scores = (
                # similarity(q, c) = dot(q, c) / (length(q) × length(c))
                # dot product: q[0]×c[0] + q[1]×c[1] + ... + q[179]×c[179]
                cosine_similarity(self.vectorizer.transform([question["question"]]), self.matrix)[0]
                if self.matrix is not None else [0.0] * len(self.chunks)
            )
            # rank the chunks
            order = sorted(
                range(len(self.chunks)),
                key=lambda i: (-float(scores[i]), self.chunks[i]["chunk_id"]),
            )[:top_k]
            results.append({
                # **question copies the original ID and question text into the result.
                **question,
                "retrieved_chunks": [{**self.chunks[i], "score": float(scores[i])} for i in order],
            })
        return results
