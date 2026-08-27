from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .ingest import read_chunks
from .models import Chunk, SearchResult


class HybridRetriever:
    """Lexical retriever with optional semantic reranking.

    The lexical stage is dependency-light and deterministic. If a
    ``sentence-transformers`` model is supplied, its cosine score is blended
    with TF-IDF so short Russian queries are less sensitive to exact wording.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        min_score: float = 0.03,
        semantic_model: str | None = None,
        semantic_weight: float = 0.65,
    ):
        if not chunks:
            raise ValueError("At least one chunk is required")
        if not 0 <= semantic_weight <= 1:
            raise ValueError("semantic_weight must be between 0 and 1")
        self.chunks = chunks
        self.min_score = min_score
        self.semantic_weight = semantic_weight
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in chunks])
        self.semantic_encoder = None
        self.semantic_matrix = None
        if semantic_model:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install the optional 'llm' dependencies for semantic retrieval") from exc
            self.semantic_encoder = SentenceTransformer(semantic_model)
            self.semantic_matrix = np.asarray(
                self.semantic_encoder.encode(
                    [chunk.text for chunk in chunks], normalize_embeddings=True, show_progress_bar=True
                )
            )

    @classmethod
    def from_jsonl(cls, path: str | Path, min_score: float = 0.03) -> "HybridRetriever":
        return cls(read_chunks(path), min_score=min_score)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            return []
        lexical_scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        scores = lexical_scores
        if self.semantic_encoder is not None and self.semantic_matrix is not None:
            query_vector = np.asarray(
                self.semantic_encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            )[0]
            semantic_scores = self.semantic_matrix @ query_vector
            scores = (1 - self.semantic_weight) * lexical_scores + self.semantic_weight * semantic_scores
        ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)
        return [
            SearchResult(self.chunks[index], float(score))
            for index, score in ranked[:top_k]
            if float(score) >= self.min_score
        ]

    def save_metadata(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps({"chunks": len(self.chunks), "min_score": self.min_score}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return destination
