from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    content: str
    score: float


class DocumentStore:
    def __init__(self, docs_path: Path, chunk_size: int = 420) -> None:
        self.docs_path = Path(docs_path)
        self.chunk_size = chunk_size
        self.chunks: List[RetrievedChunk] = []
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = None
        self._load_corpus()

    def _load_corpus(self) -> None:
        if not self.docs_path.exists():
            return
        for path in sorted(self.docs_path.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            for idx, part in enumerate(self._chunk_text(text)):
                chunk_id = f"{path.stem}::chunk{idx}"
                self.chunks.append(
                    RetrievedChunk(
                        chunk_id=chunk_id,
                        source=path.name,
                        content=part,
                        score=0.0,
                    )
                )
        if self.chunks:
            corpus = [c.content for c in self.chunks]
            self._matrix = self._vectorizer.fit_transform(corpus)

    def _chunk_text(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0
        for para in paragraphs:
            if current_len + len(para) > self.chunk_size and current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            current.append(para)
            current_len += len(para)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def retrieve(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        if not self.chunks or self._matrix is None:
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[RetrievedChunk] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    content=chunk.content,
                    score=float(scores[int(idx)]),
                )
            )
        return results


def format_citations(chunks: Sequence[RetrievedChunk]) -> List[str]:
    seen: Dict[str, bool] = {}
    citations: List[str] = []
    for chunk in chunks:
        if chunk.chunk_id not in seen:
            citations.append(chunk.chunk_id)
            seen[chunk.chunk_id] = True
    return citations
