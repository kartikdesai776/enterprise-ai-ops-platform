"""Hybrid retrieval: BM25 keyword search + vector search, merged with Reciprocal Rank Fusion (RRF).

Keyword search catches exact terms ("CISO", "USD 220"); vector search catches paraphrases
("can I fly business?"). RRF merges the two rankings without having to calibrate their scores.
The index is small enough to keep in memory and persist as two files (JSON + .npy).
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app.rag.chunking import Chunk
from app.rag.embeddings import Embedder
from app.rag.text import tokenize

RRF_K = 60
# Minimum cosine similarity for a vector hit to count as relevant, per embedder family.
MIN_SIMILARITY = {"fastembed": 0.55, "hash": 0.25}


@dataclass
class SearchHit:
    chunk: Chunk
    score: float          # fused RRF score
    bm25: float
    similarity: float


class HybridStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self._bm25 = BM25Okapi([tokenize(c.as_context()) for c in chunks]) if chunks else None

    # ---------- build / persist ----------

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "HybridStore":
        vectors = embedder.embed([c.as_context() for c in chunks]) if chunks else np.zeros((0, 1), np.float32)
        return cls(chunks, vectors, embedder)

    def save(self, index_path: Path) -> None:
        index_path.mkdir(parents=True, exist_ok=True)
        meta = {"embedder": self.embedder.name, "chunks": [asdict(c) for c in self.chunks]}
        (index_path / "chunks.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        np.save(index_path / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, index_path: Path, embedder: Embedder) -> "HybridStore":
        meta = json.loads((index_path / "chunks.json").read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise ValueError(
                f"Index was built with {meta['embedder']!r} but the current embedder is {embedder.name!r}. "
                "Re-run: python -m scripts.ingest"
            )
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(index_path / "vectors.npy"), embedder)

    # ---------- search ----------

    def search(self, query: str, top_k: int = 4) -> list[SearchHit]:
        if not self.chunks or not query.strip():
            return []

        bm25_scores = self._bm25.get_scores(tokenize(query)) if self._bm25 else np.zeros(len(self.chunks))
        query_vec = self.embedder.embed([query])[0]
        similarities = self.vectors @ query_vec

        min_sim = MIN_SIMILARITY.get(self.embedder.name.split(":")[0].split("-")[0], 0.5)
        fused: dict[int, float] = {}
        for rank, idx in enumerate(np.argsort(-bm25_scores)):
            if bm25_scores[idx] <= 0:
                break
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(np.argsort(-similarities)):
            if similarities[idx] < min_sim:
                break
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            SearchHit(self.chunks[i], score, float(bm25_scores[i]), float(similarities[i])) for i, score in ranked
        ]
