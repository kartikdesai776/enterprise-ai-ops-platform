"""Text embeddings.

Claude does not offer an embeddings endpoint, so the default is FastEmbed: a small ONNX model
(bge-small, ~130 MB, downloaded once) that runs on the CPU with no GPU or API key. The "hash"
embedder is a deterministic fallback with no download, used by the test suite.
"""

import hashlib
from typing import Protocol

import numpy as np

from app.rag.text import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Feature-hashing bag of words. Weak semantically, but fast and offline."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in tokenize(text):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vectors[i, h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        return _normalise(vectors)


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # imported lazily: heavy and optional

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts)), dtype=np.float32))


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def build_embedder(provider: str, model_name: str) -> Embedder:
    if provider == "hash":
        return HashEmbedder()
    if provider == "fastembed":
        return FastEmbedEmbedder(model_name)
    raise ValueError(f"Unknown embedding provider: {provider!r}")
