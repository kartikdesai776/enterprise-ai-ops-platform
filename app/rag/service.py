"""Builds, loads and caches the policy index used by the retrieval agent, the tools and the API."""

import threading

from app.config import get_settings
from app.rag.chunking import load_directory
from app.rag.embeddings import build_embedder
from app.rag.store import HybridStore

_lock = threading.Lock()
_store: HybridStore | None = None


def ingest() -> HybridStore:
    """(Re)build the index from data/policies and save it to disk."""
    global _store
    s = get_settings()
    embedder = build_embedder(s.embedding_provider, s.embedding_model)
    store = HybridStore.build(load_directory(s.policies_dir), embedder)
    store.save(s.index_path)
    with _lock:
        _store = store
    return store


def get_store() -> HybridStore:
    """Load the saved index, building it first if it does not exist yet."""
    global _store
    with _lock:
        if _store is not None:
            return _store
    s = get_settings()
    if (s.index_path / "chunks.json").exists():
        try:
            store = HybridStore.load(s.index_path, build_embedder(s.embedding_provider, s.embedding_model))
        except ValueError:
            store = ingest()  # embedder changed since the last build
    else:
        store = ingest()
    with _lock:
        _store = store
    return store


def reset() -> None:
    global _store
    with _lock:
        _store = None
