"""Test setup: every test gets a fresh database and index in a temp folder, the fake LLM and the
hash embedder, so the suite runs offline with no API key and no model download."""

import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "index"))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.db"))
    get_settings.cache_clear()

    from app import db
    from app.rag import service

    service.reset()
    db.init_db()
    yield
    service.reset()
    get_settings.cache_clear()


@pytest.fixture
def graph():
    from app.graph import build_graph
    from app.llm import FakeLLM

    return build_graph(FakeLLM())


@pytest.fixture
def client(graph):
    from fastapi.testclient import TestClient

    from app.api import app, runtime

    runtime.graph = graph
    with TestClient(app) as c:
        yield c
    runtime.graph = None
