"""Retrieval agent: runs hybrid search over the policy index. No LLM call; pure search."""

from app.agents.history import question
from app.agents.state import AgentState, Source
from app.config import get_settings
from app.rag.service import get_store


def run(state: AgentState) -> dict:
    standalone = question(state)
    query = state.get("search_query") or standalone
    # Searching with both the keyword query and the standalone question helps when the router's
    # query drops a key term.
    hits = get_store().search(f"{query} {standalone}", top_k=get_settings().retrieval_top_k)
    sources: list[Source] = [
        {"id": f"S{i}", "title": h.chunk.title, "section": h.chunk.section, "file": h.chunk.file, "text": h.chunk.text}
        for i, h in enumerate(hits, start=1)
    ]
    found = ", ".join(f"{s['title']} > {s['section']}" for s in sources) or "nothing relevant"
    return {"sources": sources, "_summary": f"{len(sources)} sections: {found}"}
