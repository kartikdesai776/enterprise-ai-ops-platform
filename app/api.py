"""FastAPI app: chat, human approvals, tickets, audit log, health and metrics.

Identity: the X-Employee-Id header stands in for a real SSO login (OIDC/JWT). In production,
read the employee id from a verified token instead, and keep everything else the same.
"""

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import db
from app.config import get_settings
from app.graph import build_graph, fresh_turn, sqlite_checkpointer
from app.llm import LLMError, LLMRefusal, build_llm
from app.observability import REQUESTS, logger, setup_logging
from app.rag import service as rag
from app.schemas import AgentStep, ApprovalRequest, ChatRequest, ChatResponse, Citation, PendingApproval

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class Runtime:
    """Holds the compiled graph. Built once at startup; tests swap in their own."""

    graph: Any = None


runtime = Runtime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    db.init_db()
    rag.get_store()  # build or load the policy index now, not on the first question
    if runtime.graph is None:
        runtime.graph = build_graph(build_llm(), sqlite_checkpointer())
    logger.info("startup", extra={"llm": settings.llm_provider, "model": settings.claude_model,
                                  "embeddings": settings.embedding_provider})
    yield


app = FastAPI(title="Enterprise AI Ops Platform", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------- identity ----------


def current_employee(x_employee_id: str = Header(default="E100")) -> dict[str, Any]:
    employee = db.get_employee(x_employee_id)
    if employee is None:
        raise HTTPException(401, f"Unknown employee id {x_employee_id!r}")
    return employee


def require_hr(employee: dict = Depends(current_employee)) -> dict:
    if employee["role"] != "hr":
        raise HTTPException(403, "HR role required")
    return employee


# ---------- helpers ----------


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _pending_interrupt(thread_id: str) -> dict | None:
    snapshot = runtime.graph.get_state(_config(thread_id))
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


def _build_response(thread_id: str) -> ChatResponse:
    state = runtime.graph.get_state(_config(thread_id)).values
    pending = _pending_interrupt(thread_id)
    cited = set(state.get("cited_sources") or [])
    citations = [
        Citation(source_id=s["id"], title=s["title"], section=s["section"], file=s["file"], snippet=s["text"][:300])
        for s in state.get("sources") or []
        if s["id"] in cited
    ] if state.get("intent") == "policy_question" else []

    if pending:
        status, answer = "awaiting_approval", f"{pending['explanation']} Please approve or reject this action."
    elif state.get("status") == "blocked":
        status, answer = "blocked", state.get("answer", "")
    else:
        status, answer = "completed", state.get("answer", "")

    REQUESTS.labels(status=status).inc()
    return ChatResponse(
        thread_id=thread_id,
        status=status,
        answer=answer,
        intent=state.get("intent") or None,
        citations=citations,
        steps=[AgentStep(**s) for s in state.get("steps") or []],
        pending_approval=PendingApproval(**pending) if pending else None,
        tool_result=state.get("tool_result"),
    )


def _run(thread_id: str, graph_input: Any) -> ChatResponse:
    try:
        runtime.graph.invoke(graph_input, _config(thread_id))
    except LLMRefusal as e:
        return ChatResponse(thread_id=thread_id, status="blocked", answer=e.user_message)
    except LLMError as e:
        logger.error("llm_error", extra={"type": type(e).__name__, "error": str(e)[:500]})
        raise HTTPException(e.status, e.user_message) from None
    return _build_response(thread_id)


# ---------- routes ----------


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "llm_provider": s.llm_provider, "model": s.claude_model,
            "indexed_chunks": len(rag.get_store().chunks)}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/employees")
def employees() -> list[dict]:
    """Demo 'sign in as' list for the UI. A real deployment would not expose this."""
    with db.connect() as conn:
        rows = conn.execute("SELECT employee_id, name, title, role FROM employees ORDER BY employee_id").fetchall()
    return [dict(r) for r in rows]


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest, employee: dict = Depends(current_employee)) -> ChatResponse:
    thread_id = req.thread_id or str(uuid.uuid4())
    if req.thread_id:
        existing = runtime.graph.get_state(_config(thread_id)).values
        if existing and existing.get("caller_id") != employee["employee_id"]:
            raise HTTPException(403, "This conversation belongs to another employee.")
        if _pending_interrupt(thread_id):
            raise HTTPException(409, "This conversation is waiting for an approval decision first.")
    db.audit("chat_message", {"length": len(req.message)}, thread_id=thread_id, actor=employee["employee_id"])
    return _run(thread_id, fresh_turn(req.message, employee["employee_id"], thread_id))


@app.post("/v1/approvals/{thread_id}", response_model=ChatResponse)
def decide(thread_id: str, req: ApprovalRequest, employee: dict = Depends(current_employee)) -> ChatResponse:
    state = runtime.graph.get_state(_config(thread_id)).values
    if not state:
        raise HTTPException(404, "Unknown conversation")
    if state.get("caller_id") != employee["employee_id"]:
        raise HTTPException(403, "Only the employee who made the request can approve it.")
    if not _pending_interrupt(thread_id):
        raise HTTPException(409, "Nothing is waiting for approval in this conversation.")
    decision = {"approved": req.approved, "comment": req.comment, "approver": employee["employee_id"]}
    return _run(thread_id, Command(resume=decision))


@app.get("/v1/tickets")
def tickets(employee: dict = Depends(current_employee)) -> list[dict]:
    return db.list_tickets(None if employee["role"] == "hr" else employee["employee_id"])


@app.get("/v1/audit")
def audit_log(limit: int = 50, _: dict = Depends(require_hr)) -> list[dict]:
    return db.list_audit_events(limit)


@app.post("/v1/ingest")
def reingest(_: dict = Depends(require_hr)) -> dict:
    store = rag.ingest()
    return {"indexed_chunks": len(store.chunks), "embedder": store.embedder.name}
