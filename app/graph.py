"""The LangGraph workflow that connects the six agents.

    guard ─▶ router ─┬─ policy_question ─▶ retrieval ─▶ policy ─▶ reviewer ─┬─▶ final
                     │                        │ (no hits)      ▲            │ (rejected, retry)
                     │                        └────────────────┼──▶ final   └──▶ policy
                     ├─ action ─▶ action_plan ─▶ action_execute ─▶ final
                     │                            (pauses for human approval on write tools)
                     └─ general ─▶ final

State is checkpointed to SQLite after every step, so a conversation waiting for approval
survives a server restart.
"""

import sqlite3
import time
from collections.abc import Callable
from functools import partial
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agents import action, final, policy, retrieval, reviewer, router
from app.agents.state import AgentState
from app.config import get_settings
from app.guardrails import check_input
from app.llm import LLM
from app.observability import AGENT_LATENCY, GUARDRAIL_BLOCKS, logger


def traced(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    """Time each agent, log it, and append a step to the visible trace."""

    def node(state: AgentState) -> dict:
        started = time.perf_counter()
        update = fn(state)
        elapsed = time.perf_counter() - started
        AGENT_LATENCY.labels(agent=name).observe(elapsed)
        summary = update.pop("_summary", "")
        logger.info("agent_step", extra={"agent": name, "thread_id": state.get("thread_id"),
                                         "summary": summary, "ms": int(elapsed * 1000)})
        update["steps"] = [*state.get("steps", []), {"agent": name, "summary": summary,
                                                      "duration_ms": int(elapsed * 1000)}]
        return update

    return node


def guard(state: AgentState) -> dict:
    result = check_input(state["message"])
    if result.allowed:
        return {"_summary": "passed"}
    GUARDRAIL_BLOCKS.labels(reason=result.reason).inc()
    return {"status": "blocked", "answer": result.message, "_summary": f"blocked: {result.reason}"}


def after_guard(state: AgentState) -> str:
    return END if state.get("status") == "blocked" else "router"


def after_router(state: AgentState) -> str:
    return {"policy_question": "retrieval", "action": "action_plan"}.get(state.get("intent", ""), "final")


def after_retrieval(state: AgentState) -> str:
    return "policy" if state.get("sources") else "final"


def after_review(state: AgentState) -> str:
    if state.get("review_passed"):
        return "final"
    if state.get("review_attempts", 0) <= get_settings().reviewer_max_retries:
        return "policy"
    return "final"


def build_graph(llm: LLM, checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(AgentState)
    g.add_node("guard", traced("guard", guard))
    g.add_node("router", traced("router", partial(router.run, llm=llm)))
    g.add_node("retrieval", traced("retrieval", retrieval.run))
    g.add_node("policy", traced("policy", partial(policy.run, llm=llm)))
    g.add_node("reviewer", traced("reviewer", partial(reviewer.run, llm=llm)))
    g.add_node("action_plan", traced("action", partial(action.plan, llm=llm)))
    g.add_node("action_execute", traced("action_execute", action.execute))
    g.add_node("final", traced("final", partial(final.run, llm=llm)))

    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, ["router", END])
    g.add_conditional_edges("router", after_router, ["retrieval", "action_plan", "final"])
    g.add_conditional_edges("retrieval", after_retrieval, ["policy", "final"])
    g.add_edge("policy", "reviewer")
    g.add_conditional_edges("reviewer", after_review, ["policy", "final"])
    g.add_edge("action_plan", "action_execute")
    g.add_edge("action_execute", "final")
    g.add_edge("final", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver())


def sqlite_checkpointer() -> SqliteSaver:
    path = get_settings().checkpoint_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def fresh_turn(message: str, caller_id: str, thread_id: str) -> dict[str, Any]:
    """Input for a new message. Clears the previous turn's working fields so they don't leak into this
    one. `history` is deliberately left out: the checkpoint keeps it, which is the conversation memory."""
    return {
        "message": message, "caller_id": caller_id, "thread_id": thread_id,
        "intent": "", "question": "", "search_query": "",
        "sources": [], "draft": "", "cited_sources": [], "answerable": True,
        "review_issues": [], "review_attempts": 0, "review_passed": False,
        "plan": None, "tool_result": None, "tool_error": None, "approval": None,
        "answer": "", "status": "", "steps": [],
    }
