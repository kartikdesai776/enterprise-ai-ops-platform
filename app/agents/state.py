"""The shared state that flows through the LangGraph workflow."""

from typing import Any, TypedDict


class Source(TypedDict):
    id: str        # "S1", "S2"... as shown to the model
    title: str
    section: str
    file: str
    text: str


class Turn(TypedDict):
    role: str      # "user" | "assistant"
    content: str


# How many past messages (user + assistant) the agents see. Older turns are dropped.
MAX_HISTORY = 8


class AgentState(TypedDict, total=False):
    # input
    message: str
    caller_id: str
    thread_id: str
    # conversation memory: survives between turns (fresh_turn never resets it)
    history: list[Turn]
    # router
    intent: str
    question: str        # the message rewritten to stand alone ("what about Tokyo?" -> full question)
    search_query: str
    # retrieval + policy + reviewer
    sources: list[Source]
    draft: str
    cited_sources: list[str]
    answerable: bool
    review_issues: list[str]
    review_attempts: int
    review_passed: bool
    # action
    plan: dict[str, Any] | None
    tool_result: dict[str, Any] | None
    tool_error: str | None
    approval: dict[str, Any] | None
    # output
    answer: str
    status: str          # completed | blocked
    steps: list[dict[str, Any]]
