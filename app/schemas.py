"""Pydantic models shared by the agents, the API and the tools."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Intent = Literal["policy_question", "action", "general"]


# ---------- Structured outputs the agents ask Claude for ----------


class RouteDecision(BaseModel):
    intent: Intent = Field(
        description="policy_question: asks what a company policy or procedure says. "
        "action: asks to do something with a tool (create a ticket, look up a profile or ticket). "
        "general: greetings, small talk or anything else."
    )
    standalone_question: str = Field(
        description="The latest message rewritten so it makes sense without the conversation history."
    )
    search_query: str = Field(description="A short search query for the policy knowledge base.")
    reasoning: str = Field(description="One sentence on why this intent was chosen.")


class PolicyDraft(BaseModel):
    answer: str = Field(
        description="Answer using only the sources. Cite each claim inline like [S1]. "
        "If the sources do not answer the question, say so plainly."
    )
    cited_sources: list[str] = Field(description="Source ids cited, e.g. ['S1', 'S3'].")
    answerable: bool = Field(description="False when the sources do not contain the answer.")


class ActionPlan(BaseModel):
    tool: str = Field(description="Name of the tool to call, or 'none' if no tool fits.")
    arguments_json: str = Field(
        description="Tool arguments as a JSON object string, e.g. '{\"ticket_id\": \"T-1001\"}'."
    )
    explanation: str = Field(description="One sentence telling the employee what will happen.")


class ReviewResult(BaseModel):
    approved: bool = Field(description="True if every claim is supported by the sources and citations are correct.")
    issues: list[str] = Field(description="Specific unsupported claims or citation problems. Empty if approved.")


# ---------- Domain objects ----------


class Citation(BaseModel):
    source_id: str
    title: str
    section: str
    file: str
    snippet: str


class AgentStep(BaseModel):
    agent: str
    summary: str
    duration_ms: int


class PendingApproval(BaseModel):
    tool: str
    arguments: dict[str, Any]
    explanation: str


# ---------- API ----------


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool
    comment: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "awaiting_approval", "blocked"]
    answer: str
    intent: str | None = None
    citations: list[Citation] = []
    steps: list[AgentStep] = []
    pending_approval: PendingApproval | None = None
    tool_result: dict[str, Any] | None = None
