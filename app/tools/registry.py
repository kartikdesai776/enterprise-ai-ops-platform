"""Tool registry: every enterprise tool the agents may call, with its schema, risk level and permission check.

Rules enforced here, not by the model:
- Only tools in the registry can run (allowlist).
- Arguments are validated against a Pydantic schema before anything runs.
- Permission checks use the caller's identity from the API, never an id the model chose.
- "write" tools change data. The workflow pauses for a human to approve them first.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app import db
from app.rag.service import get_store


class ToolError(Exception):
    """A tool refused or failed. The message is safe to show the employee."""


@dataclass
class ToolContext:
    caller_id: str
    thread_id: str | None = None


@dataclass
class Tool:
    name: str
    description: str
    kind: Literal["read", "write"]
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, ToolContext], dict[str, Any]]

    def run(self, raw_args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        try:
            args = self.args_model.model_validate(raw_args)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
            raise ToolError(f"Invalid arguments for {self.name}: {problems}") from e
        return self.handler(args, ctx)

    def describe(self) -> str:
        fields = ", ".join(
            f"{name}: {field.annotation.__name__ if hasattr(field.annotation, '__name__') else field.annotation}"
            f" ({field.description})"
            for name, field in self.args_model.model_fields.items()
        )
        return f"- {self.name} [{self.kind}]: {self.description} Arguments: {fields}"


# ---------- argument schemas ----------


class SearchPolicyArgs(BaseModel):
    query: str = Field(min_length=2, description="What to search for in company policies")


class EmployeeProfileArgs(BaseModel):
    employee_id: str = Field(pattern=r"^E\d{3}$", description="Employee id like E100; use the caller's own id for 'my'")


class TicketStatusArgs(BaseModel):
    ticket_id: str = Field(pattern=r"^T-\d{4}$", description="Ticket id like T-1001")


class CreateTicketArgs(BaseModel):
    category: Literal["it", "security", "hr", "finance", "facilities"] = Field(description="Ticket queue")
    priority: Literal["low", "medium", "high"] = Field(description="Urgency")
    title: str = Field(min_length=5, max_length=120, description="Short summary")
    description: str = Field(min_length=10, max_length=4000, description="Full details of the issue")


# ---------- permission helpers ----------


def _caller(ctx: ToolContext) -> dict[str, Any]:
    caller = db.get_employee(ctx.caller_id)
    if caller is None:
        raise ToolError(f"Unknown caller {ctx.caller_id}.")
    return caller


def _can_view_employee(caller: dict[str, Any], target: dict[str, Any]) -> bool:
    return (
        caller["employee_id"] == target["employee_id"]
        or caller["role"] == "hr"
        or target.get("manager_id") == caller["employee_id"]
    )


# ---------- handlers ----------


def search_policy(args: SearchPolicyArgs, ctx: ToolContext) -> dict[str, Any]:
    hits = get_store().search(args.query, top_k=3)
    return {
        "results": [
            {"title": h.chunk.title, "section": h.chunk.section, "file": h.chunk.file, "text": h.chunk.text}
            for h in hits
        ]
    }


def get_employee_profile(args: EmployeeProfileArgs, ctx: ToolContext) -> dict[str, Any]:
    caller = _caller(ctx)
    target = db.get_employee(args.employee_id)
    if target is None:
        raise ToolError(f"No employee with id {args.employee_id}.")
    if not _can_view_employee(caller, target):
        raise ToolError("You can only view your own profile, your direct reports' profiles, "
                        "or any profile if you are in HR.")
    return {"employee": target}


def get_ticket_status(args: TicketStatusArgs, ctx: ToolContext) -> dict[str, Any]:
    caller = _caller(ctx)
    ticket = db.get_ticket(args.ticket_id)
    if ticket is None:
        raise ToolError(f"No ticket with id {args.ticket_id}.")
    requester = db.get_employee(ticket["requester_id"]) or {"employee_id": ticket["requester_id"]}
    if ticket["requester_id"] != caller["employee_id"] and not _can_view_employee(caller, requester):
        raise ToolError("You can only view tickets you raised, or your reports' tickets.")
    return {"ticket": ticket}


def create_support_ticket(args: CreateTicketArgs, ctx: ToolContext) -> dict[str, Any]:
    _caller(ctx)
    ticket = db.create_ticket(args.category, args.priority, args.title, args.description, ctx.caller_id)
    return {"ticket": ticket}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("search_policy", "Search company policies and procedures.", "read", SearchPolicyArgs, search_policy),
        Tool("get_employee_profile", "Look up an employee's profile, role, manager and leave balance.", "read",
             EmployeeProfileArgs, get_employee_profile),
        Tool("get_ticket_status", "Get the status and details of a support ticket.", "read",
             TicketStatusArgs, get_ticket_status),
        Tool("create_support_ticket", "Open a new support ticket in the IT, security, HR, finance or facilities queue.",
             "write", CreateTicketArgs, create_support_ticket),
    ]
}

# Tools the action agent may choose. search_policy is used by the retrieval agent instead.
ACTION_TOOLS = ["get_employee_profile", "get_ticket_status", "create_support_ticket"]


def get_tool(name: str) -> Tool:
    if name not in TOOLS:
        raise ToolError(f"Tool {name!r} is not allowed.")
    return TOOLS[name]
