"""Action agent: picks an enterprise tool and its arguments, then runs it.

Planning and execution are separate graph nodes on purpose. A write tool pauses the graph with
LangGraph's interrupt() until a human approves, and when the graph resumes it re-runs the node
that paused. Keeping the LLM call in the planning node means the plan the human approved is
exactly the plan that runs. The model is never asked again after approval.
"""

import json

from langgraph.types import interrupt

from app import db
from app.agents.history import question
from app.agents.state import AgentState
from app.llm import LLM
from app.observability import TOOL_CALLS
from app.schemas import ActionPlan
from app.tools.registry import ACTION_TOOLS, ToolContext, ToolError, get_tool

SYSTEM_TEMPLATE = """You are the action step of Acme Corp's internal employee assistant.
Choose one tool and its arguments to fulfil the employee's request.

Available tools:
{tools}

Rules:
- The employee's own id is {caller_id}. Use it when they say "my" or "me".
- Only use ids that appear in the message or the employee's own id. Never invent ticket or employee ids.
- For a new ticket, write a clear title and a description that keeps every detail the employee gave.
- Lost or stolen devices, security incidents and outages are priority "high".
- Lost or stolen devices go in category "it" (IT locks and wipes them). Security exception requests go in "security".
- If no tool fits, use tool "none" and explain what the employee can do instead.
- arguments_json must be a JSON object with exactly the tool's arguments."""


def plan(state: AgentState, llm: LLM) -> dict:
    tools = "\n".join(get_tool(name).describe() for name in ACTION_TOOLS)
    result = llm.structured(
        agent="action",
        system=SYSTEM_TEMPLATE.format(tools=tools, caller_id=state["caller_id"]),
        prompt=f"<employee_request>\n{question(state)}\n</employee_request>",
        schema=ActionPlan,
        effort="low",
        context={"message": question(state), "caller_id": state["caller_id"]},
    )
    if result.tool == "none":
        return {"plan": None, "tool_error": result.explanation, "_summary": "no suitable tool"}
    if result.tool not in ACTION_TOOLS:
        return {"plan": None, "tool_error": f"The assistant chose a tool that isn't allowed ({result.tool}).",
                "_summary": f"blocked tool {result.tool!r}"}
    try:
        args = json.loads(result.arguments_json or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return {"plan": None, "tool_error": "The assistant produced invalid tool arguments.",
                "_summary": "invalid arguments"}
    tool = get_tool(result.tool)
    return {
        "plan": {"tool": tool.name, "kind": tool.kind, "arguments": args, "explanation": result.explanation},
        "tool_error": None,
        "_summary": f"{tool.name} ({tool.kind}) {json.dumps(args)[:160]}",
    }


def execute(state: AgentState) -> dict:
    step_plan = state.get("plan")
    if not step_plan:
        return {"tool_result": None, "_summary": "nothing to run"}

    tool = get_tool(step_plan["tool"])
    ctx = ToolContext(caller_id=state["caller_id"], thread_id=state.get("thread_id"))

    # Validate before asking a human to approve something that would fail anyway.
    try:
        tool.args_model.model_validate(step_plan["arguments"])
    except Exception as e:  # noqa: BLE001
        TOOL_CALLS.labels(tool=tool.name, outcome="invalid").inc()
        return {"tool_result": None, "tool_error": f"Invalid arguments: {e}", "_summary": "invalid arguments"}

    approval = None
    if tool.kind == "write":
        db.audit("approval_requested", step_plan, thread_id=state.get("thread_id"), actor=state["caller_id"])
        # Pauses the graph here. The API returns status=awaiting_approval; POST /v1/approvals/{thread_id}
        # resumes it with {"approved": bool, "comment": str}.
        approval = interrupt({"tool": tool.name, "arguments": step_plan["arguments"],
                              "explanation": step_plan["explanation"]})
        db.audit("approval_decided", {"tool": tool.name, **approval}, thread_id=state.get("thread_id"),
                 actor=state["caller_id"])
        if not approval.get("approved"):
            TOOL_CALLS.labels(tool=tool.name, outcome="rejected").inc()
            return {"approval": approval, "tool_result": None,
                    "tool_error": "You cancelled this action, so nothing was changed.",
                    "_summary": "rejected by approver"}

    try:
        result = tool.run(step_plan["arguments"], ctx)
    except ToolError as e:
        TOOL_CALLS.labels(tool=tool.name, outcome="denied").inc()
        db.audit("tool_denied", {"tool": tool.name, "error": str(e)}, thread_id=state.get("thread_id"),
                 actor=state["caller_id"])
        return {"approval": approval, "tool_result": None, "tool_error": str(e), "_summary": f"denied: {e}"}

    TOOL_CALLS.labels(tool=tool.name, outcome="ok").inc()
    db.audit("tool_executed", {"tool": tool.name, "arguments": step_plan["arguments"]},
             thread_id=state.get("thread_id"), actor=state["caller_id"])
    return {"approval": approval, "tool_result": result, "tool_error": None, "_summary": f"{tool.name} succeeded"}
