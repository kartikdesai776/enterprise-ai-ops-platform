"""MCP server exposing the enterprise tools to any MCP client (Claude Desktop, Claude Code, other agents).

It reuses the same registry as the web app, so permission checks and validation are identical.
The caller identity comes from the MCP_CALLER_ID environment variable set by whoever launches
the server, never from the model's arguments.

Run:  python -m mcp_server.server
"""

import os
from typing import Any

from mcp.server.mcpserver import MCPServer

from app import db
from app.tools.registry import ToolContext, ToolError, get_tool

mcp = MCPServer("enterprise-ops-tools", instructions="Acme Corp policy search and support-ticket tools.")


def _run(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    ctx = ToolContext(caller_id=os.environ.get("MCP_CALLER_ID", "E100"))
    tool = get_tool(tool_name)
    try:
        result = tool.run(args, ctx)
    except ToolError as e:
        db.audit("mcp_tool_denied", {"tool": tool_name, "args": args, "error": str(e)}, actor=ctx.caller_id)
        return {"error": str(e)}
    db.audit("mcp_tool_called", {"tool": tool_name, "args": args}, actor=ctx.caller_id)
    return result


@mcp.tool()
def search_policy(query: str) -> dict[str, Any]:
    """Search Acme Corp policies and procedures. Returns the most relevant sections."""
    return _run("search_policy", {"query": query})


@mcp.tool()
def get_employee_profile(employee_id: str) -> dict[str, Any]:
    """Look up an employee profile (role, manager, leave balance). Ids look like E100."""
    return _run("get_employee_profile", {"employee_id": employee_id})


@mcp.tool()
def get_ticket_status(ticket_id: str) -> dict[str, Any]:
    """Get the status of a support ticket. Ids look like T-1001."""
    return _run("get_ticket_status", {"ticket_id": ticket_id})


@mcp.tool()
def create_support_ticket(category: str, priority: str, title: str, description: str) -> dict[str, Any]:
    """Open a support ticket. category: it|security|hr|finance|facilities. priority: low|medium|high.
    This creates a real record; MCP clients should ask the user to confirm before calling it."""
    return _run(
        "create_support_ticket",
        {"category": category, "priority": priority, "title": title, "description": description},
    )


if __name__ == "__main__":
    db.init_db()
    mcp.run()  # stdio transport
