import pytest

from app.tools.registry import ToolContext, ToolError, get_tool


def run(tool, args, caller="E100"):
    return get_tool(tool).run(args, ToolContext(caller_id=caller))


def test_unknown_tool_is_refused():
    with pytest.raises(ToolError, match="not allowed"):
        get_tool("delete_database")


def test_employee_can_view_own_profile():
    assert run("get_employee_profile", {"employee_id": "E100"})["employee"]["name"] == "Priya Shah"


def test_employee_cannot_view_a_peer():
    with pytest.raises(ToolError, match="only view"):
        run("get_employee_profile", {"employee_id": "E101"}, caller="E100")


def test_manager_can_view_direct_report():
    assert run("get_employee_profile", {"employee_id": "E100"}, caller="E200")["employee"]["employee_id"] == "E100"


def test_hr_can_view_anyone():
    assert run("get_employee_profile", {"employee_id": "E201"}, caller="E300")["employee"]["name"] == "Kenji Tanaka"


def test_ticket_visibility():
    assert run("get_ticket_status", {"ticket_id": "T-1001"}, caller="E100")["ticket"]["status"] == "in_progress"
    with pytest.raises(ToolError):
        run("get_ticket_status", {"ticket_id": "T-1001"}, caller="E101")


def test_invalid_arguments_are_rejected():
    with pytest.raises(ToolError, match="Invalid arguments"):
        run("create_support_ticket",
            {"category": "pizza", "priority": "low", "title": "hello there", "description": "x"})


def test_create_ticket_uses_caller_identity():
    ticket = run("create_support_ticket", {"category": "it", "priority": "high", "title": "Laptop stolen",
                                           "description": "Stolen at the airport this morning."}, caller="E101")
    assert ticket["ticket"]["requester_id"] == "E101"
    assert ticket["ticket"]["ticket_id"] == "T-1003"
