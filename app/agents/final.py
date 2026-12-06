"""Final agent: writes the reply the employee sees, and saves the exchange to conversation memory."""

import json

from app.agents.history import append_turn, format_history, question
from app.agents.state import AgentState
from app.llm import LLM

SYSTEM = """You are Acme Corp's internal employee assistant, writing the final reply to an employee.
Be brief, friendly and specific. Use plain sentences, no headings.
You can help with: questions about company policies (travel and expenses, leave, security exceptions, \
IT and devices, remote work), opening support tickets, checking ticket status, and looking up employee profiles.
Only state facts that appear in the material given to you or in the conversation history."""


def _done(state: AgentState, answer: str, summary: str) -> dict:
    return {"answer": answer, "status": "completed", "history": append_turn(state, answer), "_summary": summary}


def run(state: AgentState, llm: LLM) -> dict:
    intent = state.get("intent")

    if intent == "policy_question":
        if not state.get("sources"):
            answer = ("I couldn't find anything about that in the company policies I have access to. "
                      "Try rephrasing, or ask the People team or IT directly.")
        else:
            answer = state.get("draft", "")
            if not state.get("review_passed", False):
                answer += ("\n\nNote: an automatic check could not fully verify this answer against the "
                           "policy text. Please confirm with the policy owner before relying on it.")
        return _done(state, answer, "returned reviewed policy answer")

    if intent == "action":
        plan = state.get("plan") or {}
        if state.get("tool_error"):
            material = f"The request could not be completed: {state['tool_error']}"
        else:
            material = (f"Tool {plan.get('tool')} ran successfully. Result:\n"
                        f"{json.dumps(state.get('tool_result'), indent=1, default=str)}")
        answer = llm.text(
            agent="final",
            system=SYSTEM,
            prompt=f"<employee_request>\n{question(state)}\n</employee_request>\n\n<outcome>\n{material}\n</outcome>\n\n"
                   "Tell the employee what happened. Include ids (ticket numbers) and the key details.",
            effort="low",
            context={"tool_result": state.get("tool_result"), "draft": state.get("tool_error")},
        )
        return _done(state, answer, "summarised tool outcome")

    answer = llm.text(
        agent="final",
        system=SYSTEM,
        prompt=f"{format_history(state)}<employee_message>\n{state['message']}\n</employee_message>",
        effort="low",
        context={},
    )
    return _done(state, answer, "general reply")
