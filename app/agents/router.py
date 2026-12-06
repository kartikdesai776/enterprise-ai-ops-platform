"""Router agent: decides whether the message is a policy question, a tool action, or general chat,
and rewrites follow-ups ("what about Tokyo?") into a standalone question using the conversation history."""

from app.agents.history import format_history
from app.agents.state import AgentState
from app.llm import LLM
from app.schemas import RouteDecision

SYSTEM = """You are the routing step of Acme Corp's internal employee assistant.
Classify the employee's latest message into exactly one intent:
- policy_question: they want to know what a company policy, rule, allowance or procedure says.
- action: they want something done or looked up in a business system: open a support ticket, \
report a lost device, check a ticket's status, or look up an employee profile or leave balance.
- general: greetings, thanks, questions about what you can do, or anything unrelated.
If a message both asks about a policy and asks for an action, choose action.

Then rewrite the latest message as a standalone question that makes sense without the conversation \
history: resolve words like "that", "it", "there", "what about X" from earlier turns, and keep every \
detail the employee gave. If the message already stands alone, repeat it unchanged.
Finally write a short keyword search query for the policy knowledge base."""


def run(state: AgentState, llm: LLM) -> dict:
    prompt = f"{format_history(state)}<latest_message>\n{state['message']}\n</latest_message>"
    decision = llm.structured(
        agent="router",
        system=SYSTEM,
        prompt=prompt,
        schema=RouteDecision,
        effort="low",
        context={"message": state["message"], "history": state.get("history") or []},
    )
    standalone = decision.standalone_question.strip() or state["message"]
    summary = f"intent={decision.intent} ({decision.reasoning})"
    if standalone != state["message"]:
        summary += f" | rewritten: {standalone!r}"
    return {
        "intent": decision.intent,
        "question": standalone,
        "search_query": decision.search_query or standalone,
        "_summary": summary,
    }
