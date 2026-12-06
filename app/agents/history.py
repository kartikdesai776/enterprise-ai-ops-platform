"""Helpers for conversation memory."""

from app.agents.state import MAX_HISTORY, AgentState, Turn


def question(state: AgentState) -> str:
    """The standalone question for this turn (falls back to the raw message)."""
    return state.get("question") or state["message"]


def format_history(state: AgentState, max_chars: int = 600) -> str:
    """Recent turns as a <conversation_history> block, or "" for a new conversation."""
    turns = state.get("history") or []
    if not turns:
        return ""
    lines = []
    for t in turns[-MAX_HISTORY:]:
        text = t["content"] if len(t["content"]) <= max_chars else t["content"][:max_chars] + "…"
        lines.append(f"{t['role']}: {text}")
    return "<conversation_history>\n" + "\n".join(lines) + "\n</conversation_history>\n\n"


def append_turn(state: AgentState, answer: str) -> list[Turn]:
    turns: list[Turn] = [*(state.get("history") or []),
                         {"role": "user", "content": state["message"]},
                         {"role": "assistant", "content": answer}]
    return turns[-MAX_HISTORY:]
