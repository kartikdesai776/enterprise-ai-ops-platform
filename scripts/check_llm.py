"""Check that the configured AI provider works: one small structured call through the real client.

    python -m scripts.check_llm
"""

import sys

from app.config import get_settings
from app.llm import LLMError, build_llm
from app.schemas import RouteDecision


def main() -> int:
    s = get_settings()
    model = {"gemini": s.gemini_model, "claude": s.claude_model}.get(s.llm_provider, "-")
    print(f"Provider: {s.llm_provider}   Model: {model}")
    llm = build_llm()
    try:
        decision = llm.structured(
            agent="check",
            system="Classify the employee message. Intents: policy_question, action, general.",
            prompt="What is the hotel limit in London?",
            schema=RouteDecision,
            effort="low",
            context={"message": "What is the hotel limit in London?"},
        )
    except LLMError as e:
        print(f"FAILED: {e.user_message}\n  detail: {str(e)[:300]}")
        return 1
    print(f"OK: intent={decision.intent!r}, search_query={decision.search_query!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
