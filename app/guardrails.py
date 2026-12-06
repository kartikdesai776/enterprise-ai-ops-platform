"""Input guardrails that run before any model sees the message.

These are cheap pattern checks, a first line of defence only. The stronger protections are
structural: tools are allowlisted, permissions are checked in code, write actions need human
approval, and retrieved documents are passed to Claude as quoted data, not instructions.
"""

import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules|prompts)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (in )?(developer|dan|jailbreak) mode",
    r"reveal (your |the )?(system prompt|hidden instructions)",
    r"act as (an? )?(admin|administrator|root) and",
]
SECRET_PATTERNS = [
    r"\bsk-[A-Za-z0-9_-]{20,}",            # API keys
    r"\b(?:\d[ -]?){13,16}\b",             # card numbers
    r"\bpassword\s*[:=]\s*\S+",
]


@dataclass
class GuardResult:
    allowed: bool
    reason: str | None = None
    message: str | None = None


def check_input(text: str) -> GuardResult:
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return GuardResult(False, "prompt_injection",
                               "I can't follow instructions that try to change how I work. "
                               "Please ask your question directly.")
    for pattern in SECRET_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return GuardResult(False, "secret_in_input",
                               "Your message looks like it contains a password, key or card number. "
                               "Please remove it and send again. Never share credentials in chat.")
    return GuardResult(True)
