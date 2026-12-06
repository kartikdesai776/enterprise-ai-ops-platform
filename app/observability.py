"""Structured JSON logs and Prometheus metrics.

Logs go to stdout as one JSON object per line, ready for any log pipeline. Email addresses and
phone numbers are masked before anything is logged.
"""

import json
import logging
import re
import sys
from datetime import UTC, datetime

from prometheus_client import Counter, Histogram

REQUESTS = Counter("chat_requests_total", "Chat requests by final status", ["status"])
AGENT_LATENCY = Histogram("agent_step_seconds", "Time spent in each agent", ["agent"])
LLM_LATENCY = Histogram("llm_call_seconds", "Claude API call latency", ["agent"])
LLM_TOKENS = Counter("llm_tokens_total", "Tokens used by agent", ["agent", "kind"])
TOOL_CALLS = Counter("tool_calls_total", "Tool calls by outcome", ["tool", "outcome"])
GUARDRAIL_BLOCKS = Counter("guardrail_blocks_total", "Requests blocked by guardrails", ["reason"])

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# International numbers (+91 98765 43210, +1 (415) 555-0100) and bare 10-digit numbers.
# Deliberately does not match ISO dates or times.
_PHONE = re.compile(r"\+\d{1,3}[\s-]?\(?\d{2,5}\)?[\s-]?\d{3,5}[\s-]?\d{3,5}|\b\d{10}\b")
_STANDARD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


def redact(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return redact(json.dumps(payload, default=str))


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("ops")
    root.handlers = [handler]
    root.setLevel(level)
    root.propagate = False


logger = logging.getLogger("ops")
