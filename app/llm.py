"""LLM access for the agents.

Two real providers, picked with LLM_PROVIDER:
- GeminiLLM: Google Gemini (a free-tier key from Google AI Studio works).
- ClaudeLLM: the Anthropic Messages API.
Structured steps (routing, drafting, planning, review) use each provider's structured output, so
each agent gets a validated Pydantic object instead of free text it would have to parse.
Provider errors are translated into the LLMError types below, so the rest of the app doesn't
care which provider is in use.

FakeLLM is a deterministic, rule-based stand-in. The tests use it, and it lets you click through
the UI with LLM_PROVIDER=fake before you have an API key. Its answers are crude on purpose.
"""

import json
import re
import time
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from app.config import get_settings
from app.observability import LLM_LATENCY, LLM_TOKENS, logger
from app.schemas import ActionPlan, PolicyDraft, ReviewResult, RouteDecision

T = TypeVar("T", bound=BaseModel)


# ---------- provider-neutral errors (the API maps these to HTTP responses) ----------


class LLMError(Exception):
    """Base class. `user_message` is safe to show; `status` is the HTTP status the API returns."""

    status = 502
    user_message = "The AI service returned an error. Try again shortly."

    def __init__(self, detail: str = "", user_message: str | None = None):
        super().__init__(detail or self.user_message)
        if user_message:
            self.user_message = user_message


class LLMRefusal(LLMError):
    """The model declined the request on safety grounds."""

    status = 200
    user_message = "I can't help with that request. Please contact the relevant team directly."


class LLMNotConfigured(LLMError):
    status = 503
    user_message = ("No AI provider key is configured. Set GEMINI_API_KEY (with LLM_PROVIDER=gemini) or "
                    "ANTHROPIC_API_KEY (with LLM_PROVIDER=claude) in .env, or use LLM_PROVIDER=fake.")


class LLMAuthError(LLMError):
    status = 503
    user_message = "The AI provider rejected the API key. Check the key in .env."


class LLMRateLimited(LLMError):
    status = 429
    user_message = "The AI provider's rate limit was reached. Wait a minute and try again."


class LLMUnavailable(LLMError):
    status = 503
    user_message = "Could not reach the AI provider. Check your internet connection and try again."


class LLM(Protocol):
    def structured(self, *, agent: str, system: str, prompt: str, schema: type[T], effort: str = "medium",
                   context: dict[str, Any] | None = None) -> T: ...

    def text(self, *, agent: str, system: str, prompt: str, effort: str = "medium",
             context: dict[str, Any] | None = None) -> str: ...


# ======================================================================
# Claude
# ======================================================================


# If the model declines a request on safety grounds, the API retries it on a suitable fallback
# model inside the same call instead of just stopping. Only a refusal from the whole chain
# reaches us as stop_reason == "refusal".
FALLBACKS: dict[str, Any] = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


class ClaudeLLM:
    def __init__(self, model: str):
        import anthropic

        self._anthropic = anthropic
        # Credentials come from ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self.client = anthropic.Anthropic()
        self.model = model

    def _call(self, method: Any, **kwargs: Any) -> Any:
        anthropic = self._anthropic
        try:
            return method(**kwargs)
        except TypeError as e:
            # The SDK raises TypeError before sending anything when it finds no credentials.
            if "authentication method" in str(e):
                raise LLMNotConfigured(str(e)) from None
            raise
        except anthropic.AuthenticationError as e:
            raise LLMAuthError(str(e)) from None
        except anthropic.RateLimitError as e:
            raise LLMRateLimited(str(e)) from None
        except anthropic.APIConnectionError as e:
            raise LLMUnavailable(str(e)) from None
        except anthropic.APIStatusError as e:
            logger.error("llm_api_error", extra={"provider": "claude", "status": e.status_code, "error": e.message})
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from None

    def _record(self, agent: str, response: Any, started: float) -> None:
        LLM_LATENCY.labels(agent=agent).observe(time.perf_counter() - started)
        usage = response.usage
        LLM_TOKENS.labels(agent=agent, kind="input").inc(usage.input_tokens)
        LLM_TOKENS.labels(agent=agent, kind="output").inc(usage.output_tokens)
        logger.info("llm_call", extra={"agent": agent, "model": response.model,
                                       "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                                       "request_id": getattr(response, "_request_id", None)})
        if response.stop_reason == "refusal":
            raise LLMRefusal(f"{agent}: the model declined this request")
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"{agent}: response was cut off at max_tokens")

    def structured(self, *, agent: str, system: str, prompt: str, schema: type[T], effort: str = "medium",
                   context: dict[str, Any] | None = None) -> T:
        started = time.perf_counter()
        response = self._call(
            self.client.beta.messages.parse,
            model=self.model,
            max_tokens=16000,
            system=system,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            **FALLBACKS,
        )
        self._record(agent, response, started)
        return response.parsed_output

    def text(self, *, agent: str, system: str, prompt: str, effort: str = "medium",
             context: dict[str, Any] | None = None) -> str:
        started = time.perf_counter()
        response = self._call(
            self.client.beta.messages.create,
            model=self.model,
            max_tokens=16000,
            system=system,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
            **FALLBACKS,
        )
        self._record(agent, response, started)
        return "".join(b.text for b in response.content if b.type == "text").strip()


# ======================================================================
# Gemini (Google AI Studio free tier works)
# ======================================================================


class GeminiLLM:
    """Google Gemini via the google-genai SDK, using its JSON-schema structured output.

    The key is read from GEMINI_API_KEY (or GOOGLE_API_KEY). Free-tier keys have low per-minute
    limits, and each question makes 3-4 calls, so wait a little between questions if you see 429s.
    """

    def __init__(self, model: str):
        from google import genai
        from google.genai import errors, types

        self._genai, self._errors, self._types = genai, errors, types
        self.model = model
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            types = self._types
            http_options = types.HttpOptions(
                timeout=45_000,  # milliseconds; fail instead of hanging on a stuck call
                # Free-tier keys hit per-minute limits often; retry those once with backoff.
                retry_options=types.HttpRetryOptions(attempts=2, initial_delay=2.0, max_delay=10.0,
                                                     http_status_codes=[429, 500, 503, 504]),
            )
            try:
                self._client = self._genai.Client(http_options=http_options)
            except ValueError as e:  # raised when no API key is set
                raise LLMNotConfigured(str(e)) from None
        return self._client

    # Gemini 3+ models think at a high level by default, which makes simple steps like routing slow.
    # Map each agent's effort to a thinking level. (Gemini 2.x uses a token budget instead; leave it default.)
    THINKING_LEVEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}

    def _generate(self, agent: str, system: str, prompt: str, schema: type[BaseModel] | None,
                  effort: str = "medium") -> Any:
        types, errors = self._types, self._errors
        config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=8192)
        if not self.model.startswith("gemini-2"):
            config.thinking_config = types.ThinkingConfig(thinking_level=self.THINKING_LEVEL.get(effort, "MEDIUM"))
        if schema is not None:
            config.response_mime_type = "application/json"
            config.response_schema = schema

        started = time.perf_counter()
        try:
            response = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
        except errors.ClientError as e:
            if e.code == 429:
                raise LLMRateLimited(str(e)) from None
            if e.code in (401, 403) or "API_KEY_INVALID" in str(e) or "API key not valid" in str(e):
                raise LLMAuthError(str(e)) from None
            logger.error("llm_api_error", extra={"provider": "gemini", "status": e.code, "error": str(e)[:500]})
            raise LLMError(f"Gemini error {e.code}: {e}") from None
        except errors.ServerError as e:
            raise LLMUnavailable(str(e)) from None
        except errors.APIError as e:
            raise LLMError(str(e)) from None
        except (OSError, ConnectionError) as e:
            raise LLMUnavailable(str(e)) from None

        LLM_LATENCY.labels(agent=agent).observe(time.perf_counter() - started)
        usage = response.usage_metadata
        if usage is not None:
            LLM_TOKENS.labels(agent=agent, kind="input").inc(usage.prompt_token_count or 0)
            LLM_TOKENS.labels(agent=agent, kind="output").inc(usage.candidates_token_count or 0)
        logger.info("llm_call", extra={"agent": agent, "model": self.model, "effort": effort,
                                       "seconds": round(time.perf_counter() - started, 2),
                                       "input_tokens": getattr(usage, "prompt_token_count", None),
                                       "output_tokens": getattr(usage, "candidates_token_count", None),
                                       "thinking_tokens": getattr(usage, "thoughts_token_count", None)})

        if response.prompt_feedback and response.prompt_feedback.block_reason:
            raise LLMRefusal(f"{agent}: prompt blocked ({response.prompt_feedback.block_reason})")
        finish = response.candidates[0].finish_reason if response.candidates else None
        finish_name = getattr(finish, "name", str(finish))
        if finish_name in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"):
            raise LLMRefusal(f"{agent}: response blocked ({finish_name})")
        if finish_name == "MAX_TOKENS":
            raise LLMError(f"{agent}: response was cut off at max_output_tokens")
        return response

    def structured(self, *, agent: str, system: str, prompt: str, schema: type[T], effort: str = "medium",
                   context: dict[str, Any] | None = None) -> T:
        response = self._generate(agent, system, prompt, schema, effort)
        parsed = response.parsed
        if isinstance(parsed, schema):
            return parsed
        try:  # fall back to validating the raw JSON text
            return schema.model_validate_json(response.text or "")
        except ValueError as e:
            raise LLMError(f"{agent}: Gemini returned JSON that doesn't match {schema.__name__}: {e}") from None

    def text(self, *, agent: str, system: str, prompt: str, effort: str = "medium",
             context: dict[str, Any] | None = None) -> str:
        return (self._generate(agent, system, prompt, None, effort).text or "").strip()


# ======================================================================
# Fake (offline, deterministic)
# ======================================================================

ACTION_WORDS = re.compile(
    r"\b(create|open|raise|file|log|submit)\b.*\bticket\b|\bticket\b.*\b(for|about)\b|\bT-\d{4}\b|"
    r"\bprofile\b|\bleave balance\b|\bmy manager\b|\b(lost|stolen)\b.*\b(laptop|phone|device)\b",
    re.IGNORECASE,
)
FOLLOW_UP = re.compile(r"^\s*(what|how) about\b|^\s*and\b|\b(that|it|there|those)\b", re.IGNORECASE)
POLICY_WORDS = re.compile(
    r"\b(policy|policies|procedure|allowed|allowance|limit|reimburs\w*|expense|leave|vacation|sick|parental|"
    r"exception|travel|hotel|flight|remote|hybrid|abroad|password|mfa|vpn|software|meal|how|what|can i|do i)\b",
    re.IGNORECASE,
)


class FakeLLM:
    def structured(self, *, agent: str, system: str, prompt: str, schema: type[T], effort: str = "medium",
                   context: dict[str, Any] | None = None) -> T:
        ctx = context or {}
        if schema is RouteDecision:
            return self._route(ctx["message"], ctx.get("history") or [])  # type: ignore[return-value]
        if schema is PolicyDraft:
            return self._draft(ctx.get("sources", []))  # type: ignore[return-value]
        if schema is ReviewResult:
            return self._review(ctx)  # type: ignore[return-value]
        if schema is ActionPlan:
            return self._plan(ctx["message"], ctx["caller_id"])  # type: ignore[return-value]
        raise NotImplementedError(schema.__name__)

    def text(self, *, agent: str, system: str, prompt: str, effort: str = "medium",
             context: dict[str, Any] | None = None) -> str:
        ctx = context or {}
        if ctx.get("draft"):
            return ctx["draft"]
        if ctx.get("tool_result") is not None:
            return f"Done. Result: {json.dumps(ctx['tool_result'], default=str)}"
        return ("Hi! I can answer questions about Acme Corp policies (travel, leave, security, IT, remote work) "
                "and help with support tickets and employee profiles.")

    @staticmethod
    def _route(message: str, history: list[dict[str, str]]) -> RouteDecision:
        standalone = message
        last_user = next((t["content"] for t in reversed(history) if t["role"] == "user"), None)
        if last_user and FOLLOW_UP.search(message):
            standalone = f"{last_user} {message}"
        if ACTION_WORDS.search(standalone):
            intent = "action"
        elif POLICY_WORDS.search(standalone):
            intent = "policy_question"
        else:
            intent = "general"
        return RouteDecision(intent=intent, standalone_question=standalone, search_query=standalone,
                             reasoning="keyword rules (fake LLM)")

    @staticmethod
    def _draft(sources: list[dict[str, str]]) -> PolicyDraft:
        if not sources:
            return PolicyDraft(answer="I couldn't find this in the company policies.",
                               cited_sources=[], answerable=False)
        top = sources[0]
        sentences = re.split(r"(?<=[.!?])\s+", top["text"].replace("\n", " "))
        return PolicyDraft(answer=" ".join(sentences[:2]) + f" [{top['id']}]",
                           cited_sources=[top["id"]], answerable=True)

    @staticmethod
    def _review(ctx: dict[str, Any]) -> ReviewResult:
        known = {s["id"] for s in ctx.get("sources", [])}
        bad = [c for c in ctx.get("cited_sources", []) if c not in known]
        return ReviewResult(approved=not bad, issues=[f"Unknown source {c}" for c in bad])

    @staticmethod
    def _plan(message: str, caller_id: str) -> ActionPlan:
        if m := re.search(r"\bT-\d{4}\b", message):
            return ActionPlan(tool="get_ticket_status", arguments_json=json.dumps({"ticket_id": m.group(0)}),
                              explanation=f"Looking up ticket {m.group(0)}.")
        if re.search(r"profile|leave balance|my manager", message, re.IGNORECASE):
            emp = re.search(r"\bE\d{3}\b", message)
            employee_id = emp.group(0) if emp else caller_id
            return ActionPlan(tool="get_employee_profile", arguments_json=json.dumps({"employee_id": employee_id}),
                              explanation=f"Looking up the profile for {employee_id}.")
        lower = message.lower()
        category = ("security" if "security" in lower else "hr" if "hr" in lower or "payroll" in lower
                    else "facilities" if "desk" in lower or "office" in lower else "it")
        priority = "high" if re.search(r"lost|stolen|urgent|outage|down", lower) else "medium"
        args = {"category": category, "priority": priority, "title": message[:80].strip(), "description": message}
        return ActionPlan(tool="create_support_ticket", arguments_json=json.dumps(args),
                          explanation=f"I'll open a {priority}-priority {category} ticket for you.")


def build_llm() -> LLM:
    s = get_settings()
    if s.llm_provider == "fake":
        return FakeLLM()
    if s.llm_provider == "claude":
        return ClaudeLLM(s.claude_model)
    if s.llm_provider == "gemini":
        return GeminiLLM(s.gemini_model)
    raise ValueError(f"Unknown LLM provider: {s.llm_provider!r} (use gemini, claude or fake)")
