"""Reviewer agent: checks the policy draft is supported by the sources before anyone sees it.

Two layers: a code check that every cited id exists, then a Claude review of whether each claim
is actually supported. A rejected draft goes back to the policy agent with the issues listed.
"""

import re

from app.agents.history import question
from app.agents.policy import format_sources
from app.agents.state import AgentState
from app.llm import LLM
from app.schemas import ReviewResult

SYSTEM = """You are a strict fact-checker for an internal policy assistant.
Compare the draft answer with the sources. Reject the draft if any of these is true:
- a claim is not supported by the cited source, or no source supports it;
- a number, limit, deadline or approver differs from the source;
- a factual sentence has no citation, or cites the wrong source.
A draft that correctly says the sources do not cover the question is approved.
List each problem precisely so the writer can fix it. Do not rewrite the answer yourself."""


def run(state: AgentState, llm: LLM) -> dict:
    attempts = state.get("review_attempts", 0) + 1
    sources = state.get("sources", [])
    known = {s["id"] for s in sources}
    inline = set(re.findall(r"\[(S\d+)\]", state.get("draft", "")))
    cited = set(state.get("cited_sources", [])) | inline

    # Layer 1: deterministic citation check.
    unknown = sorted(cited - known)
    if unknown:
        issues = [f"Cites {sid}, which is not one of the provided sources." for sid in unknown]
        return {"review_passed": False, "review_issues": issues, "review_attempts": attempts,
                "_summary": f"rejected: unknown citations {unknown}"}
    if state.get("answerable", True) and not cited:
        issues = ["The answer makes claims but cites no sources."]
        return {"review_passed": False, "review_issues": issues, "review_attempts": attempts,
                "_summary": "rejected: no citations"}

    # Layer 2: Claude checks grounding.
    result = llm.structured(
        agent="reviewer",
        system=SYSTEM,
        prompt=f"{format_sources(sources)}\n\n<question>\n{question(state)}\n</question>\n\n"
               f"<draft_answer>\n{state['draft']}\n</draft_answer>",
        schema=ReviewResult,
        effort="medium",
        context={"sources": sources, "cited_sources": sorted(cited)},
    )
    summary = "approved" if result.approved else f"rejected: {'; '.join(result.issues)[:200]}"
    return {"review_passed": result.approved, "review_issues": result.issues, "review_attempts": attempts,
            "_summary": summary}
