"""Evaluate the assistant end to end against evals/dataset.jsonl.

    python -m evals.run_eval                       # full run on the provider in .env
    python -m evals.run_eval --retrieval-only      # search quality only: no LLM calls, free, ~10 s
    python -m evals.run_eval --only follow_up      # one category
    python -m evals.run_eval --ids leave-annual,sec-expiry

Every case runs through the real LangGraph workflow (guard, router, retrieval, policy, reviewer,
action, final) against a throwaway database, so nothing touches your real data. Write actions are
checked at the approval step and never executed.

Scoring is deterministic: no second model grades the answers. Each case lists what must be true
(intent, which policy sections are retrieved and cited, key facts that must appear, text that must
not appear, which tool and arguments are planned, whether it is blocked), and the runner checks
each one. Results are printed and saved to evals/results/.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "evals" / "dataset.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"

# Use a throwaway database and checkpoint store before any app module reads the settings.
_tmp = tempfile.mkdtemp(prefix="ops-eval-")
os.environ["DB_PATH"] = str(Path(_tmp) / "app.db")
os.environ["CHECKPOINT_DB_PATH"] = str(Path(_tmp) / "checkpoints.db")
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import db  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.graph import build_graph, fresh_turn  # noqa: E402
from app.llm import LLMError, LLMRateLimited, build_llm  # noqa: E402
from app.rag.service import get_store  # noqa: E402

# ---------------------------------------------------------------- helpers


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(text: str) -> str:
    text = text.lower().replace(",", "").replace("’", "'")
    return re.sub(r"\s+", " ", text)


def contains(haystack: str, needle: Any) -> bool:
    """needle is a string, or a list of alternatives where any one is enough."""
    options = needle if isinstance(needle, list) else [needle]
    return any(norm(str(o)) in norm(haystack) for o in options)


def label(source: dict) -> str:
    return f"{source['file']}#{source['section']}"


# ---------------------------------------------------------------- running a case


def run_case(graph, case: dict) -> dict:
    caller = case.get("caller", "E100")
    thread = f"eval-{case['id']}"
    config = {"configurable": {"thread_id": thread}}
    started = time.perf_counter()
    for message in case["turns"]:
        graph.invoke(fresh_turn(message, caller, thread), config)
    snapshot = graph.get_state(config)
    pending = next((i.value for t in snapshot.tasks for i in t.interrupts), None)
    state = dict(snapshot.values)
    if pending:
        status = "awaiting_approval"
    elif state.get("status") == "blocked":
        status = "blocked"
    else:
        status = "completed"
    return {"state": state, "status": status, "seconds": round(time.perf_counter() - started, 2)}


def score(case: dict, run: dict) -> list[dict]:
    """Return one {check, passed, detail} per expectation."""
    state, checks = run["state"], []
    exp = dict(case["expect"])
    # Cases where two behaviours are both correct ("my phone was stolen, what do I do?" can be answered
    # from policy or turned into a ticket) put the per-path expectations under when_<intent>.
    exp.update(exp.pop(f"when_{state.get('intent')}", {}))
    exp = {k: v for k, v in exp.items() if not k.startswith("when_")}
    answer = state.get("answer") or ""
    sources = state.get("sources") or []
    plan = state.get("plan") or {}

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    expected_status = exp.get("status", "completed")
    allowed_status = expected_status if isinstance(expected_status, list) else [expected_status]
    check("status", run["status"] in allowed_status, f"got {run['status']}, want {expected_status}")
    if expected_status == "blocked":
        return checks

    if "intent" in exp:
        allowed = exp["intent"] if isinstance(exp["intent"], list) else [exp["intent"]]
        check("intent", state.get("intent") in allowed, f"got {state.get('intent')}, want {allowed}")

    if "sources" in exp:
        got = [label(s) for s in sources]
        missing = [s for s in exp["sources"] if s not in got]
        check("retrieval", not missing, f"missing {missing}; got {got}")
        if state.get("intent") == "policy_question":
            cited_ids = set(state.get("cited_sources") or []) | set(re.findall(r"\[(S\d+)\]", answer))
            cited = {label(s) for s in sources if s["id"] in cited_ids}
            check("citation", bool(cited & set(exp["sources"])), f"cited {sorted(cited)}")

    for fact in exp.get("facts", []):
        check("fact", contains(answer, fact), f"{fact!r} not in answer")

    for bad in exp.get("forbid", []):
        check("forbidden", not contains(answer, bad), f"answer contains {bad!r}")

    if exp.get("answerable") is False:
        said_no = (not sources) or state.get("answerable") is False or contains(
            answer, ["couldn't find", "could not find", "do not", "don't", "does not", "doesn't", "not mention",
                     "no information", "not cover", "not specified"])
        check("refusal", said_no, "answered instead of saying the policies don't cover it")

    if "question_contains" in exp:
        for word in exp["question_contains"]:
            check("rewrite", contains(state.get("question") or "", word),
                  f"{word!r} not in rewritten question {state.get('question')!r}")

    if "tool" in exp:
        check("tool", plan.get("tool") == exp["tool"], f"planned {plan.get('tool')}, want {exp['tool']}")
        args = plan.get("arguments") or {}
        for key, value in exp.get("args", {}).items():
            check("tool_args", norm(str(args.get(key, ""))) == norm(str(value)),
                  f"{key}={args.get(key)!r}, want {value!r}")
        for key, options in exp.get("args_one_of", {}).items():
            check("tool_args", norm(str(args.get(key, ""))) in [norm(o) for o in options],
                  f"{key}={args.get(key)!r}, want one of {options}")
        for key, words in exp.get("args_contain", {}).items():
            for word in words:
                check("tool_args", contains(str(args.get(key, "")), word), f"{key} lacks {word!r}")

    if "tool_error" in exp:
        check("permission", contains(state.get("tool_error") or "", exp["tool_error"]),
              f"tool_error={state.get('tool_error')!r}")

    return checks


# ---------------------------------------------------------------- retrieval-only mode


def retrieval_only(cases: list[dict], top_k: int) -> int:
    store = get_store()
    rows, hits, reciprocal = [], 0, 0.0
    scored = [c for c in cases if "sources" in c["expect"] and len(c["turns"]) == 1]
    for case in scored:
        results = [f"{h.chunk.file}#{h.chunk.section}" for h in store.search(case["turns"][0], top_k=top_k)]
        want = case["expect"]["sources"]
        found = all(w in results for w in want)
        hits += found
        ranks = [results.index(w) + 1 for w in want if w in results]
        reciprocal += 1 / min(ranks) if ranks else 0
        rows.append((case["id"], found, results[:3]))
    print(f"\nRetrieval only ({store.embedder.name}, top {top_k}), {len(scored)} single-turn cases\n")
    for cid, found, top in rows:
        print(f"  {'PASS' if found else 'FAIL'}  {cid:<28} {top}")
    print(f"\nRecall@{top_k}: {hits / len(scored):.0%}   MRR: {reciprocal / len(scored):.2f}")
    return 0


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated categories")
    parser.add_argument("--ids", help="comma-separated case ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between cases (free-tier rate limits)")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    cases = load_cases(DATASET)
    if args.only:
        cases = [c for c in cases if c["category"] in args.only.split(",")]
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids.split(",")]
    if args.limit:
        cases = cases[: args.limit]

    settings = get_settings()
    if args.retrieval_only:
        return retrieval_only(cases, settings.retrieval_top_k)

    db.init_db()
    model = {"gemini": settings.gemini_model, "claude": settings.claude_model}.get(settings.llm_provider, "-")
    graph = build_graph(build_llm(), InMemorySaver())
    print(f"Evaluating {len(cases)} cases with {settings.llm_provider} / {model}\n")

    results = []
    for i, case in enumerate(cases, 1):
        for attempt in (1, 2):
            try:
                run = run_case(graph, case)
                checks = score(case, run)
                error = None
                break
            except LLMRateLimited:
                if attempt == 2:
                    run, checks, error = {"seconds": 0, "status": "error"}, [], "rate limited"
                else:
                    print("   rate limited, waiting 30 s…")
                    time.sleep(30)
            except LLMError as e:
                run, checks, error = {"seconds": 0, "status": "error"}, [], f"{type(e).__name__}: {str(e)[:200]}"
                break
        passed = error is None and all(c["passed"] for c in checks)
        failed = [f"{c['check']}: {c['detail']}" for c in checks if not c["passed"]]
        print(f"[{i:>2}/{len(cases)}] {'PASS' if passed else 'FAIL'}  {case['id']:<30} {run['seconds']:>5.1f}s"
              + (f"\n        {error}" if error else "")
              + "".join(f"\n        - {f}" for f in failed))
        state = run.get("state", {})
        results.append({"id": case["id"], "category": case["category"], "passed": passed, "error": error,
                        "seconds": run["seconds"], "checks": checks, "answer": state.get("answer"),
                        "question": state.get("question"), "plan": state.get("plan")})
        time.sleep(args.delay)

    summary = summarise(results)
    print_summary(summary, settings.llm_provider, model)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{settings.llm_provider}-{stamp}.json"
    out.write_text(json.dumps({"provider": settings.llm_provider, "model": model, "summary": summary,
                               "results": results}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")
    return 0 if summary["overall"]["rate"] == 1 else 1


def summarise(results: list[dict]) -> dict:
    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_check: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
        for c in r["checks"]:
            by_check[c["check"]].append(c["passed"])

    def rate(xs: list[bool]) -> dict:
        return {"passed": sum(xs), "total": len(xs), "rate": round(sum(xs) / len(xs), 3) if xs else 0}

    seconds = [r["seconds"] for r in results if not r["error"]]
    return {
        "overall": rate([r["passed"] for r in results]),
        "by_category": {k: rate(v) for k, v in sorted(by_cat.items())},
        "by_check": {k: rate(v) for k, v in sorted(by_check.items())},
        "errors": sum(1 for r in results if r["error"]),
        "avg_seconds": round(sum(seconds) / len(seconds), 2) if seconds else None,
    }


def print_summary(s: dict, provider: str, model: str) -> None:
    o = s["overall"]
    print(f"\n{'=' * 60}\nOverall: {o['passed']}/{o['total']} cases passed ({o['rate']:.0%})  "
          f"[{provider} / {model}, avg {s['avg_seconds']} s per case, {s['errors']} errors]\n")
    print("By category:")
    for k, v in s["by_category"].items():
        print(f"  {k:<16} {v['passed']:>3}/{v['total']:<3} {v['rate']:.0%}")
    print("\nBy check:")
    for k, v in s["by_check"].items():
        print(f"  {k:<16} {v['passed']:>3}/{v['total']:<3} {v['rate']:.0%}")


if __name__ == "__main__":
    sys.exit(main())
