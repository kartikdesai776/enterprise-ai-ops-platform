"""Sanity checks on the evaluation set itself, so a typo can't make a case impossible to pass."""

import json
from pathlib import Path

from app.config import get_settings
from app.rag.chunking import load_directory
from app.tools.registry import TOOLS

DATASET = Path(__file__).resolve().parent.parent / "evals" / "dataset.jsonl"
CATEGORIES = {"policy_fact", "paraphrase", "multi_section", "unanswerable", "follow_up",
              "action_read", "action_write", "permission", "guardrail", "general"}


def cases():
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_ids_are_unique_and_categories_known():
    data = cases()
    assert len({c["id"] for c in data}) == len(data)
    assert {c["category"] for c in data} <= CATEGORIES
    assert len(data) >= 40


def test_expected_sources_exist():
    sections = {f"{c.file}#{c.section}" for c in load_directory(get_settings().policies_dir)}
    for case in cases():
        for source in case["expect"].get("sources", []):
            assert source in sections, f"{case['id']}: unknown section {source}"


def test_expected_tools_exist():
    for case in cases():
        if "tool" in case["expect"]:
            assert case["expect"]["tool"] in TOOLS, case["id"]


def test_scorer_on_offline_llm():
    """The scorer runs end to end with the fake LLM (its answers are crude, so we only check it runs)."""
    from app.graph import build_graph
    from app.llm import FakeLLM
    from evals.run_eval import run_case, score

    graph = build_graph(FakeLLM())
    case = next(c for c in cases() if c["id"] == "travel-hotel-london")
    checks = score(case, run_case(graph, case))
    assert {c["check"] for c in checks} >= {"status", "intent", "retrieval", "citation", "fact"}
    assert next(c for c in checks if c["check"] == "retrieval")["passed"]
