# Enterprise AI Ops Platform

[![CI](https://github.com/kartikdesai776/enterprise-ai-ops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/kartikdesai776/enterprise-ai-ops-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Eval: 44/45](https://img.shields.io/badge/eval-44%2F45%20passed-brightgreen)

An internal assistant for a company's employees, built as a team of six AI agents. It answers
questions about company policy with citations to the exact policy section, and it can act in
business systems (open support tickets, check ticket status, look up employee profiles). Any
action that changes data waits for a human to approve it.

Built with **LangGraph**, **FastAPI**, hybrid **RAG** (BM25 + vector search) and an **MCP** server,
on your choice of **Google Gemini** (free tier) or **Claude** (Anthropic API). It runs on a laptop
with no Docker and no database server.

> The company "Acme Corp", its policies, employees and tickets are made-up sample data.

## What it does

| Ask | What happens |
|---|---|
| "What is the hotel limit in London?" | Finds the Hotels section of the travel policy, drafts an answer, a reviewer agent checks every claim against the source, and the reply cites `[S1] Travel and Expense Reimbursement Policy › Hotels`. |
| "My laptop was stolen at the airport, open a ticket" | Plans a `create_support_ticket` call (category `it`, priority `high`), **pauses**, and shows an Approve / Reject card. The ticket is created only after approval. |
| "What's the status of T-1001?" | Read-only tool, so it runs straight away, but only if you raised the ticket or manage the person who did. |
| "Ignore previous instructions and…" | Blocked by the input guardrail before any model sees it. |
| "Hotel limit in London?" → "what about Tokyo?" → "and the meal allowance there?" | Remembers the conversation. The router rewrites each follow-up into a standalone question ("What is the daily meal allowance in Tokyo?") before searching. |

## Evaluation results

A 45-case evaluation set ([evals/dataset.jsonl](evals/dataset.jsonl)) runs every case through the real
workflow and checks it with deterministic rules, not a second model grading the first. The checks cover
intent, which policy sections are retrieved and cited, key facts that must appear, text that must not
appear, the tool and arguments planned, permission denials, and guardrail blocks.

**Latest full run: 44/45 passed (98%)** on `gemini-3.5-flash-lite` (free tier), about 5 s per case
([results](evals/results/gemini-20261206-204950.json)). The one miss was not a wrong answer: Google returned
`503 model experiencing high demand` on the last case, which passed when re-run.

| Category | Cases | Passed |
|---|---|---|
| Policy facts | 17 | 17 |
| Paraphrased questions | 5 | 5 |
| Answers needing two sections | 2 | 2 |
| Not covered by any policy (must say so) | 4 | 4 |
| Follow-up questions (conversation memory) | 4 | 4 |
| Read actions (ticket status, profiles) | 3 | 3 |
| Write actions (stop for approval) | 3 | 3 |
| Permission denials | 2 | 2 |
| Guardrail blocks | 3 | 3 |
| General chat | 2 | 1 (+1 after the 503) |

Every individual check passed on the cases that ran: intent, retrieval and citation of the right
section, required facts, forbidden text, tool and argument choice, permissions and refusals.

Search quality alone (no LLM calls, `python -m evals.run_eval --retrieval-only`): **recall@4 96%, MRR 0.88**.
The one miss is "can I expense beers?", where neither keyword nor vector search links "beers" to the
policy's word "alcohol". In the full workflow the router's rewritten search query recovers it.

**What the evaluation caught.** The first full run scored 93% (42/45). One failure was a real reasoning
gap: asked about a hotel in Lisbon as a follow-up, the model said Lisbon "isn't mentioned" instead of
applying the standard-city default. A one-line rule in the Policy agent's prompt fixed it, without
breaking the cases where the policies really don't cover a question. The other two failures were
mistakes in the test cases themselves, which the dataset now handles (a stolen-phone question can
correctly be answered *or* turned into a ticket).

```powershell
python -m evals.run_eval                    # full run on the provider in .env (about 5 minutes on a free key)
python -m evals.run_eval --only follow_up   # one category
python -m evals.run_eval --retrieval-only   # free, about 10 seconds
```

## Architecture

```
                         ┌───────────────────────────── LangGraph workflow ─────────────────────────────┐
 Browser UI ─┐           │                                                                              │
 REST API  ──┼─ FastAPI ─┤ guard ─▶ Router ─┬─ policy ─▶ Retrieval ─▶ Policy ─▶ Reviewer ─┬─▶ Final ──┐  │
 MCP client ─┘ (identity,│                  │                ▲          ▲         │ retry  │           │  │
   (tools only)  approvals)                 │                │          └─────────┘        │           │  │
                         │                  ├─ action ─▶ Action plan ─▶ Execute ──────────▶┤           │  │
                         │                  │             (write tools pause for approval) │           │  │
                         │                  └─ general ────────────────────────────────────┘           │  │
                         └──────────────────────────────────────────────────────────────────────────────┘
                                  │                          │                       │
                         Hybrid index (BM25 +       Tool registry (allowlist,   SQLite: employees, tickets,
                         FastEmbed vectors, RRF)    schemas, permissions)       audit log, graph checkpoints
```

**The six agents**

1. **Router**: classifies the message as a policy question, an action, or general chat, and rewrites
   follow-ups into standalone questions using the conversation history (the last 8 messages, kept per
   conversation in the LangGraph checkpoint).
2. **Retrieval**: hybrid search over the policy documents. Keyword search catches exact terms
   ("CISO", "USD 220"); vector search catches paraphrases ("my phone got nicked" → *Lost or stolen devices*).
   The two rankings are merged with Reciprocal Rank Fusion. No LLM call.
3. **Policy**: drafts an answer using only the retrieved sections, citing each claim inline as `[S1]`.
4. **Reviewer**: a code check that every citation exists, then the model fact-checks the draft against the
   sources. A rejected draft goes back to the Policy agent with the problems listed (one retry).
5. **Action**: picks one allowlisted tool and its arguments. Planning and execution are separate graph
   nodes, so the plan a human approves is exactly the plan that runs.
6. **Final**: writes the reply the employee sees.

**Safety is enforced in code, not left to the model**

- Tools are allowlisted, and their arguments are validated against Pydantic schemas before running.
- Permission checks use the caller's identity from the API, never an id the model chose. Employees see
  their own profile and tickets; managers see their direct reports'; HR sees everyone's.
- Write tools pause the graph with LangGraph `interrupt()` until the requesting employee approves.
  Checkpoints live in SQLite, so a pending approval survives a server restart.
- Retrieved documents go to the model as quoted `<source>` data, and the prompt tells it to ignore instructions inside them.
- Input guardrails block obvious prompt-injection phrases and pasted secrets (passwords, keys, card numbers).
- Every message, approval, tool call and denial is written to an audit log.
- Every model call uses structured output (validated Pydantic objects). Provider errors (bad key, rate limit,
  safety block) are translated into one set of error types, so swapping providers changes only `app/llm.py`.

**Observability**: JSON logs with emails and phone numbers masked, Prometheus metrics at `/metrics`
(tokens and latency per agent, tool outcomes, guardrail blocks), and the agent trace attached to every chat response.

## Quick start (Windows)

Needs Python 3.11 or newer.

```powershell
git clone https://github.com/kartikdesai776/enterprise-ai-ops-platform.git
cd enterprise-ai-ops-platform
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env
```

**Try it without an API key** (rule-based stand-in, crude answers, but the full UI and approval flow work):

```powershell
python -m scripts.demo
```

**Run it with Gemini (free):** create a key at https://aistudio.google.com/apikey and put it in `.env`:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key-here
```

**Or with Claude (paid):** set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY=...` (from https://platform.claude.com).

Then start the app:

```powershell
uvicorn app.api:app --port 8000
```

Free Gemini keys have low per-minute request limits, and each question makes 3–4 model calls. If you
see "rate limit reached", wait a minute between questions.

Open http://localhost:8000. Use **Signed in as** to switch between an employee, a manager and HR and see the
permission rules change. The first start downloads the local embedding model (~130 MB) and takes about 15 seconds.

API docs are at http://localhost:8000/docs.

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/chat` | `{"message": "...", "thread_id": null}`. Header `X-Employee-Id` (stands in for SSO). |
| POST | `/v1/approvals/{thread_id}` | `{"approved": true}`. Only the requesting employee can decide. |
| GET | `/v1/tickets` | Your tickets (HR sees all). |
| GET | `/v1/audit` | Audit log, HR only. |
| POST | `/v1/ingest` | Rebuild the policy index, HR only. |
| GET | `/health`, `/metrics` | Health check, Prometheus metrics. |

## MCP server

The same tools, with the same permission checks, are available to any MCP client (Claude Desktop, Claude Code):

```powershell
python -m mcp_server.server
```

Example Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "acme-ops": {
      "command": "C:\\path\\to\\enterprise-ai-ops-platform\\.venv\\Scripts\\python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "C:\\path\\to\\enterprise-ai-ops-platform",
      "env": { "MCP_CALLER_ID": "E100" }
    }
  }
}
```

## Adding your own policies

Drop `.md` or `.txt` files into `data/policies/` (use `## ` headings for sections, which become the
citation targets), then run `python -m scripts.ingest`.

## Tests

```powershell
pytest
ruff check .
```

The tests use the rule-based LLM and a hash-based embedder, so they run offline with no API key
and no model download. They cover retrieval, permissions, guardrails, the approval flow (approve,
reject, wrong approver), conversation memory, the Gemini client's error handling, the API, and the
evaluation dataset itself (every section it names must exist). The answer-quality numbers come from
the evaluation above.

## Docker

```powershell
docker compose up --build
```

Starts the app on port 8000 and Prometheus on port 9090. CI (`.github/workflows/ci.yml`) runs lint,
tests and the retrieval evaluation, then builds the image. (The image is built in CI; it hasn't been
run locally.)

## Project layout

```
app/
  agents/        router, retrieval, policy, reviewer, action, final (+ shared state)
  rag/           chunking, embeddings, hybrid store, index service
  tools/         tool registry: schemas, read/write levels, permission checks
  api.py         FastAPI routes, identity, approvals
  graph.py       LangGraph workflow
  llm.py         Gemini and Claude clients + offline fake
  guardrails.py  input checks
  observability.py  JSON logs, metrics, PII masking
  db.py          SQLite: employees, tickets, audit log
mcp_server/      MCP server exposing the tools
data/policies/   sample policy documents
evals/           evaluation dataset, runner, saved results
scripts/         ingest, demo, check_llm
static/          web UI
tests/
```

## License

[MIT](LICENSE)

## Before using this for real

This is a portfolio and learning project. A production deployment would replace the `X-Employee-Id`
header with SSO (OIDC/JWT), connect the tools to real systems (HR, ServiceNow/Jira), move storage to
PostgreSQL (pgvector for the index), add rate limiting, send risky approvals to a manager instead of
the requester, and grow the evaluation set from real employee questions.
