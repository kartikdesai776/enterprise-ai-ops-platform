"""SQLite storage for the simulated enterprise systems: employees, support tickets and the audit log.

In a real deployment these would be calls to the HR system, the ticketing system (ServiceNow, Jira)
and a log pipeline. Keeping them in one SQLite file means the project runs with no extra services.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    department TEXT NOT NULL,
    title TEXT NOT NULL,
    manager_id TEXT,
    role TEXT NOT NULL DEFAULT 'employee',      -- employee | manager | hr
    location TEXT NOT NULL,
    leave_balance_days REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    requester_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    thread_id TEXT,
    actor TEXT,
    event TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""

SEED_EMPLOYEES = [
    ("E100", "Priya Shah", "priya.shah@acme.example", "Engineering", "Senior Engineer", "E200", "employee", "Pune", 14.5),
    ("E101", "Daniel Okafor", "daniel.okafor@acme.example", "Finance", "Analyst", "E201", "employee", "London", 9.0),
    ("E200", "Maria Lopez", "maria.lopez@acme.example", "Engineering", "Engineering Manager", None, "manager", "San Francisco", 18.0),
    ("E201", "Kenji Tanaka", "kenji.tanaka@acme.example", "Finance", "Finance Director", None, "manager", "Tokyo", 20.0),
    ("E300", "Aisha Rahman", "aisha.rahman@acme.example", "People", "HR Partner", None, "hr", "Pune", 16.0),
]

SEED_TICKETS = [
    ("T-1001", "it", "medium", "VPN disconnects every hour", "VPN drops on the office Wi-Fi.", "in_progress", "E100", "2026-11-28T09:12:00+00:00"),
    ("T-1002", "security", "high", "Exception for legacy build server", "Build server cannot be patched before Q1.", "open", "E200", "2026-12-01T14:30:00+00:00"),
]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = db_path or get_settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create tables and load seed data (idempotent)."""
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO employees VALUES (?,?,?,?,?,?,?,?,?)", SEED_EMPLOYEES)
        conn.executemany("INSERT OR IGNORE INTO tickets VALUES (?,?,?,?,?,?,?,?)", SEED_TICKETS)


# ---------- employees ----------


def get_employee(employee_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM employees WHERE employee_id = ?", (employee_id,)).fetchone()
    return dict(row) if row else None


# ---------- tickets ----------


def create_ticket(category: str, priority: str, title: str, description: str, requester_id: str) -> dict[str, Any]:
    with connect() as conn:
        (count,) = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()
        ticket_id = f"T-{1001 + count}"
        row = (ticket_id, category, priority, title, description, "open", requester_id, _now())
        conn.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?)", row)
    return get_ticket(ticket_id)  # type: ignore[return-value]


def get_ticket(ticket_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    return dict(row) if row else None


def list_tickets(requester_id: str | None = None) -> list[dict[str, Any]]:
    with connect() as conn:
        if requester_id:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE requester_id = ? ORDER BY created_at DESC", (requester_id,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


# ---------- audit log ----------


def audit(event: str, detail: dict[str, Any], thread_id: str | None = None, actor: str | None = None) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO audit_events (ts, thread_id, actor, event, detail) VALUES (?,?,?,?,?)",
            (_now(), thread_id, actor, event, json.dumps(detail, default=str, sort_keys=True)),
        )


def list_audit_events(limit: int = 50) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    events = []
    for r in rows:
        e = dict(r)
        e["detail"] = json.loads(e["detail"])
        events.append(e)
    return events
