def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 0


def test_policy_chat_returns_citations(client):
    r = client.post("/v1/chat", json={"message": "How many days of parental leave do primary caregivers get?"})
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "completed"
    assert body["citations"][0]["title"] == "Leave and Time Off Policy"


def test_approval_flow(client):
    r = client.post("/v1/chat", json={"message": "My phone was stolen, open a ticket"}).json()
    assert r["status"] == "awaiting_approval"
    assert r["pending_approval"]["tool"] == "create_support_ticket"

    # Another employee cannot approve it.
    denied = client.post(f"/v1/approvals/{r['thread_id']}", json={"approved": True}, headers={"X-Employee-Id": "E101"})
    assert denied.status_code == 403

    done = client.post(f"/v1/approvals/{r['thread_id']}", json={"approved": True}).json()
    assert done["status"] == "completed"
    assert done["tool_result"]["ticket"]["ticket_id"].startswith("T-")

    tickets = client.get("/v1/tickets").json()
    assert any(t["ticket_id"] == done["tool_result"]["ticket"]["ticket_id"] for t in tickets)


def test_chat_blocked_while_waiting_for_approval(client):
    r = client.post("/v1/chat", json={"message": "Open a ticket: my VPN is down"}).json()
    again = client.post("/v1/chat", json={"message": "hello", "thread_id": r["thread_id"]})
    assert again.status_code == 409


def test_unknown_employee_is_rejected(client):
    assert client.post("/v1/chat", json={"message": "hi"}, headers={"X-Employee-Id": "E999"}).status_code == 401


def test_audit_log_is_hr_only(client):
    client.post("/v1/chat", json={"message": "hi"})
    assert client.get("/v1/audit").status_code == 403
    events = client.get("/v1/audit", headers={"X-Employee-Id": "E300"}).json()
    assert any(e["event"] == "chat_message" for e in events)


def test_metrics_endpoint(client):
    client.post("/v1/chat", json={"message": "hi"})
    assert "chat_requests_total" in client.get("/metrics").text
