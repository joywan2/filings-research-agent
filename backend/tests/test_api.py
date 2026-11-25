"""API endpoints, run in offline mode (fake LLM over the fictional fixtures)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.api.security import RateLimiter
from app.config import Settings
from app.main import create_app


def make_client(**overrides) -> TestClient:
    settings = Settings(app_mode="offline", checkpoint_path=":memory:", **overrides)
    return TestClient(create_app(settings))


def read_events(client: TestClient, run_id: str) -> list[dict]:
    events = []
    with client.stream("GET", f"/api/research/{run_id}/events") as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:]))
    return events


@pytest.fixture
def client():
    with make_client() as c:
        yield c


def test_health_lists_fixture_corpus(client):
    body = client.get("/api/health").json()
    assert body["mode"] == "offline"
    assert {"ticker": "ACME", "fiscal_year": 2024} in body["corpus"]


def test_full_run_streams_events_and_serves_passages(client):
    run_id = client.post(
        "/api/research", json={"question": "How did Acme revenue grow in 2024?"}
    ).json()["run_id"]
    events = read_events(client, run_id)
    types = [e["type"] for e in events]
    assert types[0] == "run_started"
    for expected in (
        "plan_created",
        "subquestion_started",
        "evidence_found",
        "draft_written",
        "claim_checked",
        "cost_update",
    ):
        assert expected in types
    assert types[-1] == "report_done"
    assert all("t_ms" in e for e in events)
    assert "total_usd" in next(e for e in events if e["type"] == "cost_update")

    report = events[-1]["report"]
    assert report["evidence"], "the offline run should cite fixture evidence"
    eid = report["evidence"][0]["id"]
    passage = client.get(f"/api/research/{run_id}/evidence/{eid}").json()
    assert passage["ticker"] == "ACME" and passage["passage"]

    status = client.get(f"/api/research/{run_id}").json()
    assert status["status"] == "done" and status["report"]["report"] == report["report"]
    # A finished run cannot be resumed.
    assert client.post(f"/api/research/{run_id}/resume").status_code == 409


def test_unknown_ids_404(client):
    assert client.get("/api/research/nope").status_code == 404
    assert client.get("/api/research/nope/events").status_code == 404
    assert client.get("/api/research/nope/evidence/E1").status_code == 404


def test_question_validation(client):
    assert client.post("/api/research", json={"question": "hi"}).status_code == 422


def test_access_code_gate():
    with make_client(access_code="letmein") as c:
        q = {"question": "How did Acme revenue grow?"}
        assert c.post("/api/research", json=q).status_code == 401
        assert (
            c.post("/api/research", json=q, headers={"x-access-code": "wrong"}).status_code == 401
        )
        assert (
            c.post("/api/research", json=q, headers={"x-access-code": "letmein"}).status_code == 200
        )
        assert c.get("/api/health").json()["access_code_required"] is True


def test_rate_limit_per_ip():
    with make_client(rate_limit_per_hour=2) as c:
        q = {"question": "How did Acme revenue grow?"}
        codes = [c.post("/api/research", json=q).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        other_ip = c.post("/api/research", json=q, headers={"x-forwarded-for": "10.0.0.9"})
        assert other_ip.status_code == 200


def test_rate_limiter_window():
    rl = RateLimiter(limit=1, window_s=10)
    assert rl.hit("a", now=0) and not rl.hit("a", now=5) and rl.hit("a", now=10.1)
    assert RateLimiter(limit=0).hit("a")  # 0 disables limiting
