"""API tests. Data endpoints run against the real database (skipped if it isn't built);
the assistant is replaced with a fake, so no Claude API calls are made."""

import json
import threading

import anthropic
import pytest
from fastapi.testclient import TestClient

from solarmind.api import chat
from solarmind.api.main import app
from solarmind.assistant.agent import Answer, ToolCall
from solarmind.config import DB_PATH

needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")


class FakeAssistant:
    """Records questions; answers with one tool call and a two-part streamed text."""

    def __init__(self):
        self.questions = []

    def ask(self, question, on_text=None, on_tool=None):
        self.questions.append(question)
        if question == "boom":
            raise anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]
        if question == "no credentials":
            raise TypeError("Could not resolve authentication method")
        call = ToolCall("run_sql", {"sql": "SELECT 1"}, False, "[[1]]")
        if on_tool:
            on_tool(call)
        for part in ("Hello ", "there."):
            if on_text:
                on_text(part)
        return Answer(text="Hello there.", tool_calls=[call], sources=["knowledge/x.md"],
                      stop_reason="end_turn", served_by="claude-opus-5-5",
                      usage={"input_tokens": 10, "output_tokens": 5})


@pytest.fixture
def client():
    app.state.sessions = chat.SessionStore(factory=FakeAssistant)
    with TestClient(app) as c:
        yield c
    del app.state.sessions


# ---------------------------------------------------------------------------- service and data

def test_health(client):
    body = client.get("/health").json()
    assert body["status"] in ("ok", "degraded") and set(body["forecast_models"]) == {"2105", "2107"}


@needs_db
def test_plants_and_summary(client):
    plants = client.get("/plants").json()
    assert [p["plant_id"] for p in plants] == [2105, 2107]
    assert plants[1]["has_onsite_sensor"] and plants[0]["has_inverter_data"]
    s = client.get("/plants/2107/summary").json()
    assert s["last_day"] == "2025-12-31" and s["energy_kwh"] > 0 and len(s["daily_energy_kwh"]) == 30


@needs_db
def test_daily_range_and_validation(client):
    rows = client.get("/plants/2107/daily", params={"start": "2024-07-01", "end": "2024-07-31"}).json()
    assert len(rows) == 31 and {"actual_kwh", "expected_kwh", "status"} <= set(rows[0])
    assert client.get("/plants/2107/daily", params={"start": "2024-07-31", "end": "2024-07-01"}).status_code == 422
    assert client.get("/plants/1234/daily").status_code == 404


@needs_db
def test_hourly_is_local_day(client):
    rows = client.get("/plants/2107/hourly", params={"date": "2024-07-15"}).json()
    assert rows[0]["hour"] == "2024-07-15 00:00" and len(rows) == 24
    noon = next(r for r in rows if r["hour"].endswith("12:00"))
    assert noon["actual_kw"] > 300                          # midday in July: producing


@needs_db
def test_inverter_monthly_only_for_2105(client):
    rows = client.get("/plants/2105/inverters/monthly").json()
    inv04 = [r for r in rows if r["inverter_id"] == "inv04" and r["month"] == "2023-01"]
    assert inv04 and inv04[0]["performance_pct"] < 80     # the known inv04 fault
    assert client.get("/plants/2107/inverters/monthly").status_code == 404


@needs_db
def test_anomaly_filters(client):
    rows = client.get("/anomalies", params={"plant_id": 2105, "event_type": "underperformance",
                                            "min_severity": "serious"}).json()
    assert rows[0]["inverter_id"] == "inv04"
    assert all(r["severity"] in ("serious", "critical") for r in rows)
    assert client.get("/anomalies", params={"event_type": "nope"}).status_code == 422
    assert client.get("/anomalies", params={"limit": 0}).status_code == 422


def test_no_write_endpoints():
    methods = {m for r in app.routes for m in getattr(r, "methods", set())}
    data_routes = [r for r in app.routes if getattr(r, "path", "").startswith(("/plants", "/anomalies", "/forecast"))]
    assert all(getattr(r, "methods", {"GET"}) <= {"GET", "HEAD"} for r in data_routes)
    assert "PUT" not in methods and "PATCH" not in methods


# ---------------------------------------------------------------------------- assistant

def test_ask_and_follow_up_keep_the_session(client):
    first = client.post("/ask", json={"question": "hi"}).json()
    assert first["answer"] == "Hello there." and first["tool_calls"][0]["name"] == "run_sql"
    sid = first["session_id"]
    second = client.post("/ask", json={"question": "and then?", "session_id": sid}).json()
    assert second["session_id"] == sid
    assert app.state.sessions.get(sid).assistant.questions == ["hi", "and then?"]


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_ask_maps_errors(client):
    r = client.post("/ask", json={"question": "no credentials"})
    assert r.status_code == 503 and "ant auth login" in r.json()["detail"]
    assert client.post("/ask", json={"question": "boom"}).status_code == 502


def test_ask_stream_events(client):
    with client.stream("POST", "/ask/stream", json={"question": "hi"}) as r:
        assert r.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in r.iter_lines() if line]
    types = [e["type"] for e in events]
    assert types == ["session", "tool", "text", "text", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "text") == "Hello there."
    assert events[-1]["session_id"] == events[0]["session_id"]


def test_ask_stream_reports_errors_as_events(client):
    with client.stream("POST", "/ask/stream", json={"question": "boom"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert events[-1] == {"type": "error", "status": 502, "message": "Could not reach the Claude API."}


def test_busy_session_is_rejected(client):
    sid = client.post("/ask", json={"question": "hi"}).json()["session_id"]
    session = app.state.sessions.get(sid)
    session.lock.acquire()
    try:
        assert client.post("/ask", json={"question": "x", "session_id": sid}).status_code == 409
    finally:
        session.lock.release()


def test_session_store_evicts_lru_and_expired():
    store = chat.SessionStore(factory=FakeAssistant, max_sessions=2)
    a, b = store.get(None), store.get(None)
    store.get(a.id)                      # a is now most recent
    store.get(None)                      # evicts b
    assert len(store) == 2 and store.get(b.id).id != b.id
    for s in store._sessions.values():   # age the existing sessions past the TTL
        s.last_used -= store.ttl_s + 1
    store.get(None)
    assert len(store) == 1


def test_stream_releases_lock_if_client_never_reads():
    session = chat.SessionStore(factory=FakeAssistant).get(None)
    gen = chat.ask_stream(session, "hi", lambda e: (500, "x"))
    done = threading.Event()
    for _ in range(100):                 # the worker runs without the generator being consumed
        if session.lock.acquire(timeout=0.05):
            done.set()
            session.lock.release()
            break
    assert done.is_set()
    gen.close()
