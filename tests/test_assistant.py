"""Tests for the Phase 4 assistant. No API calls: the Claude client is replaced by a fake
that replays scripted responses, so the agent loop logic is tested offline and for free."""

import json
import sqlite3
from types import SimpleNamespace as NS

import pytest

from solarmind.assistant import agent, knowledge, sql
from solarmind.assistant import tools as T
from solarmind.config import DB_PATH

# ---------------------------------------------------------------------------- SQL guard


@pytest.fixture
def tiny_db(tmp_path):
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE plants (plant_id INTEGER PRIMARY KEY,  -- a comment
                             name TEXT);
        INSERT INTO plants VALUES (1, 'A'), (2, 'B');
        CREATE TABLE big (x INTEGER);
    """)
    conn.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(500)])
    conn.commit()
    conn.close()
    return path


def test_select_works(tiny_db):
    r = sql.run_query("SELECT name FROM plants ORDER BY plant_id;", path=tiny_db)
    assert r["columns"] == ["name"] and r["rows"] == [["A"], ["B"]] and not r["truncated"]


@pytest.mark.parametrize("bad", [
    "DELETE FROM plants",
    "UPDATE plants SET name = 'x'",
    "INSERT INTO plants VALUES (3, 'C')",
    "DROP TABLE plants",
    "CREATE TABLE t (a)",
    "PRAGMA writable_schema = 1",
    "ATTACH DATABASE 'other.db' AS o",
    "SELECT 1; DROP TABLE plants",
])
def test_writes_and_side_effects_are_refused(tiny_db, bad):
    with pytest.raises(sql.QueryError):
        sql.run_query(bad, path=tiny_db)
    assert sql.run_query("SELECT COUNT(*) FROM plants", path=tiny_db)["rows"] == [[2]]


def test_row_cap_and_truncation_note(tiny_db):
    r = sql.run_query("SELECT x FROM big", path=tiny_db, max_rows=50)
    assert r["row_count"] == 50 and r["truncated"]
    assert "Aggregate" in json.loads(sql.format_result(r))["note"]


def test_runaway_query_times_out(tiny_db):
    slow = ("WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) "
            "SELECT MAX(n) FROM c")
    with pytest.raises(sql.QueryError, match="longer than"):
        sql.run_query(slow, path=tiny_db, timeout_s=0.3)


def test_schema_keeps_comments(tiny_db):
    assert "-- a comment" in sql.schema_ddl(tiny_db)


# ---------------------------------------------------------------------------- retrieval

DOC = """# Pump manual
Intro text.

## Restarting the pump
Press the green button for five seconds.

## Cleaning filters
Rinse the filters monthly with water.
"""


def test_chunking_by_heading():
    chunks = knowledge.chunk_markdown(DOC, "pump.md")
    assert [c.section for c in chunks] == ["", "Restarting the pump", "Cleaning filters"]
    assert all(c.title == "Pump manual" for c in chunks)
    assert chunks[1].citation == "pump.md › Restarting the pump"


def test_search_ranks_the_right_section_with_stemming():
    kb = knowledge.KnowledgeBase(knowledge.chunk_markdown(DOC, "pump.md"))
    assert kb.search("how do I clean the filter", k=1)[0][0].section == "Cleaning filters"
    assert kb.search("restart", k=1)[0][0].section == "Restarting the pump"
    assert kb.search("zebra", k=3) == []


@pytest.mark.parametrize("query, expected", [
    ("what does critical severity mean", "om_playbook.md › Severity levels"),
    ("tule fog", "Fog, smoke"),
    ("which modules are installed at Maui", "plant_2105_maui_ocean_center.md › Equipment"),
    ("how often should panels be cleaned", "Soiling and cleaning"),
])
def test_real_corpus_retrieval(query, expected):
    hits = knowledge.default_kb().search(query, k=3)
    assert any(expected in c.citation for c, _ in hits), [c.citation for c, _ in hits]


# ---------------------------------------------------------------------------- tools


def _walk_objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for v in schema.values():
            yield from _walk_objects(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _walk_objects(v)


@pytest.mark.parametrize("tool", T.TOOL_DEFINITIONS, ids=lambda t: t["name"])
def test_tool_schemas_are_strict_compatible(tool):
    for obj in _walk_objects(tool["input_schema"]):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert len(tool["description"]) > 80     # descriptions say when to call the tool


def test_api_tools_flags():
    for t in T.api_tools(streaming=True):
        assert t["strict"] is True and t["eager_input_streaming"] is True
    assert all("eager_input_streaming" not in t for t in T.api_tools(streaming=False))


@pytest.mark.parametrize("name, args", [
    ("run_sql", {"sql": 42}),
    ("run_sql", {}),
    ("forecast_production", {"plant_id": 9999, "date": None}),
    ("search_knowledge", {"query": "x", "top_k": None, "extra": 1}),
    ("nope", {}),
])
def test_invalid_input_is_reported_not_run(name, args):
    r = T.execute(name, args)
    assert r.is_error


def test_anomaly_query_is_parameterised():
    q, params = T.anomaly_events_sql(plant_id=2105, inverter_id="inv04'; DROP TABLE x;--",
                                     min_severity="serious", start_date="2022-01-01", limit=500)
    assert "DROP" not in q and "inv04'" in params[1]
    assert q.endswith("LIMIT 100") and params[2] == 2 and params[3] == "2022-01-01"


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")
def test_anomaly_tool_on_real_data():
    r = T.execute("get_anomaly_events", dict(
        plant_id=2105, inverter_id="inv04", event_type="underperformance", likely_cause=None,
        min_severity=None, start_date=None, end_date=None, order_by=None, limit=None))
    if r.is_error:
        pytest.skip(r.content)
    events = json.loads(r.content)["events"]
    assert events and events[0]["start_date"] == "2022-06-20"


# ---------------------------------------------------------------------------- agent loop


def text(t):
    return NS(type="text", text=t)


def tool_use(name, inp, id_="toolu_1"):
    return NS(type="tool_use", name=name, input=inp, id=id_)


def message(content, stop_reason, model="claude-opus-5-5", iterations=None):
    usage = NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=50,
               cache_creation_input_tokens=0, iterations=iterations)
    return NS(content=content, stop_reason=stop_reason, usage=usage, model=model)


class FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for b in self.msg.content:
            if b.type == "text":
                yield NS(type="text", text=b.text)

    def get_final_message(self):
        return self.msg


class FakeClient:
    """Replays scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return FakeStream(self.responses.pop(0))


@pytest.fixture
def fake_tools(monkeypatch):
    calls = []

    def execute(name, args):
        calls.append((name, args))
        return T.ToolResult(f"result of {name}", sources=["knowledge/x.md › y"])

    monkeypatch.setattr(T, "execute", execute)
    return calls


def make_bot(responses, **kw):
    client = FakeClient(responses)
    return agent.Assistant(client=client, system_prompt="test prompt", **kw), client


def test_tool_round_then_answer(fake_tools):
    bot, client = make_bot([
        message([text("Let me check."), tool_use("search_knowledge", {"query": "fog", "top_k": None})], "tool_use"),
        message([text("It was fog.")], "end_turn"),
    ])
    streamed = []
    ans = bot.ask("Why was output low?", on_text=streamed.append)

    assert ans.text == "It was fog." and not ans.refused
    assert fake_tools == [("search_knowledge", {"query": "fog", "top_k": None})]
    assert ans.sources == ["knowledge/x.md › y"] and len(ans.tool_calls) == 1
    assert "".join(streamed) == "Let me check.It was fog."
    assert [m["role"] for m in bot.messages] == ["user", "assistant", "user", "assistant"]
    result = bot.messages[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_1"
    assert ans.usage["input_tokens"] == 200 and ans.usage["cache_read_input_tokens"] == 100

    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"} and req["output_config"] == {"effort": "medium"}
    assert req["fallbacks"] == "default" and req["betas"] == [agent.FALLBACK_BETA]
    assert req["cache_control"] == {"type": "ephemeral"} and "tool_choice" not in req
    assert all(t["strict"] for t in req["tools"])


def test_fallbacks_can_be_disabled(fake_tools):
    bot, client = make_bot([message([text("hi")], "end_turn")], fallbacks=False)
    bot.ask("hello")
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]


def test_refusal_rolls_back_history(fake_tools):
    bot, _ = make_bot([message([text("ok")], "end_turn"), message([], "refusal")])
    bot.ask("first")
    ans = bot.ask("second")
    assert ans.refused and ans.text == agent.REFUSAL_TEXT
    assert len(bot.messages) == 2                      # only the first exchange remains


def test_truncated_tool_input_is_never_run(fake_tools):
    bot, client = make_bot([
        message([tool_use("run_sql", {"sql": "SELECT"})], "max_tokens"),
        message([text("done")], "end_turn"),
    ])
    ans = bot.ask("q")
    assert fake_tools == [] and ans.text == "done"
    assert client.requests[1]["max_tokens"] == 2 * client.requests[0]["max_tokens"]


def test_round_cap_forces_an_answer(fake_tools):
    looping = [message([tool_use("run_sql", {"sql": "SELECT 1"}, f"t{i}")], "tool_use") for i in range(2)]
    bot, client = make_bot(looping + [message([text("best effort")], "end_turn")], max_tool_rounds=2)
    ans = bot.ask("q")
    assert ans.text == "best effort" and len(fake_tools) == 2
    assert client.requests[-1]["tool_choice"] == {"type": "none"}


def test_api_error_leaves_history_clean(fake_tools):
    bot, client = make_bot([message([text("ok")], "end_turn")])
    bot.ask("first")

    def boom(**kw):
        raise RuntimeError("network down")

    client.beta.messages.stream = boom
    with pytest.raises(RuntimeError):
        bot.ask("second")
    assert len(bot.messages) == 2


def test_fallback_echo_drops_declined_partial_blocks(fake_tools):
    content = [
        NS(type="thinking", thinking="..."),
        text("Partial "),
        tool_use("run_sql", {"sql": "SELECT"}, "t_old"),
        NS(type="fallback", from_=NS(model="claude-opus-5-5"), to=NS(model="claude-opus-4-8")),
        NS(type="thinking", thinking="new"),
        text("answer."),
    ]
    kept = [b.type for b in agent.echo_content(content)]
    assert kept == ["text", "fallback", "thinking", "text"]

    bot, _ = make_bot([message(content, "end_turn", model="claude-opus-4-8",
                               iterations=[NS(type="message"), NS(type="fallback_message")])])
    ans = bot.ask("q")
    assert ans.fallback_used and ans.served_by == "claude-opus-4-8"
    assert fake_tools == []                     # the declined model's tool call is not run
    assert ans.text == "Partial answer."


def test_system_prompt_contains_schema_and_plants():
    p = agent.build_system_prompt(schema="CREATE TABLE plants (...);")
    assert "CREATE TABLE plants" in p and "2107" in p and "Arbuckle" in p
