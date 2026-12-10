"""Conversation sessions for the /ask endpoints.

Each session holds one `Assistant` (its message history) in memory, keyed by a random
id the client sends back for follow-up questions. Sessions expire after an idle TTL and
the store is capped, so memory stays bounded. One question at a time per session: a
second concurrent request on the same session gets 409.

In-memory state means one API process. To scale out, keep the histories in Redis or a
database and make `Assistant` load/save them; nothing else changes.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from solarmind.assistant.agent import Answer, Assistant, ToolCall, tool_call_summary

SESSION_TTL_S = 3600
MAX_SESSIONS = 200

SIGN_IN_HELP = ("The assistant has no Claude API credentials. On the API host, run `ant auth login` "
                "or set ANTHROPIC_API_KEY (for example in .env), then restart the API.")


class SessionBusy(Exception):
    pass


@dataclass
class Session:
    id: str
    assistant: Assistant
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_used: float = field(default_factory=time.monotonic)


class SessionStore:
    def __init__(self, factory: Callable[[], Assistant] = Assistant,
                 ttl_s: float = SESSION_TTL_S, max_sessions: int = MAX_SESSIONS):
        self.factory = factory
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def _evict(self) -> None:
        now = time.monotonic()
        for sid in [s for s, v in self._sessions.items() if now - v.last_used > self.ttl_s]:
            del self._sessions[sid]
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)          # least recently used

    def get(self, session_id: str | None) -> Session:
        with self._lock:
            self._evict()
            s = self._sessions.get(session_id) if session_id else None
            if s is None:
                s = Session(uuid.uuid4().hex, self.factory())
                self._sessions[s.id] = s
            self._sessions.move_to_end(s.id)
            s.last_used = time.monotonic()
            self._evict()                               # the new/used session is newest: never evicted
            return s

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        return len(self._sessions)


def answer_payload(session_id: str, ans: Answer) -> dict:
    return {
        "session_id": session_id,
        "answer": ans.text,
        "tool_calls": [{"name": c.name, "input": c.input, "is_error": c.is_error,
                        "summary": tool_call_summary(c)} for c in ans.tool_calls],
        "sources": ans.sources,
        "refused": ans.refused,
        "served_by": ans.served_by,
        "fallback_used": ans.fallback_used,
        "usage": ans.usage,
    }


def ask(session: Session, question: str) -> dict:
    if not session.lock.acquire(blocking=False):
        raise SessionBusy()
    try:
        return answer_payload(session.id, session.assistant.ask(question))
    finally:
        session.lock.release()


def ask_stream(session: Session, question: str, classify_error: Callable[[BaseException], tuple[int, str]]
               ) -> Iterator[str]:
    """NDJSON events while the agent works:

        {"type": "session", "session_id": ...}
        {"type": "tool", "name": ..., "summary": ..., "is_error": ...}   (each tool call)
        {"type": "text", "text": ...}                                     (answer text deltas)
        {"type": "done", ...same fields as POST /ask...}
        {"type": "error", "status": 503, "message": ...}
    """
    if not session.lock.acquire(blocking=False):
        raise SessionBusy()

    events: queue.Queue = queue.Queue()
    DONE = object()

    def on_tool(c: ToolCall) -> None:
        events.put({"type": "tool", "name": c.name, "input": c.input, "summary": tool_call_summary(c),
                    "is_error": c.is_error})

    def work() -> None:
        try:
            ans = session.assistant.ask(question, on_text=lambda t: events.put({"type": "text", "text": t}),
                                        on_tool=on_tool)
            events.put({"type": "done", **answer_payload(session.id, ans)})
        except Exception as e:   # reported to the client as an event; the stream itself is already 200
            status, message = classify_error(e)
            events.put({"type": "error", "status": status, "message": message})
        finally:
            session.lock.release()
            events.put(DONE)

    # Start now, not when the response is first read: if the client goes away early, the
    # work still finishes and the session lock is always released.
    threading.Thread(target=work, daemon=True).start()

    def generate() -> Iterator[str]:
        yield json.dumps({"type": "session", "session_id": session.id}) + "\n"
        while (item := events.get()) is not DONE:
            yield json.dumps(item, default=str) + "\n"

    return generate()


def credentials_status() -> str:
    """Best-effort hint for the dashboard: 'api_key', 'profile' or 'none'.

    The SDK resolves credentials itself; this only says whether any are likely present.
    """
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "api_key"
    roots = [os.environ.get("ANTHROPIC_CONFIG_DIR"), os.environ.get("APPDATA") and Path(os.environ["APPDATA"]) / "Anthropic",
             Path.home() / ".config" / "anthropic"]
    for root in filter(None, roots):
        if (Path(root) / "credentials").is_dir() and any((Path(root) / "credentials").iterdir()):
            return "profile"
    return "none"


__all__ = ["SessionStore", "SessionBusy", "ask", "ask_stream", "answer_payload", "credentials_status",
           "SIGN_IN_HELP"]
