"""Chat with the SolarMind assistant through the API's streaming endpoint.

Each tool call Claude makes appears as a step under a compact "Worked for N seconds"
toggle, then the answer streams in. History stores the steps and the answer, not the
elements, and replays them collapsed.
"""

import json
import time
import uuid

import streamlit as st

import api_client as api
import ui

CURSOR = ":primary[▍]"
STEP_LABELS = {
    "run_sql": ":material/database: Queried the plant database",
    "search_knowledge": ":material/menu_book: Searched the documentation",
    "forecast_production": ":material/wb_sunny: Ran the production forecast",
    "explain_forecast": ":material/insights: Explained the forecast",
    "get_anomaly_events": ":material/troubleshoot: Looked up anomaly events",
}
SUGGESTIONS = {
    ":material/bolt: Biggest equipment losses": "Which equipment problems have cost us the most energy, and are any still going on?",
    ":material/wb_sunny: Tomorrow at Arbuckle": "What's the production forecast for Arbuckle tomorrow, and why?",
    ":material/foggy: Fog or fault?": "Arbuckle's output was very low in December 2025. Was that an equipment problem?",
    ":material/build: inv04 next steps": "What's wrong with inverter inv04 at Maui and what should the technician check?",
}

if "chat" not in st.session_state:
    st.session_state.chat = {"api_session": None, "messages": []}
chat = st.session_state.chat
messages: list[dict] = chat["messages"]


def new_conversation() -> None:
    st.session_state.chat = {"api_session": None, "messages": []}


def step_detail(event: dict) -> str:
    inp = event.get("input") or {}
    if event["name"] == "run_sql":
        return f"```sql\n{inp.get('sql', '')}\n```"
    shown = {k: v for k, v in inp.items() if v is not None}
    return f"```json\n{json.dumps(shown, indent=1)}\n```"


def worked_for(seconds: int) -> str:
    return f"Worked for {seconds} second{'s' if seconds != 1 else ''}"


def render_sources(sources: list[str]) -> None:
    if sources:
        st.caption("Sources: " + " · ".join(sources))


def render_assistant(msg: dict) -> None:
    with st.chat_message("assistant"):
        if msg.get("steps"):
            with st.status(worked_for(msg["seconds"]), type="compact", state="complete"):
                for step in msg["steps"]:
                    with st.status(step["label"], type="step", state="error" if step["is_error"] else "complete"):
                        st.markdown(step["detail"])
        if msg.get("error"):
            st.error(msg["content"], title="The assistant could not answer", icon=":material/error:")
        else:
            st.markdown(msg["content"])
            render_sources(msg.get("sources", []))


def respond(question: str) -> dict:
    """Stream one answer from the API, drawing steps and text as they arrive."""
    started = time.monotonic()
    steps: list[dict] = []
    thinking = None
    text = ""
    final: dict | None = None
    error: str | None = None

    with st.chat_message("assistant"):
        steps_slot = st.container()
        text_slot = st.empty()
        for event in api.ask_stream(question, chat["api_session"]):
            kind = event["type"]
            if kind == "session":
                chat["api_session"] = event["session_id"]
            elif kind == "tool":
                if thinking is None:
                    thinking = steps_slot.status(":shimmer[Working]", type="compact", expanded=True)
                # Text streamed before a tool call is Claude narrating its plan: fold it into the step log.
                note = f"{text.strip()}\n\n" if text.strip() else ""
                step = {"label": STEP_LABELS.get(event["name"], event["name"]),
                        "detail": note + step_detail(event), "is_error": event["is_error"]}
                s = thinking.status(step["label"], type="step", state="error" if step["is_error"] else "complete")
                s.markdown(step["detail"])
                steps.append(step)
                text = ""
                text_slot.empty()
            elif kind == "text":
                text += event["text"]
                text_slot.markdown(text + CURSOR)
            elif kind == "done":
                final = event
            elif kind == "error":
                error = event["message"]

        seconds = max(1, round(time.monotonic() - started))
        if thinking is not None:
            thinking.update(label=worked_for(seconds), state="complete", expanded=False)
        if error or final is None:
            text_slot.empty()
            content = error or "The response ended unexpectedly."
            st.error(content, title="The assistant could not answer", icon=":material/error:")
            return {"id": uuid.uuid4().hex, "role": "assistant", "content": content, "error": True,
                    "steps": steps, "seconds": seconds}
        text_slot.markdown(final["answer"])
        render_sources(final["sources"])
    return {"id": uuid.uuid4().hex, "role": "assistant", "content": final["answer"], "steps": steps,
            "seconds": seconds, "sources": final["sources"], "usage": final["usage"]}


# ---------------------------------------------------------------------------- page

ui.page_header(":material/auto_awesome: AI Assistant · Claude", "Your plant analyst, on call",
               lede="Ask in plain English. Answers come from the plant database, the forecasting model and the "
                    "plant documentation, and every step is shown.")

if api.health().get("assistant_credentials") == "none":
    st.info("The API host may not have Claude credentials yet. Sign in there with `ant auth login` "
            "(or set `ANTHROPIC_API_KEY` in `.env`) and restart the API.",
            title="Assistant may be unavailable", icon=":material/key:")

prompt = st.chat_input("Ask about production, forecasts or equipment health", submit_mode="disable")
suggestion_key = f"suggestion_{len(messages)}"
if prompt is None and not messages and (picked := st.session_state.get(suggestion_key)):
    prompt = SUGGESTIONS[picked]
if prompt is None:   # handed over from the search box or the dashboard's assistant card
    prompt = st.session_state.pop("pending_question", None)

if not messages and prompt is None:
    st.markdown("**Try asking**")
    st.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed", key=suggestion_key)
elif messages:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button("New conversation", icon=":material/edit_square:", type="tertiary", on_click=new_conversation)

for msg in messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        render_assistant(msg)

if prompt:
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    messages.append(respond(prompt))
    st.rerun()
