"""SolarMind AI assistant: Claude + tools, as a self-hosted agent loop on the Messages API.

How a question is answered
--------------------------
1. The question is appended to the conversation and sent to Claude together with the
   system prompt (role, rules, live database schema) and the tool definitions.
2. Claude either answers, or asks for one or more tools (`tool_use` blocks): run SQL,
   search the docs, forecast, explain, list anomalies.
3. We validate and run each requested tool locally and send the results back
   (`tool_result` blocks). Claude may call more tools, or write the final answer.
4. Steps 2-3 repeat up to `max_tool_rounds`; the last round disables tools so Claude
   must answer with what it has.

API choices (and why)
---------------------
* Model `claude-opus-5-5` with adaptive thinking (always on for this model). `effort`
  sets how hard it thinks: "medium" is a good default for analytics Q&A.
* Streaming, so long answers don't hit request timeouts and the UI can show text as it
  arrives. With streaming, tools use `eager_input_streaming`: inputs are not validated
  server-side, so we validate every input (tools.execute) and never run tools from a
  turn that stopped on `max_tokens` or `refusal`.
* `strict: true` tools: arguments always match the schema. (This model does not accept
  forced tool_choice, so tool use is steered by the prompt and tool descriptions.)
* Prompt caching (`cache_control` at the top level): the system prompt, tools and the
  growing conversation are cached between the calls of the agent loop, which makes the
  2nd..nth call of each question much cheaper and faster.
* Server-side refusal fallback (`fallbacks="default"`, beta header
  `server-side-fallback-2026-07-01`): if a safety classifier declines a request, the API
  re-runs it on Anthropic's recommended fallback model inside the same call. A refusal
  that still comes back is handled explicitly. Set `fallbacks=False` to opt out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import anthropic

from solarmind.assistant import tools as T
from solarmind.assistant.sql import schema_ddl
from solarmind.config import SYSTEMS

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16_000
MAX_TOKENS_CEILING = 64_000
REFUSAL_TEXT = ("I can't help with that request. I can answer questions about the solar plants' "
                "production, forecasts, equipment health and maintenance.")

SYSTEM_TEMPLATE = """You are SolarMind AI, the analytics assistant for the operations team of a renewable \
energy company. You answer questions from engineers, analysts and managers about the company's solar \
plants, using tools that read the real plant data, forecast production and search the plant documentation.

Today's date is {today}.

# Plants
{plants}

# How to work
- Ground every number in a tool result. Never estimate production, losses or dates from memory. If the \
tools cannot answer, say so and say what data would be needed.
- Measured history (production, weather, daily performance, anomaly events): use run_sql or \
get_anomaly_events. Future or expected production: forecast_production, and explain_forecast for "why". \
Equipment, procedures, recommended actions, definitions and known incidents: search_knowledge.
- For "what should we do" questions, combine the data (what happened, how much energy it cost) with the \
O&M playbook (what to check, how urgent), and say which is which.
- Always separate weather from equipment. A shortfall on a cloudy or foggy day is not a fault. Use the \
likely_cause column, and for plant 2107 the on-site sensor (onsite_pr_pct), before blaming equipment.
- Prefer one well-aggregated SQL query over many small ones. Check the date range covered before \
concluding that something did not happen.
- If a question is ambiguous (which plant? which period?), choose the most sensible reading, state it in \
one short line, and answer. Ask only when no reasonable reading exists.

# Data notes
- Measured data ends on 2023-11-15 for plant 2105 and 2025-12-31 for plant 2107. Questions about later \
dates can only be answered with forecasts (weather forecasts reach about 15 days ahead).
- Plant 2105's metadata capacity (110 kW) is wrong; it really peaks at about 190 kW. inv06 is a dead \
channel and inv11 a duplicate of inv04; both are excluded from plant totals.
- energy_kwh in plant_production is per 15-minute interval; daily_production already sums it per local day.
- Use timestamp_local and day columns for calendar questions; both are plant-local time.

# Answer style
- Lead with the direct answer in one or two sentences, then the supporting numbers (with units: kW for \
power, kWh/MWh for energy, % for performance), then any recommended next step.
- Keep it short and plain: the reader may not be a data scientist. Use a small Markdown table when \
comparing more than three numbers. Do not paste raw SQL or JSON unless asked.
- When you use the documentation, cite the source in square brackets, e.g. [knowledge/om_playbook.md].
- Forecasts are estimates: mention their typical error (about +/-10-13% on daily energy) when it matters.

# Database schema (SQLite)
The comments in the DDL explain each column.

{schema}
"""


def _plants_block() -> str:
    lines = []
    for pid, c in SYSTEMS.items():
        tilt = f"tilt {c['tilt']:.0f}°, azimuth {c['azimuth']:.0f}°" if c.get("tilt") else "roof, mixed orientation"
        lines.append(f"- {pid}: {c['name']} ({c['location']}), timezone {c['timezone']}, {tilt}.")
    return "\n".join(lines)


def build_system_prompt(today: date | None = None, schema: str | None = None) -> str:
    return SYSTEM_TEMPLATE.format(
        today=(today or date.today()).isoformat(),
        plants=_plants_block(),
        schema=schema if schema is not None else schema_ddl(),
    )


# ---------------------------------------------------------------------------------------

@dataclass
class ToolCall:
    name: str
    input: dict
    is_error: bool
    result_preview: str


@dataclass
class Answer:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    served_by: str | None = None          # model that produced the final message
    fallback_used: bool = False
    refused: bool = False
    usage: dict = field(default_factory=dict)


def _block_type(block) -> str:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", "")


def echo_content(content: list) -> list:
    """The assistant content to send back on the next request.

    After a mid-output fallback, thinking and tool_use blocks that come *before* the last
    `fallback` block belong to the model that declined and must not be echoed; the
    fallback block itself stays where it was. Without a fallback, content is unchanged.
    """
    last = max((i for i, b in enumerate(content) if _block_type(b) == "fallback"), default=None)
    if last is None:
        return list(content)
    drop = {"thinking", "redacted_thinking", "tool_use"}
    return [b for i, b in enumerate(content) if i >= last or _block_type(b) not in drop]


def _text_of(content: list) -> str:
    parts = [b.text if not isinstance(b, dict) else b["text"] for b in content if _block_type(b) == "text"]
    return "".join(parts).strip()


def _add_usage(total: dict, usage) -> None:
    if usage is None:
        return
    for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        total[key] = total.get(key, 0) + (getattr(usage, key, None) or 0)


class Assistant:
    """A multi-turn conversation with SolarMind AI.

        bot = Assistant()
        ans = bot.ask("Which inverter lost the most energy in 2022?")
        print(ans.text)
        bot.ask("What should we check on site?")   # follow-ups keep the context
    """

    def __init__(self, client: anthropic.Anthropic | None = None, *, model: str = MODEL,
                 effort: str = "medium", max_tokens: int = MAX_TOKENS, max_tool_rounds: int = 10,
                 fallbacks: bool = True, system_prompt: str | None = None):
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_tool_rounds = max_tool_rounds
        self.fallbacks = fallbacks
        self.system_prompt = system_prompt or build_system_prompt()
        self.tools = T.api_tools(streaming=True)
        self.messages: list[dict] = []

    def reset(self) -> None:
        self.messages = []

    # -- one API call ------------------------------------------------------------------
    def _request(self, *, max_tokens: int, allow_tools: bool, on_text: Callable[[str], None] | None):
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": self.system_prompt}],
            messages=self.messages,
            tools=self.tools,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        if not allow_tools:
            kwargs["tool_choice"] = {"type": "none"}
        if self.fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"

        for attempt in range(3):
            try:
                with self.client.beta.messages.stream(**kwargs) as stream:
                    for event in stream:
                        if on_text and getattr(event, "type", None) == "text":
                            on_text(event.text)
                    return stream.get_final_message()
            except ValueError:
                # Tool-input JSON the SDK could not parse at all (eager input streaming). It
                # failed before the tool_use block completed, so there is no id to answer:
                # re-issue the turn. API errors are not ValueError and propagate.
                if attempt == 2:
                    raise

    # -- the agent loop ----------------------------------------------------------------
    def ask(self, question: str, *, on_text: Callable[[str], None] | None = None,
            on_tool: Callable[[ToolCall], None] | None = None) -> Answer:
        start = len(self.messages)
        self.messages.append({"role": "user", "content": question})
        answer = Answer(text="")
        max_tokens = self.max_tokens

        try:
            rounds = 0
            while True:
                allow_tools = rounds < self.max_tool_rounds
                response = self._request(max_tokens=max_tokens, allow_tools=allow_tools, on_text=on_text)
                _add_usage(answer.usage, response.usage)
                answer.stop_reason = response.stop_reason
                answer.served_by = getattr(response, "model", None)
                iterations = getattr(response.usage, "iterations", None) or []
                if any(_block_type(it) == "fallback_message" for it in iterations):
                    answer.fallback_used = True

                if response.stop_reason == "refusal":
                    # The whole fallback chain declined. Drop this exchange so the
                    # conversation stays valid for the next question.
                    del self.messages[start:]
                    answer.text, answer.refused = REFUSAL_TEXT, True
                    return answer

                content = echo_content(response.content)
                tool_uses = [b for b in content if _block_type(b) == "tool_use"]

                if response.stop_reason == "max_tokens" and tool_uses:
                    # A tool input was cut off; it may still parse as a valid partial object,
                    # so never run it. Retry the same turn with a larger budget.
                    if max_tokens >= MAX_TOKENS_CEILING:
                        raise RuntimeError("Tool input truncated even at the maximum token budget")
                    max_tokens = min(max_tokens * 2, MAX_TOKENS_CEILING)
                    continue

                self.messages.append({"role": "assistant", "content": content})

                if response.stop_reason == "pause_turn":   # server-side pause; resume as-is
                    continue
                if not tool_uses:
                    answer.text = _text_of(content)
                    return answer

                rounds += 1
                results = []
                for block in tool_uses:
                    result = T.execute(block.name, block.input)
                    call = ToolCall(block.name, block.input, result.is_error, result.content[:500])
                    answer.tool_calls.append(call)
                    answer.sources.extend(s for s in result.sources if s not in answer.sources)
                    if on_tool:
                        on_tool(call)
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": result.content, "is_error": result.is_error})
                self.messages.append({"role": "user", "content": results})
        except BaseException:
            # Leave the history as it was before this question (no dangling tool_use).
            del self.messages[start:]
            raise


def tool_call_summary(call: ToolCall) -> str:
    """One line for logs and UIs, e.g. `run_sql: SELECT plant_id, SUM(...` """
    arg = next(iter(call.input.values()), "") if call.input else ""
    if call.name in ("forecast_production", "explain_forecast"):
        arg = f"plant {call.input.get('plant_id')}, {call.input.get('date') or 'tomorrow'}"
    elif call.name == "get_anomaly_events":
        arg = json.dumps({k: v for k, v in call.input.items() if v is not None})
    text = " ".join(str(arg).split())
    return f"{call.name}: {text[:110]}{'…' if len(text) > 110 else ''}" + ("  [error]" if call.is_error else "")
