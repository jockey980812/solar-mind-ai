"""The tools Claude can call, and the code that runs them.

Each tool is a JSON Schema definition (what Claude sees) plus a Python function (what
runs). The descriptions say *when* to use each tool, because that is what the model
relies on to choose. Schemas use `strict: true` so arguments always match the schema,
and every input is still validated here before anything runs (see agent.py on why).

Tools
-----
run_sql              read-only SQL over the SolarMind SQLite database
search_knowledge     retrieval over plant documentation (RAG)
forecast_production  hourly production forecast for a plant and day (XGBoost)
explain_forecast     how much each weather factor moves that forecast (TreeSHAP)
get_anomaly_events   detected outages / underperformance / weather shortfalls, filtered
"""

import json
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date

import jsonschema
import pandas as pd

from solarmind.assistant import knowledge, sql
from solarmind.config import SYSTEMS

PLANT_IDS = sorted(SYSTEMS)
SEVERITIES = ["info", "warning", "serious", "critical"]
EVENT_TYPES = ["outage", "underperformance", "weather_shortfall", "no_data", "unusual_pattern"]
CAUSES = ["equipment", "weather", "mixed", "telemetry", "unknown"]


def _nullable(schema: dict, description: str) -> dict:
    return {"anyOf": [schema, {"type": "null"}], "description": description}


def _obj(properties: dict) -> dict:
    # Strict tool use requires every object to forbid extra keys. Optional arguments are
    # expressed as required-but-nullable, which keeps the schema simple and explicit.
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


_PLANT = {"type": "integer", "enum": PLANT_IDS,
          "description": "2105 = Maui Ocean Center (Hawaii, rooftop, inverter-level data); "
                         "2107 = Arbuckle Farm Solar Array (California, 893 kW ground mount)"}
_DATE = _nullable({"type": "string", "format": "date"},
                  "Local calendar day, YYYY-MM-DD. null = tomorrow (plant local time).")

TOOL_DEFINITIONS = [
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQLite SELECT against the SolarMind database and get rows back. "
            "Use it for any question about measured data: production and energy totals, peaks, "
            "comparisons between days, months, years, plants or inverters, weather records, "
            "daily performance and status, and anomaly events. Prefer the daily views and tables "
            "and aggregate in SQL (GROUP BY, SUM, AVG); at most 200 rows are returned. Write SQLite "
            "syntax (date(), strftime()); timestamps are TEXT 'YYYY-MM-DD HH:MM:SS'."
        ),
        "input_schema": _obj({
            "sql": {"type": "string", "description": "A single SELECT (or WITH ... SELECT) statement."},
        }),
    },
    {
        "name": "search_knowledge",
        "description": (
            "Search the plant documentation: plant fact sheets (equipment, capacity, layout, known "
            "incidents), the O&M playbook (what to do about outages, underperformance, soiling, fog, "
            "severity response times), methods and glossary (how the forecasts and anomaly detection "
            "work, definitions of terms), the data quality report and the model results reports. "
            "Call it for any question about equipment, procedures, recommended actions, causes, "
            "definitions or how SolarMind works, and to add context before recommending an action."
        ),
        "input_schema": _obj({
            "query": {"type": "string", "description": "Keywords or a short question."},
            "top_k": _nullable({"type": "integer"}, "Number of sections to return (1-8). null = 4."),
        }),
    },
    {
        "name": "forecast_production",
        "description": (
            "Forecast a plant's hourly AC production (kW) and daily energy (kWh) for one local day "
            "using the trained XGBoost weather model. Call it for any question about expected or "
            "future production ('tomorrow', 'this weekend', a date up to ~15 days ahead). It also "
            "works for past dates (weather archive), which lets you compare the model with actual "
            "production from run_sql. Results are model estimates, not measurements."
        ),
        "input_schema": _obj({"plant_id": _PLANT, "date": _DATE}),
    },
    {
        "name": "explain_forecast",
        "description": (
            "Explain a day's production forecast: how many kWh each weather factor group (sunlight, "
            "clouds & moisture, temperature, wind, sun position & season) adds to or removes from "
            "the plant's typical output, using SHAP values. Call it when the user asks why a forecast "
            "is high or low, or how weather affects production on a given day."
        ),
        "input_schema": _obj({"plant_id": _PLANT, "date": _DATE}),
    },
    {
        "name": "get_anomaly_events",
        "description": (
            "List detected anomaly events (outages, underperformance, weather shortfalls, telemetry "
            "gaps, unusual patterns), with severity, dates, performance, energy lost and likely "
            "cause. Call it for questions like 'which panels/inverters are underperforming', "
            "'what went wrong last summer', 'biggest losses', or 'was that drop weather or equipment'. "
            "All filters are optional (null = no filter). Ordered by energy lost unless order_by says otherwise."
        ),
        "input_schema": _obj({
            "plant_id": _nullable({"type": "integer", "enum": PLANT_IDS}, "Plant filter."),
            "inverter_id": _nullable({"type": "string"}, "Inverter filter, e.g. 'inv04' (plant 2105 only)."),
            "event_type": _nullable({"type": "string", "enum": EVENT_TYPES}, "Event type filter."),
            "likely_cause": _nullable({"type": "string", "enum": CAUSES}, "Likely cause filter."),
            "min_severity": _nullable({"type": "string", "enum": SEVERITIES},
                                      "Only events at this severity or worse."),
            "start_date": _nullable({"type": "string", "format": "date"},
                                    "Only events that end on or after this day."),
            "end_date": _nullable({"type": "string", "format": "date"},
                                  "Only events that start on or before this day."),
            "order_by": _nullable({"type": "string", "enum": ["energy_lost", "start_date", "severity"]},
                                  "Sort order. null = energy_lost (largest first)."),
            "limit": _nullable({"type": "integer"}, "Maximum events to return (1-100). null = 20."),
        }),
    },
]

TOOLS_BY_NAME = {t["name"]: t for t in TOOL_DEFINITIONS}


def api_tools(streaming: bool = True) -> list[dict]:
    """Tool definitions as sent to the API: strict schemas, and eager input streaming when the
    request is streamed (inputs arrive as generated; we validate them ourselves)."""
    extra = {"strict": True}
    if streaming:
        extra["eager_input_streaming"] = True
    return [{**t, **extra} for t in TOOL_DEFINITIONS]


# ---------------------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------------------

class ToolError(Exception):
    """An error the model should see and can recover from (bad date, no data, ...)."""


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    sources: list[str] = field(default_factory=list)   # citations, for the UI


def _parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).date()
    except (ValueError, TypeError):
        raise ToolError(f"Invalid date {value!r}; use YYYY-MM-DD.") from None


def run_sql(sql_text: str) -> ToolResult:
    try:
        return ToolResult(sql.format_result(sql.run_query(sql_text)))
    except sql.QueryError as e:
        raise ToolError(f"SQL error: {e}") from None


def search_knowledge(query: str, top_k: int | None = None) -> ToolResult:
    k = min(max(top_k or 4, 1), 8)
    hits = knowledge.default_kb().search(query, k=k)
    return ToolResult(knowledge.format_hits(hits), sources=[c.citation for c, _ in hits])


def forecast_production(plant_id: int, day: str | None) -> ToolResult:
    from solarmind.forecasting.predict import forecast_day   # heavy import: load on first use
    try:
        fc = forecast_day(plant_id, _parse_date(day)).to_dict()
    except (ValueError, FileNotFoundError) as e:
        raise ToolError(str(e)) from None
    # Night hours are all zero: drop them to keep the result short.
    fc["hourly"] = [h for h in fc["hourly"] if h["predicted_kw"] > 0]
    fc["units"] = {"total_kwh": "kWh for the day", "peak_kw": "kW", "hourly.predicted_kw": "kW mean over the hour"}
    fc["accuracy_note"] = ("Typical error on held-out years: daily energy about +/-10-13%, hourly nRMSE "
                           "about 12% of capacity. Fog and passing clouds are the largest error sources.")
    return ToolResult(json.dumps(fc, default=str))


def explain_forecast(plant_id: int, day: str | None) -> ToolResult:
    from solarmind.forecasting.predict import explain_day
    try:
        return ToolResult(json.dumps(explain_day(plant_id, _parse_date(day)), default=str))
    except (ValueError, FileNotFoundError) as e:
        raise ToolError(str(e)) from None


_SEVERITY_RANK = "CASE severity WHEN 'critical' THEN 3 WHEN 'serious' THEN 2 WHEN 'warning' THEN 1 ELSE 0 END"
_ORDER = {
    "energy_lost": "COALESCE(energy_lost_kwh, 0) DESC, start_date",
    "start_date": "start_date DESC",
    "severity": f"{_SEVERITY_RANK} DESC, COALESCE(energy_lost_kwh, 0) DESC",
}


def anomaly_events_sql(plant_id=None, inverter_id=None, event_type=None, likely_cause=None,
                       min_severity=None, start_date=None, end_date=None, order_by=None,
                       limit=None, max_limit: int = 100) -> tuple[str, list]:
    """Build a parameterised query (values never go into the SQL text)."""
    where, params = [], []
    for col, val in (("e.plant_id", plant_id), ("e.inverter_id", inverter_id),
                     ("e.event_type", event_type), ("e.likely_cause", likely_cause)):
        if val is not None:
            where.append(f"{col} = ?")
            params.append(val)
    if min_severity is not None:
        where.append(f"{_SEVERITY_RANK} >= ?")
        params.append(SEVERITIES.index(min_severity))
    if start_date is not None:
        where.append("e.end_date >= ?")
        params.append(str(_parse_date(start_date)))
    if end_date is not None:
        where.append("e.start_date <= ?")
        params.append(str(_parse_date(end_date)))
    n = min(max(limit or 20, 1), max_limit)
    sql_text = (
        "SELECT e.event_id, p.name AS plant, e.plant_id, e.inverter_id, e.event_type, e.severity, "
        "e.start_date, e.end_date, e.days, e.mean_performance_pct, "
        "ROUND(e.energy_lost_kwh / 1000.0, 2) AS energy_lost_mwh, e.likely_cause, e.detector, e.description "
        "FROM anomaly_events e JOIN plants p USING (plant_id)"
        + (" WHERE " + " AND ".join(where) if where else "")
        + f" ORDER BY {_ORDER[order_by or 'energy_lost']} LIMIT {n}"
    )
    return sql_text, params


def get_anomaly_events(**filters) -> ToolResult:
    q, params = anomaly_events_sql(**filters)
    try:
        with closing(sql.connect_readonly()) as conn:
            cur = conn.execute(q, params)
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    except sql.QueryError as e:
        raise ToolError(str(e)) from None
    except Exception as e:  # e.g. the anomaly pipeline has not been run yet
        raise ToolError(f"Could not read anomaly events: {e}") from None
    return ToolResult(json.dumps({"count": len(rows), "events": rows}, default=str))


def execute(name: str, args) -> ToolResult:
    """Validate the input against the tool's schema, then run it. Never raises."""
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return ToolResult(f"Unknown tool {name!r}.", is_error=True)
    try:
        jsonschema.validate(args, tool["input_schema"])
    except jsonschema.ValidationError as e:
        # Invalid or truncated input (possible with eager input streaming): don't run it, tell Claude.
        return ToolResult(json.dumps({"INVALID_INPUT": json.dumps(args, default=str), "error": e.message}),
                          is_error=True)
    try:
        if name == "run_sql":
            return run_sql(args["sql"])
        if name == "search_knowledge":
            return search_knowledge(args["query"], args["top_k"])
        if name == "forecast_production":
            return forecast_production(args["plant_id"], args["date"])
        if name == "explain_forecast":
            return explain_forecast(args["plant_id"], args["date"])
        if name == "get_anomaly_events":
            return get_anomaly_events(**args)
    except ToolError as e:
        return ToolResult(str(e), is_error=True)
    except Exception as e:   # a bug or an outage in a dependency: report it, keep the chat alive
        return ToolResult(f"Tool {name} failed unexpectedly: {type(e).__name__}: {e}", is_error=True)
    return ToolResult(f"Tool {name!r} has no implementation.", is_error=True)
